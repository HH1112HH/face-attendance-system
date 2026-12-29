"""Đánh giá các giải pháp cải thiện theo điều kiện chụp (dùng kết quả thí nghiệm chính).

Input : outputs/results/lfw_val_attempts.csv, lfw_test_attempts.csv, lfw_selected_threshold.json
Output: outputs/results/solutions_*.csv, lfw_test_attempts_thieu_sang_enhanced.csv, solutions_params.json

Các giải pháp:
  S1. Lọc ảnh mờ (phương sai Laplacian) — chọn ngưỡng trên validation (chuan vs mo)
  S2. Bình chọn đa khung hình (3 khung, cần >= 2 phiếu) — so với 1 khung
  S3. Ngưỡng cosine thích ứng theo độ tin cậy phát hiện det_score — chọn (q_thr, delta) trên validation
  S4. Tăng cường ảnh thiếu sáng (gamma / CLAHE / auto-brighten) — chọn phương pháp trên validation
  S5. Lọc kích thước khuôn mặt (khoảng cách xa) — chọn ngưỡng pixel trên validation
  S6. Pipeline tổng hợp: lọc chất lượng + tăng cường sáng + ngưỡng thích ứng + bình chọn 3 khung
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import conditions as C  # noqa: E402
from src.attendance import vote_matches  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase, MatchResult  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402

RES_DIR: Path = PROJECT_ROOT / "outputs" / "results"
NAN = float("nan")


# ---------------------------------------------------------------------------
# Tải dữ liệu & hàm tiện ích
# ---------------------------------------------------------------------------
def load_inputs():
    cfg = load_config()
    split = json.load(open(cfg["_paths"]["data"] / "lfw" / "split.json", encoding="utf-8"))
    lfw_dir = cfg["_paths"]["data"] / "lfw" / "lfw_funneled"
    val = pd.read_csv(RES_DIR / "lfw_val_attempts.csv")
    test = pd.read_csv(RES_DIR / "lfw_test_attempts.csv")
    info = json.load(open(RES_DIR / "lfw_selected_threshold.json", encoding="utf-8"))
    for d in (val, test):
        d["det_ok"] = d["det_ok"].astype(bool)
        d["best_id"] = d["best_id"].fillna("").astype(str)
        d["subject"] = d["subject"].astype(str)
    return cfg, split, lfw_dir, val, test, float(info["threshold"]), info


def sample_rng(seed: int, *parts) -> np.random.Generator:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return np.random.default_rng((seed * 1_000_003 + zlib.crc32(key)) % (2**32))


def add_outcomes(df: pd.DataFrame, tau) -> pd.DataFrame:
    """Thêm cột accepted/outcome/is_genuine theo ngưỡng tau (số hoặc mảng theo dòng)."""
    out = df.copy()
    tau_arr = np.full(len(out), float(tau)) if np.ndim(tau) == 0 else np.asarray(tau, dtype=float)
    det = out["det_ok"].astype(bool).to_numpy()
    sim = out["similarity"].fillna(0.0).to_numpy(dtype=float)
    accepted = det & (sim >= tau_arr)
    is_gen = (out["role"] == "genuine").to_numpy()
    correct = out["best_id"].fillna("").to_numpy() == out["subject"].to_numpy()
    outcome = np.where(
        is_gen,
        np.where(accepted & correct, "CA", np.where(accepted, "MI", "FR")),
        np.where(accepted, "FA", "CR"),
    )
    out["accepted"] = accepted
    out["outcome"] = outcome
    out["is_genuine"] = is_gen
    return out


def summarize_outcomes(out: pd.DataFrame) -> dict:
    g = out[out["is_genuine"]]
    i = out[~out["is_genuine"]]
    ng, ni = len(g), len(i)
    ca = int((g["outcome"] == "CA").sum())
    fr = int((g["outcome"] == "FR").sum())
    mi = int((g["outcome"] == "MI").sum())
    cr = int((i["outcome"] == "CR").sum())
    fa = int((i["outcome"] == "FA").sum())
    if ng == 0 or ni == 0:
        return {"n_genuine": ng, "n_impostor": ni, "CA": ca, "FR": fr, "MI": mi,
                "CR": cr, "FA": fa, "tpr": ca / ng if ng else NAN,
                "tnr": cr / ni if ni else NAN, "frr": 1 - ca / ng if ng else NAN,
                "far": 1 - cr / ni if ni else NAN,
                "accuracy": (ca + cr) / (ng + ni) if (ng + ni) else NAN,
                "balanced_accuracy": NAN}
    return {
        "n_genuine": ng, "n_impostor": ni, "CA": ca, "FR": fr, "MI": mi,
        "CR": cr, "FA": fa, "tpr": ca / ng, "tnr": cr / ni, "frr": 1 - ca / ng,
        "far": 1 - cr / ni, "accuracy": (ca + cr) / (ng + ni),
        "balanced_accuracy": 0.5 * (ca / ng + cr / ni),
    }


def choose_low_threshold(flag_values, pass_values) -> float:
    """Ngưỡng dạng 'cờ khi x < thr' tách 2 phân bố (flag = cần bị lọc, pass = cần giữ)."""
    flag = np.asarray(flag_values, dtype=float)
    ok = np.asarray(pass_values, dtype=float)
    flag = flag[~np.isnan(flag)]
    ok = ok[~np.isnan(ok)]
    if flag.size == 0 or ok.size == 0:
        return NAN
    if flag.max() < ok.min():
        return float((flag.max() + ok.min()) / 2.0)
    cand = np.unique(np.concatenate([flag, ok]))
    mids = (cand[:-1] + cand[1:]) / 2.0
    best = None
    for t in mids:
        score = 0.5 * ((flag < t).mean() + (ok >= t).mean())
        if best is None or score > best[0]:
            best = (score, float(t))
    return best[1] if best else NAN


def session_ids(n_test: int = 8, frames: int = 3, n_sessions: int = 2) -> Dict[int, int]:
    """Ánh xạ image_idx (0..frames*n_sessions-1) -> chỉ số phiên."""
    return {idx: idx // frames for idx in range(frames * n_sessions)}


# ---------------------------------------------------------------------------
# S1. Lọc ảnh mờ
# ---------------------------------------------------------------------------
def solution_blur_filter(val: pd.DataFrame, test: pd.DataFrame, tau: float,
                         conditions: List[str], out_dir: Path) -> dict:
    flag_vals = val[val["condition"] == "mo"]["sharpness"]
    pass_vals = val[val["condition"] == "chuan"]["sharpness"]
    thr = choose_low_threshold(flag_vals, pass_vals)
    rows = []
    for cond in conditions:
        d = add_outcomes(test[test["condition"] == cond], tau)
        flagged = d["sharpness"] < thr
        passing = d[~flagged]
        mp = summarize_outcomes(passing) if len(passing) else {}
        # Kịch bản chấm công: mỗi phiên 3 khung; bỏ khung mờ; còn khung -> dùng khung nét nhất
        sess = []
        for (subj, role), grp in d[d["image_idx"] < 6].groupby(["subject", "role"]):
            for s in (0, 1):
                fr = grp[grp["image_idx"].between(3 * s, 3 * s + 2)]
                usable = fr[fr["sharpness"] >= thr]
                if usable.empty:
                    sess.append({"role": role, "subject": subj, "status": "RETAKE"})
                    continue
                best = usable.loc[usable["sharpness"].idxmax()]
                outcome = best["outcome"]
                if role == "genuine":
                    status = "CA" if outcome == "CA" else ("MI" if outcome == "MI" else "FR")
                else:
                    status = "FA" if outcome == "FA" else "CR"
                sess.append({"role": role, "subject": subj, "status": status})
        sd = pd.DataFrame(sess)
        g = sd[sd["role"] == "genuine"] if len(sd) else pd.DataFrame()
        im = sd[sd["role"] == "impostor"] if len(sd) else pd.DataFrame()
        rows.append({
            "condition": cond, "label": C.CONDITION_LABELS.get(cond, cond),
            "threshold_blur": thr, "n_frames": len(d),
            "flag_rate": float(flagged.mean()),
            "flag_rate_chuan_or_clear": float(flagged[d["role"].notna()].mean()) if cond == "chuan" else NAN,
            "n_passing": int(len(passing)),
            "pass_det_rate": float(passing["det_ok"].mean()) if len(passing) else NAN,
            "pass_frr": mp.get("frr", NAN), "pass_far": mp.get("far", NAN),
            "n_sessions_genuine": int(len(g)), "retake_rate_genuine": float((g["status"] == "RETAKE").mean()) if len(g) else NAN,
            "session_ca_rate_genuine": float((g["status"] == "CA").mean()) if len(g) else NAN,
            "n_sessions_impostor": int(len(im)), "retake_rate_impostor": float((im["status"] == "RETAKE").mean()) if len(im) else NAN,
            "session_fa_rate_impostor": float((im["status"] == "FA").mean()) if len(im) else NAN,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "solutions_blur_filter.csv", index=False, encoding="utf-8-sig")
    val_stats = {
        "threshold": float(thr),
        "val_sharpness_mo_max": float(flag_vals.max()), "val_sharpness_mo_median": float(flag_vals.median()),
        "val_sharpness_chuan_min": float(pass_vals.min()), "val_sharpness_chuan_median": float(pass_vals.median()),
    }
    print(f"[S1 lọc mờ] ngưỡng = {thr:.1f} | mo max={flag_vals.max():.1f} | chuan min={pass_vals.min():.1f}", flush=True)
    print(df[["label", "flag_rate", "retake_rate_genuine", "session_ca_rate_genuine", "session_fa_rate_impostor"]].round(3).to_string(index=False), flush=True)
    return val_stats


# ---------------------------------------------------------------------------
# S5. Lọc kích thước khuôn mặt (quá xa)
# ---------------------------------------------------------------------------
def solution_distance_filter(val: pd.DataFrame, test: pd.DataFrame, tau: float,
                             conditions: List[str], out_dir: Path) -> dict:
    far_vals = val[(val["condition"] == "khoang_cach") & (val["det_ok"])]["face_px"]
    clear_vals = val[(val["condition"] == "chuan") & (val["det_ok"])]["face_px"]
    thr = choose_low_threshold(far_vals, clear_vals)
    rows = []
    for cond in conditions:
        d = add_outcomes(test[test["condition"] == cond], tau)
        too_far = (~d["det_ok"]) | (d["face_px"] < thr)
        rows.append({
            "condition": cond, "label": C.CONDITION_LABELS.get(cond, cond),
            "threshold_px": thr, "n_frames": len(d),
            "reject_rate": float(too_far.mean()),
            "no_face_rate": float((~d["det_ok"]).mean()),
            "too_far_detected_rate": float(((d["det_ok"]) & (d["face_px"] < thr)).mean()),
            "face_px_median": float(d.loc[d["det_ok"], "face_px"].median()) if d["det_ok"].any() else NAN,
            "frr_if_forced": float((d[d["role"] == "genuine"]["outcome"] != "CA").mean()) if (d["role"] == "genuine").any() else NAN,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "solutions_distance_filter.csv", index=False, encoding="utf-8-sig")
    val_stats = {
        "threshold_px": float(thr),
        "val_far_face_px_max": float(far_vals.max()), "val_far_face_px_median": float(far_vals.median()),
        "val_clear_face_px_min": float(clear_vals.min()), "val_clear_face_px_median": float(clear_vals.median()),
    }
    print(f"[S5 lọc xa] ngưỡng face_px = {thr:.1f} | far max={far_vals.max():.1f} | chuan min={clear_vals.min():.1f}", flush=True)
    print(df[["label", "reject_rate", "no_face_rate", "face_px_median"]].round(3).to_string(index=False), flush=True)
    return val_stats


# ---------------------------------------------------------------------------
# S2. Bình chọn đa khung hình
# ---------------------------------------------------------------------------
def solution_vote(test: pd.DataFrame, tau: float, conditions: List[str], out_dir: Path) -> pd.DataFrame:
    rows = []
    d_all = add_outcomes(test, tau)
    for cond in conditions:
        d = d_all[(d_all["condition"] == cond) & (d_all["image_idx"] < 6)]
        single = {"genuine": Counter(), "impostor": Counter()}
        vote = {"genuine": Counter(), "impostor": Counter()}
        for (subj, role), grp in d.groupby(["subject", "role"]):
            for s in (0, 1):
                fr = grp[grp["image_idx"].between(3 * s, 3 * s + 2)].sort_values("image_idx")
                if len(fr) == 0:
                    continue
                # 1 khung duy nhất (khung đầu phiên)
                out0 = fr.iloc[0]["outcome"]
                if role == "genuine":
                    single["genuine"]["CA" if out0 == "CA" else ("MI" if out0 == "MI" else "FR")] += 1
                else:
                    single["impostor"]["FA" if out0 == "FA" else "CR"] += 1
                # bình chọn 3 khung
                preds = []
                for _, r in fr.iterrows():
                    if r["outcome"] in ("CA", "MI", "FA"):
                        preds.append(MatchResult(r["best_id"], r["best_name"], float(r["similarity"]), True, 0.0, r["best_id"]))
                    else:
                        preds.append(None)
                w = vote_matches(preds, min_votes=2)
                if role == "genuine":
                    if w is None:
                        vote["genuine"]["FR"] += 1
                    elif w.person_id == subj:
                        vote["genuine"]["CA"] += 1
                    else:
                        vote["genuine"]["MI"] += 1
                else:
                    vote["impostor"]["FA" if w is not None else "CR"] += 1
        ng = sum(single["genuine"].values())
        ni = sum(single["impostor"].values())
        rows.append({
            "condition": cond, "label": C.CONDITION_LABELS.get(cond, cond),
            "n_genuine_sessions": ng, "n_impostor_sessions": ni,
            "single_tpr": single["genuine"]["CA"] / ng if ng else NAN,
            "single_frr": 1 - single["genuine"]["CA"] / ng if ng else NAN,
            "single_far": single["impostor"]["FA"] / ni if ni else NAN,
            "vote3_tpr": vote["genuine"]["CA"] / ng if ng else NAN,
            "vote3_frr": 1 - vote["genuine"]["CA"] / ng if ng else NAN,
            "vote3_mi_rate": vote["genuine"]["MI"] / ng if ng else NAN,
            "vote3_far": vote["impostor"]["FA"] / ni if ni else NAN,
            "vote3_balanced_accuracy": 0.5 * (vote["genuine"]["CA"] / ng + vote["impostor"]["CR"] / ni) if ng and ni else NAN,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "solutions_vote.csv", index=False, encoding="utf-8-sig")
    print("[S2 bình chọn 3 khung] 1 khung vs 3 khung:", flush=True)
    print(df[["label", "single_tpr", "vote3_tpr", "single_far", "vote3_far"]].round(3).to_string(index=False), flush=True)
    return df


# ---------------------------------------------------------------------------
# S3. Ngưỡng thích ứng theo det_score
# ---------------------------------------------------------------------------
def _adaptive_outcomes(df: pd.DataFrame, tau: float, q_thr: float, delta: float) -> pd.DataFrame:
    det = df["det_ok"].astype(bool).to_numpy()
    dsc = df["det_score"].fillna(0.0).to_numpy(dtype=float)
    low_q = det & (dsc < q_thr)
    tau_row = np.where(low_q, tau - delta, tau)
    return add_outcomes(df, tau_row)


def solution_adaptive(val: pd.DataFrame, test: pd.DataFrame, tau: float,
                      conditions: List[str], out_dir: Path) -> dict:
    base_val = summarize_outcomes(add_outcomes(val, tau))
    max_far = max(base_val["far"] + 0.005, 0.01)
    rows = []
    for q in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for delta in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15):
            m = summarize_outcomes(_adaptive_outcomes(val, tau, q, delta))
            rows.append({"q_thr": q, "delta": delta, "val_balanced_accuracy": m["balanced_accuracy"],
                         "val_frr": m["frr"], "val_far": m["far"], "val_tpr": m["tpr"],
                         "val_tnr": m["tnr"], "feasible": m["far"] <= max_far})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out_dir / "solutions_adaptive_val.csv", index=False, encoding="utf-8-sig")
    feas = sweep[sweep["feasible"]]
    if len(feas):
        best = feas.sort_values(["val_balanced_accuracy", "delta"], ascending=[False, True]).iloc[0]
        q_thr, delta = float(best["q_thr"]), float(best["delta"])
    else:
        q_thr, delta = 1.0, 0.0
    chosen_val = summarize_outcomes(_adaptive_outcomes(val, tau, q_thr, delta))
    rows_t = []
    for cond in conditions + ["TẤT CẢ"]:
        dv = val if cond == "TẤT CẢ" else val[val["condition"] == cond]
        dt = test if cond == "TẤT CẢ" else test[test["condition"] == cond]
        if not len(dt):
            continue
        mb = summarize_outcomes(add_outcomes(dt, tau))
        ma = summarize_outcomes(_adaptive_outcomes(dt, tau, q_thr, delta))
        rows_t.append({
            "condition": cond, "label": "Tất cả điều kiện" if cond == "TẤT CẢ" else C.CONDITION_LABELS.get(cond, cond),
            "n_genuine": ma["n_genuine"], "n_impostor": ma["n_impostor"],
            "frr_base": mb["frr"], "far_base": mb["far"], "acc_base": mb["accuracy"],
            "frr_adapt": ma["frr"], "far_adapt": ma["far"], "acc_adapt": ma["accuracy"],
            "delta_frr": ma["frr"] - mb["frr"], "delta_far": ma["far"] - mb["far"],
        })
    df = pd.DataFrame(rows_t)
    df.to_csv(out_dir / "solutions_adaptive_threshold.csv", index=False, encoding="utf-8-sig")
    params = {"rule": "det_ok & det_score < q_thr -> tau_eff = tau - delta", "q_thr": q_thr, "delta": delta,
              "val_baseline": base_val, "val_adaptive": chosen_val, "val_max_far_allowed": max_far,
              "n_feasible": int(len(feas))}
    print(f"[S3 ngưỡng thích ứng] q_thr={q_thr}, delta={delta} | val: frr {base_val['frr']:.3f}->{chosen_val['frr']:.3f}, "
          f"far {base_val['far']:.3f}->{chosen_val['far']:.3f}", flush=True)
    print(df[["label", "frr_base", "frr_adapt", "far_base", "far_adapt"]].round(3).to_string(index=False), flush=True)
    return params


# ---------------------------------------------------------------------------
# S4. Tăng cường ảnh thiếu sáng
# ---------------------------------------------------------------------------
ENHANCERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gamma_2.2": lambda im: C.gamma_brighten(im, 2.2),
    "clahe_2.0": lambda im: C.clahe(im, 2.0),
    "auto_brighten_110": lambda im: C.auto_brighten(im, 110.0),
    "auto_brighten_110_clahe_2.0": lambda im: C.clahe(C.auto_brighten(im, 110.0), 2.0),
}
ENHANCER_LABELS = {
    "gamma_2.2": "Gamma 2,2", "clahe_2.0": "CLAHE 2,0",
    "auto_brighten_110": "Tự động kéo sáng (đích 110)",
    "auto_brighten_110_clahe_2.0": "Tự động kéo sáng + CLAHE 2,0",
}


def run_dark_with_transform(engine: FaceEngine, db: FaceDatabase, subjects: List[dict],
                            lfw_dir: Path, split_name: str, transform: Callable[[np.ndarray], np.ndarray],
                            seed: int) -> pd.DataFrame:
    rows = []
    for s in subjects:
        role = "genuine" if s["enrolled"] else "impostor"
        images = s["val"] if split_name == "val" else s["test"]
        for idx, rel in enumerate(images):
            raw = cv2.imread(str(lfw_dir / rel))
            rng = sample_rng(seed, "thieu_sang", s["subject_id"], rel, split_name)
            img = C.apply_condition(raw, "thieu_sang", frame_idx=idx, rng=rng)
            img = transform(img)
            sharp = C.sharpness(img)
            bright = C.image_brightness(img)
            faces, ms = engine.analyze_timed(img)
            if faces:
                f = faces[0]
                sims = db.similarities(f.embedding)
                k = int(np.argmax(sims))
                rows.append({
                    "split": split_name, "condition": "thieu_sang", "subject": s["subject_id"],
                    "lfw_name": s["lfw_name"], "role": role, "image_idx": idx, "image": rel,
                    "det_ok": True, "det_score": float(f.det_score), "face_px": float(f.face_px),
                    "sharpness": sharp, "brightness": bright,
                    "similarity": float(sims[k]),
                    "second_sim": float(np.partition(sims, -2)[-2]) if len(sims) > 1 else 0.0,
                    "margin": float(sims[k]) - (float(np.partition(sims, -2)[-2]) if len(sims) > 1 else 0.0),
                    "best_id": db.person_ids[k], "best_name": db.names[k], "latency_ms": float(ms),
                })
            else:
                rows.append({
                    "split": split_name, "condition": "thieu_sang", "subject": s["subject_id"],
                    "lfw_name": s["lfw_name"], "role": role, "image_idx": idx, "image": rel,
                    "det_ok": False, "det_score": NAN, "face_px": NAN, "sharpness": sharp,
                    "brightness": bright, "similarity": 0.0, "second_sim": 0.0, "margin": 0.0,
                    "best_id": "", "best_name": "", "latency_ms": float(ms),
                })
    return pd.DataFrame(rows)


def solution_lowlight(cfg: dict, split: dict, lfw_dir: Path, val: pd.DataFrame,
                      test: pd.DataFrame, tau: float, out_dir: Path) -> tuple[dict, pd.DataFrame]:
    # Ngưỡng kích hoạt "ảnh tối" trên validation (brightness < thr)
    dark_b = val[val["condition"] == "thieu_sang"]["brightness"]
    clear_b = val[val["condition"] == "chuan"]["brightness"]
    dark_thr = choose_low_threshold(dark_b, clear_b)
    val_dark_base = summarize_outcomes(add_outcomes(val[val["condition"] == "thieu_sang"], tau))

    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    db = FaceDatabase.load(cfg["_paths"]["outputs"] / "db" / "lfw_db.npz")
    seed = int(cfg.get("experiment_seed", 42))
    subjects = split["subjects"]

    cand_rows = []
    t0 = time.time()
    for name, fn in ENHANCERS.items():
        t1 = time.time()
        df_val = run_dark_with_transform(engine, db, subjects, lfw_dir, "val", fn, seed)
        m = summarize_outcomes(add_outcomes(df_val, tau))
        cand_rows.append({
            "method": name, "label": ENHANCER_LABELS[name],
            "val_det_rate": float(df_val["det_ok"].mean()),
            "val_det_score_mean": float(df_val.loc[df_val["det_ok"], "det_score"].mean()),
            "val_tpr": m["tpr"], "val_frr": m["frr"], "val_far": m["far"],
            "val_balanced_accuracy": m["balanced_accuracy"],
            "val_gen_sim_mean": float(df_val[df_val["role"] == "genuine"].loc[lambda x: x["det_ok"], "similarity"].mean()),
            "val_latency_mean_ms": float(df_val["latency_ms"].mean()),
            "val_seconds": time.time() - t1,
        })
        print(f"  [S4 thăm dò] {name:30s} det={df_val['det_ok'].mean():.2f} "
              f"tpr={m['tpr']:.3f} far={m['far']:.3f} bal={m['balanced_accuracy']:.3f}", flush=True)
    cand_df = pd.DataFrame(cand_rows)
    cand_df.to_csv(out_dir / "solutions_lowlight_val.csv", index=False, encoding="utf-8-sig")
    best = cand_df.sort_values(["val_balanced_accuracy", "val_det_rate", "val_gen_sim_mean"],
                               ascending=[False, False, False]).iloc[0]
    best_name = str(best["method"])
    print(f"[S4 thiếu sáng] chọn '{best_name}' (val bal={best['val_balanced_accuracy']:.3f}) sau {time.time()-t0:.0f}s", flush=True)

    # Chạy test cho phương pháp đã chọn
    df_test = run_dark_with_transform(engine, db, subjects, lfw_dir, "test", ENHANCERS[best_name], seed)
    df_test.to_csv(out_dir / "lfw_test_attempts_thieu_sang_enhanced.csv", index=False, encoding="utf-8-sig")

    base_test = summarize_outcomes(add_outcomes(test[test["condition"] == "thieu_sang"], tau))
    enh_test = summarize_outcomes(add_outcomes(df_test, tau))
    test_cmp = pd.DataFrame([
        {"phuong_an": "Gốc (thiếu sáng, không tăng cường)", **{k: base_test[k] for k in
         ("n_genuine", "n_impostor", "tpr", "frr", "far", "accuracy", "balanced_accuracy")},
         "det_rate": float(test[test["condition"] == "thieu_sang"]["det_ok"].mean()),
         "gen_sim_mean": float(test[(test["condition"] == "thieu_sang") & test["det_ok"] & (test["role"] == "genuine")]["similarity"].mean()),
         "latency_mean_ms": float(test[test["condition"] == "thieu_sang"]["latency_ms"].mean())},
        {"phuong_an": f"Tăng cường: {ENHANCER_LABELS[best_name]}", **{k: enh_test[k] for k in
         ("n_genuine", "n_impostor", "tpr", "frr", "far", "accuracy", "balanced_accuracy")},
         "det_rate": float(df_test["det_ok"].mean()),
         "gen_sim_mean": float(df_test[df_test["det_ok"] & (df_test["role"] == "genuine")]["similarity"].mean()),
         "latency_mean_ms": float(df_test["latency_ms"].mean())},
    ])
    test_cmp.to_csv(out_dir / "solutions_lowlight.csv", index=False, encoding="utf-8-sig")
    print(test_cmp[["phuong_an", "det_rate", "tpr", "frr", "far", "gen_sim_mean"]].round(3).to_string(index=False), flush=True)
    params = {"dark_brightness_threshold": float(dark_thr),
              "val_dark_brightness_median": float(dark_b.median()),
              "val_clear_brightness_min": float(clear_b.min()),
              "chosen_method": best_name, "chosen_label": ENHANCER_LABELS[best_name],
              "val_dark_baseline": val_dark_base, "val_dark_enhanced": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best.to_dict().items()},
              "test_comparison": test_cmp.to_dict(orient="records")}
    return params, df_test


# ---------------------------------------------------------------------------
# S6. Pipeline tổng hợp
# ---------------------------------------------------------------------------
def _pipeline_frame(row, tau: float, adaptive: dict, thr_blur: float, thr_face: float,
                    min_det: float):
    """Trả về ('REJECT', lý do) hoặc ('OK', accepted, best_id)."""
    if not bool(row["det_ok"]):
        return "REJECT", "khong_thay_mat"
    if float(row["sharpness"]) < thr_blur:
        return "REJECT", "mo"
    if float(row["face_px"]) < thr_face:
        return "REJECT", "qua_xa"
    if float(row["det_score"]) < min_det:
        return "REJECT", "det_thap"
    tau_eff = tau - float(adaptive["delta"]) if float(row["det_score"]) < float(adaptive["q_thr"]) else tau
    accepted = float(row["similarity"]) >= tau_eff
    return "OK", bool(accepted), str(row["best_id"])


def solution_pipeline(test: pd.DataFrame, enhanced_dark: pd.DataFrame, tau: float,
                      conditions: List[str], params: dict, out_dir: Path) -> pd.DataFrame:
    adaptive = {"q_thr": params["adaptive"]["q_thr"], "delta": params["adaptive"]["delta"]}
    thr_blur = params["blur"]["threshold"]
    thr_face = params["distance"]["threshold_px"]
    min_det = 0.5
    base = add_outcomes(test, tau)
    enh = add_outcomes(enhanced_dark, tau)
    rows = []
    for cond in conditions + ["TẤT CẢ"]:
        conds = conditions if cond == "TẤT CẢ" else [cond]
        b_gen, b_imp = Counter(), Counter()
        p_gen, p_imp = Counter(), Counter()
        for c in conds:
            # Baseline luôn dùng ảnh GỐC; đề xuất dùng ảnh đã tăng cường cho điều kiện thiếu sáng
            src_base = base
            src_prop = enh if c == "thieu_sang" else base
            d_base = src_base[(src_base["condition"] == c) & (src_base["image_idx"] < 6)]
            d_prop = src_prop[(src_prop["condition"] == c) & (src_prop["image_idx"] < 6)]
            prop_idx = {(str(r["subject"]), int(r["image_idx"])): r for _, r in d_prop.iterrows()}
            for (subj, role), grp in d_base.groupby(["subject", "role"]):
                for s in (0, 1):
                    fr = grp[grp["image_idx"].between(3 * s, 3 * s + 2)].sort_values("image_idx")
                    if len(fr) == 0:
                        continue
                    # --- baseline: 1 khung đầu, ngưỡng cố định, không lọc chất lượng ---
                    out0 = fr.iloc[0]["outcome"]
                    if role == "genuine":
                        b_gen["CA" if out0 == "CA" else ("MI" if out0 == "MI" else "FR")] += 1
                    else:
                        b_imp["FA" if out0 == "FA" else "CR"] += 1
                    # --- đề xuất: lọc chất lượng + ngưỡng thích ứng + bình chọn 3 khung ---
                    valid = 0
                    votes = Counter()
                    for fidx in range(3 * s, 3 * s + 3):
                        if (str(subj), fidx) not in prop_idx:
                            continue
                        r = prop_idx[(str(subj), fidx)]
                        res = _pipeline_frame(r, tau, adaptive, thr_blur, thr_face, min_det)
                        if res[0] == "REJECT":
                            continue
                        valid += 1
                        if res[1]:
                            votes[res[2]] += 1
                    if valid < 2:
                        status = "RETAKE"
                        winner = None
                    else:
                        winner = None
                        if votes:
                            top = votes.most_common()
                            if top[0][1] >= 2 and (len(top) == 1 or top[1][1] < top[0][1]):
                                winner = top[0][0]
                        status = "ACCEPT" if winner is not None else "UNKNOWN"
                    if role == "genuine":
                        if status == "RETAKE":
                            p_gen["RETAKE"] += 1
                        elif status == "ACCEPT":
                            p_gen["CA" if winner == subj else "MI"] += 1
                        else:
                            p_gen["FR"] += 1
                    else:
                        if status == "RETAKE":
                            p_imp["RETAKE"] += 1
                        elif status == "ACCEPT":
                            p_imp["FA"] += 1
                        else:
                            p_imp["CR"] += 1
        ng = sum(b_gen.values()); ni = sum(b_imp.values())
        ng2 = sum(p_gen.values()); ni2 = sum(p_imp.values())
        resolved = p_gen["CA"] + p_gen["FR"] + p_gen["MI"]
        rows.append({
            "condition": cond, "label": "Tất cả điều kiện" if cond == "TẤT CẢ" else C.CONDITION_LABELS.get(cond, cond),
            "n_sessions_genuine": ng, "n_sessions_impostor": ni,
            "base_ca_rate": b_gen["CA"] / ng if ng else NAN,
            "base_frr": 1 - b_gen["CA"] / ng if ng else NAN,
            "base_mi_rate": b_gen["MI"] / ng if ng else NAN,
            "base_far": b_imp["FA"] / ni if ni else NAN,
            "prop_ca_rate_all": p_gen["CA"] / ng2 if ng2 else NAN,
            "prop_ca_rate_not_retake": p_gen["CA"] / resolved if resolved else NAN,
            "prop_retake_rate_genuine": p_gen["RETAKE"] / ng2 if ng2 else NAN,
            "prop_fr_rate": p_gen["FR"] / ng2 if ng2 else NAN,
            "prop_mi_rate": p_gen["MI"] / ng2 if ng2 else NAN,
            "prop_fa_rate": p_imp["FA"] / ni2 if ni2 else NAN,
            "prop_retake_rate_impostor": p_imp["RETAKE"] / ni2 if ni2 else NAN,
            "prop_cr_rate": p_imp["CR"] / ni2 if ni2 else NAN,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "solutions_pipeline.csv", index=False, encoding="utf-8-sig")
    cols = ["label", "base_ca_rate", "base_far", "prop_ca_rate_all", "prop_retake_rate_genuine",
            "prop_fr_rate", "prop_fa_rate"]
    print("[S6 pipeline tổng hợp]", flush=True)
    print(df[cols].round(3).to_string(index=False), flush=True)
    return df


# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    cfg, split, lfw_dir, val, test, tau, thr_info = load_inputs()
    conditions = [c for c in C.CONDITIONS if c in set(test["condition"])]
    out_dir = RES_DIR
    print(f"Ngưỡng cosine τ* = {tau:.2f} | điều kiện: {conditions}", flush=True)

    params: dict = {"threshold": tau, "conditions": conditions}

    # S1, S5, S2, S3 (chỉ dùng dữ liệu đã có)
    params["blur"] = solution_blur_filter(val, test, tau, conditions, out_dir)
    params["distance"] = solution_distance_filter(val, test, tau, conditions, out_dir)
    vote_df = solution_vote(test, tau, conditions, out_dir)
    params["vote"] = {"frames": 3, "min_votes": 2,
                      "overall_single_tpr": float(vote_df["single_tpr"].mean()),
                      "overall_vote3_tpr": float(vote_df["vote3_tpr"].mean()),
                      "overall_single_far": float(vote_df["single_far"].mean()),
                      "overall_vote3_far": float(vote_df["vote3_far"].mean())}
    params["adaptive"] = solution_adaptive(val, test, tau, conditions, out_dir)

    # S4 (cần chạy engine) + S6
    if "--skip-enhance" in sys.argv:
        affordable = pd.read_csv(out_dir / "solutions_lowlight_val.csv")
        best = affordable.sort_values("val_balanced_accuracy", ascending=False).iloc[0]
        enhanced = pd.read_csv(out_dir / "lfw_test_attempts_thieu_sang_enhanced.csv")
        for col in ("det_ok",):
            enhanced[col] = enhanced[col].astype(bool)
        enhanced["best_id"] = enhanced["best_id"].fillna("").astype(str)
        enhanced["subject"] = enhanced["subject"].astype(str)
        params["lowlight"] = {"chosen_method": str(best["method"]), "from_cache": True}
    else:
        params["lowlight"], enhanced = solution_lowlight(cfg, split, lfw_dir, val, test, tau, out_dir)

    pipeline_df = solution_pipeline(test, enhanced, tau, conditions, params, out_dir)

    # Lưu tham số đề xuất + gợi ý cập nhật config
    params["pipeline"] = pipeline_df.to_dict(orient="records")
    with open(out_dir / "solutions_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2, default=float)
    print(f"Đã lưu {out_dir / 'solutions_params.json'} | tổng thời gian {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
