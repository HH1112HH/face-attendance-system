"""Thí nghiệm chính trên LFW: SCRFD + ArcFace, 5 điều kiện chụp.

Các bước:
  1. enroll : đăng ký 30 người (5 ảnh/người) -> template embedding (outputs/db/lfw_db.npz)
  2. val    : chạy 5 điều kiện trên 120 ảnh validation -> chọn ngưỡng cosine tối ưu
  3. test   : chạy 5 điều kiện trên 320 ảnh test (240 genuine + 80 impostor) -> bảng chỉ số

Cách dùng (chạy từ thư mục gốc dự án):
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\run_lfw_experiment.py --stage all
  ... --stage all --max-enrolled 3 --max-unenrolled 2 --conditions chuan mo   # chạy thử nhanh
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import conditions as C  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402
from src.metrics import roc_auc, summarize, wilson_ci  # noqa: E402

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def load_split(cfg: dict) -> tuple[dict, Path]:
    data_dir = cfg["_paths"]["data"]
    split_path = data_dir / "lfw" / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Chưa có {split_path}. Chạy trước: scripts/prepare_lfw.py")
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    return split, data_dir / "lfw" / "lfw_funneled"


def sample_rng(seed: int, *parts) -> np.random.Generator:
    """RNG tất định theo (seed, các thành phần định danh ảnh/điều kiện)."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return np.random.default_rng((seed * 1_000_003 + zlib.crc32(key)) % (2**32))


def build_engine(cfg: dict) -> FaceEngine:
    m = cfg["model"]
    return FaceEngine(model_name=m["name"], root=cfg["_paths"]["models"],
                      det_size=m["det_size"], providers=m["providers"],
                      allowed_modules=m["allowed_modules"])


def subset_subjects(subjects: List[dict], max_enrolled: int, max_unenrolled: int) -> List[dict]:
    enr = [s for s in subjects if s["enrolled"]]
    un = [s for s in subjects if not s["enrolled"]]
    if max_enrolled > 0:
        enr = enr[:max_enrolled]
    if max_unenrolled > 0:
        un = un[:max_unenrolled]
    return enr + un


def outcomes_from_attempts(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Tính lại `accepted` và `outcome` từ similarity/best_id với ngưỡng bất kỳ."""
    out = df.copy()
    sim = out["similarity"].fillna(0.0).to_numpy(dtype=float)
    accepted = (sim >= threshold) & out["det_ok"].to_numpy(dtype=bool)
    out["accepted"] = accepted
    is_gen = (out["role"] == "genuine").to_numpy()
    correct_id = (out["best_id"].fillna("").to_numpy() == out["subject"].to_numpy())
    outcome = np.where(
        is_gen,
        np.where(accepted & correct_id, "CA", np.where(accepted, "MI", "FR")),
        np.where(accepted, "FA", "CR"),
    )
    out["outcome"] = outcome
    return out


# ---------------------------------------------------------------------------
# Bước 1: đăng ký
# ---------------------------------------------------------------------------
def enroll_subjects(engine: FaceEngine, subjects: List[dict], lfw_dir: Path,
                    db: FaceDatabase, seed: int = 42) -> pd.DataFrame:
    rows = []
    db.clear()
    for s in subjects:
        if not s["enrolled"]:
            continue
        embs: List[np.ndarray] = []
        for rel in s["enroll"]:
            img = cv2.imread(str(lfw_dir / rel))
            faces, ms = engine.analyze_timed(img)
            ok = len(faces) > 0
            rows.append({
                "subject": s["subject_id"], "lfw_name": s["lfw_name"], "image": rel,
                "det_ok": ok,
                "det_score": faces[0].det_score if ok else np.nan,
                "face_px": faces[0].face_px if ok else np.nan,
                "latency_ms": ms,
            })
            if ok:
                embs.append(faces[0].embedding)
        if embs:
            db.add_person(s["subject_id"], s["lfw_name"], embs)
        else:
            print(f"  [CẢNH BÁO] {s['subject_id']} không có ảnh đăng ký nào phát hiện được mặt")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bước 2–3: chạy thí nghiệm từng ảnh
# ---------------------------------------------------------------------------
def run_attempts(engine: FaceEngine, db: FaceDatabase, subjects: List[dict],
                 lfw_dir: Path, split_name: str, conditions: List[str],
                 seed: int, threshold: float = 0.0) -> pd.DataFrame:
    """Chạy engine trên từng ảnh; luôn lưu similarity thô (chưa áp ngưỡng)."""
    rows = []
    for cond in conditions:
        for s in subjects:
            role = "genuine" if s["enrolled"] else "impostor"
            images = s["val"] if split_name == "val" else s["test"]
            for idx, rel in enumerate(images):
                raw = cv2.imread(str(lfw_dir / rel))
                rng = sample_rng(seed, cond, s["subject_id"], rel, split_name)
                img = C.apply_condition(raw, cond, frame_idx=idx, rng=rng)
                sharp = C.sharpness(img)
                bright = C.image_brightness(img)
                faces, ms = engine.analyze_timed(img)
                if faces:
                    f = faces[0]
                    sims = db.similarities(f.embedding)
                    k = int(np.argmax(sims))
                    best_id = db.person_ids[k]
                    best_name = db.names[k]
                    sim = float(sims[k])
                    second = float(np.partition(sims, -2)[-2]) if len(sims) > 1 else 0.0
                    rows.append({
                        "split": split_name, "condition": cond, "subject": s["subject_id"],
                        "lfw_name": s["lfw_name"], "role": role, "image_idx": idx, "image": rel,
                        "det_ok": True, "det_score": float(f.det_score),
                        "face_px": float(f.face_px), "sharpness": sharp, "brightness": bright,
                        "similarity": sim, "second_sim": second, "margin": sim - second,
                        "best_id": best_id, "best_name": best_name,
                        "latency_ms": float(ms),
                    })
                else:
                    rows.append({
                        "split": split_name, "condition": cond, "subject": s["subject_id"],
                        "lfw_name": s["lfw_name"], "role": role, "image_idx": idx, "image": rel,
                        "det_ok": False, "det_score": np.nan, "face_px": np.nan,
                        "sharpness": sharp, "brightness": bright,
                        "similarity": 0.0, "second_sim": 0.0, "margin": 0.0,
                        "best_id": "", "best_name": "",
                        "latency_ms": float(ms),
                    })
    df = pd.DataFrame(rows)
    return outcomes_from_attempts(df, threshold)


# ---------------------------------------------------------------------------
# Chọn ngưỡng & tổng hợp
# ---------------------------------------------------------------------------
def threshold_sweep(val_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Quét ngưỡng cosine trên tập validation; chọn ngưỡng có biên an toàn lớn nhất."""
    rows = []
    for tau in THRESHOLD_GRID:
        d = outcomes_from_attempts(val_df, float(tau))
        g = d[d["role"] == "genuine"]
        i = d[d["role"] == "impostor"]
        ca = int((g["outcome"] == "CA").sum())
        fa = int((i["outcome"] == "FA").sum())
        frr = 1 - ca / max(len(g), 1)
        far = fa / max(len(i), 1)
        rows.append({"threshold": float(tau), "tpr": ca / max(len(g), 1),
                     "frr": frr, "far": far, "balanced_accuracy": 1 - 0.5 * (frr + far)})
    sweep = pd.DataFrame(rows)
    best = sweep["balanced_accuracy"].max()
    plateau = sweep[sweep["balanced_accuracy"] >= best - 1e-12].copy()
    g = val_df[val_df["role"] == "genuine"]
    i = val_df[val_df["role"] == "impostor"]
    # Chỉ dùng genuine được phát hiện & nhận đúng danh tính làm mốc trên,
    # và toàn bộ impostor được phát hiện làm mốc dưới (bền với ảnh gán nhãn sai/outlier).
    gen_ok = g[(g["det_ok"]) & (g["best_id"] == g["subject"])]["similarity"]
    imp_ok = i[i["det_ok"]]["similarity"]
    gen_sims = np.sort(gen_ok.to_numpy(dtype=float))
    imp_sims = np.sort(imp_ok.to_numpy(dtype=float))
    min_gen = float(gen_sims.min()) if gen_sims.size else float("nan")
    max_imp = float(imp_sims.max()) if imp_sims.size else float("nan")

    def margin(tau: float) -> tuple[float, float, float]:
        below = imp_sims[imp_sims < tau]
        nearest_imp = float(below.max()) if below.size else 0.0
        above = gen_sims[gen_sims >= tau]
        nearest_gen = float(above.min()) if above.size else 1.0
        return float(min(tau - nearest_imp, nearest_gen - tau)), nearest_imp, nearest_gen

    ms = [margin(t) for t in plateau["threshold"]]
    plateau["margin"] = [m[0] for m in ms]
    plateau["nearest_impostor_below"] = [m[1] for m in ms]
    plateau["nearest_genuine_above"] = [m[2] for m in ms]
    cand = plateau[plateau["margin"] >= 0]
    if cand.empty:
        cand = plateau
    best_row = cand.sort_values(["margin", "threshold"], ascending=[False, False]).iloc[0]
    info = {
        "threshold": float(best_row["threshold"]),
        "balanced_accuracy_val": float(best_row["balanced_accuracy"]),
        "plateau_min": float(plateau["threshold"].min()),
        "plateau_max": float(plateau["threshold"].max()),
        "min_genuine_similarity_val": min_gen,
        "max_impostor_similarity_val": max_imp,
        "nearest_impostor_below": float(best_row["nearest_impostor_below"]),
        "nearest_genuine_above": float(best_row["nearest_genuine_above"]),
        "margin": float(best_row["margin"]),
        "n_val_genuine": int(len(g)), "n_val_impostor": int(len(i)),
        "n_val_genuine_outlier": int((g["det_ok"] & (g["best_id"] == g["subject"]) & (g["similarity"] < float(best_row["threshold"]))).sum()),
        "rule": ("ngưỡng trong vùng balanced accuracy tối đa trên validation; chọn ngưỡng có biên lớn nhất "
                 "giữa impostor cao nhất nằm dưới ngưỡng và genuine tốt gần nhất nằm trên ngưỡng"),
    }
    return sweep, info


def summarize_condition(df: pd.DataFrame, cond: str) -> dict:
    d = df[df["condition"] == cond]
    g = d[d["role"] == "genuine"]
    i = d[d["role"] == "impostor"]
    ca = int((g["outcome"] == "CA").sum())
    fr = int((g["outcome"] == "FR").sum())
    mi = int((g["outcome"] == "MI").sum())
    cr = int((i["outcome"] == "CR").sum())
    fa = int((i["outcome"] == "FA").sum())
    ng, ni = len(g), len(i)
    frr = (fr + mi) / ng if ng else float("nan")
    far = fa / ni if ni else float("nan")
    ca_lo, ca_hi = wilson_ci(ca, ng)
    fa_lo, fa_hi = wilson_ci(fa, ni)
    g_sim = g.loc[g["det_ok"], "similarity"]
    i_sim = i.loc[i["det_ok"], "similarity"]
    auc = roc_auc(g["similarity"].fillna(0.0), i["similarity"].fillna(0.0))
    lat = summarize(d["latency_ms"].tolist())
    row = {
        "condition": cond, "label": C.CONDITION_LABELS.get(cond, cond),
        "n_genuine": ng, "n_impostor": ni,
        "det_rate_genuine": float(g["det_ok"].mean()) if ng else float("nan"),
        "det_rate_impostor": float(i["det_ok"].mean()) if ni else float("nan"),
        "CA": ca, "FR": fr, "MI": mi, "CR": cr, "FA": fa,
        "accuracy": (ca + cr) / (ng + ni) if (ng + ni) else float("nan"),
        "tpr": ca / ng if ng else float("nan"),
        "frr": frr, "far": far,
        "balanced_accuracy": 1 - 0.5 * (frr + far) if ng and ni else float("nan"),
        "frr_ci_lo": wilson_ci(fr + mi, ng)[0], "frr_ci_hi": wilson_ci(fr + mi, ng)[1],
        "far_ci_lo": fa_lo, "far_ci_hi": fa_hi,
        "accuracy_ci_lo": wilson_ci(ca + cr, ng + ni)[0],
        "accuracy_ci_hi": wilson_ci(ca + cr, ng + ni)[1],
        "auc": auc,
        "gen_sim_mean": float(g_sim.mean()) if len(g_sim) else float("nan"),
        "gen_sim_std": float(g_sim.std(ddof=1)) if len(g_sim) > 1 else float("nan"),
        "gen_sim_min": float(g_sim.min()) if len(g_sim) else float("nan"),
        "imp_sim_mean": float(i_sim.mean()) if len(i_sim) else float("nan"),
        "imp_sim_std": float(i_sim.std(ddof=1)) if len(i_sim) > 1 else float("nan"),
        "imp_sim_max": float(i_sim.max()) if len(i_sim) else float("nan"),
        "det_score_mean": float(d.loc[d["det_ok"], "det_score"].mean()) if d["det_ok"].any() else float("nan"),
        "face_px_mean": float(d.loc[d["det_ok"], "face_px"].mean()) if d["det_ok"].any() else float("nan"),
        "face_px_min": float(d.loc[d["det_ok"], "face_px"].min()) if d["det_ok"].any() else float("nan"),
        "sharpness_mean": float(d["sharpness"].mean()) if len(d) else float("nan"),
        "sharpness_median": float(d["sharpness"].median()) if len(d) else float("nan"),
        "sharpness_min": float(d["sharpness"].min()) if len(d) else float("nan"),
        "sharpness_max": float(d["sharpness"].max()) if len(d) else float("nan"),
        "brightness_mean": float(d["brightness"].mean()) if len(d) else float("nan"),
        "light_band_pct_100_220": float(((d["brightness"] >= 100) & (d["brightness"] <= 220)).mean()) if len(d) else float("nan"),
        "latency_mean_ms": lat["mean"], "latency_std_ms": lat["std"],
        "latency_p95_ms": lat["p95"], "latency_median_ms": lat["median"],
        "n": len(d),
    }
    return row


def summarize_all(df: pd.DataFrame, conditions: List[str]) -> pd.DataFrame:
    return pd.DataFrame([summarize_condition(df, c) for c in conditions])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Thí nghiệm SCRFD + ArcFace trên LFW")
    ap.add_argument("--stage", choices=["enroll", "val", "test", "all"], default="all")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--conditions", nargs="+", default=C.CONDITIONS)
    ap.add_argument("--max-enrolled", type=int, default=0, help="giới hạn số người đăng ký (0 = tất cả)")
    ap.add_argument("--max-unenrolled", type=int, default=0, help="giới hạn số người lạ (0 = tất cả)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="ngưỡng cosine cố định (mặc định: chọn trên validation)")
    ap.add_argument("--tag", type=str, default="", help="hậu tố tên tệp kết quả (cho lần chạy thử)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("experiment_seed", 42))
    res_dir = cfg["_paths"]["outputs"] / "results"
    db_dir = cfg["_paths"]["outputs"] / "db"
    res_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    split, lfw_dir = load_split(cfg)
    subjects = subset_subjects(split["subjects"], args.max_enrolled, args.max_unenrolled)
    t_start = time.time()
    print(f"Thiết bị: {cfg['model']['providers']} | det_size={cfg['model']['det_size']} | "
          f"điều kiện={args.conditions} | subjects={len(subjects)}", flush=True)

    # ---- Bước 1: đăng ký ------------------------------------------------
    engine = build_engine(cfg)
    db = FaceDatabase()
    db_path = db_dir / f"lfw_db{suffix}.npz"
    if args.stage in ("enroll", "all"):
        t0 = time.time()
        enroll_df = enroll_subjects(engine, subjects, lfw_dir, db, seed=seed)
        db.save(db_path, db_path.with_suffix(".json"))
        enroll_df.to_csv(res_dir / f"lfw_enroll{suffix}.csv", index=False, encoding="utf-8-sig")
        print(f"[enroll] {len(db)} người | ảnh đăng ký phát hiện được "
              f"{int(enroll_df['det_ok'].sum())}/{len(enroll_df)} | "
              f"{time.time()-t0:.1f}s", flush=True)
    elif db_path.exists():
        db = FaceDatabase.load(db_path)
    else:
        raise FileNotFoundError(f"Chưa có DB {db_path}; chạy --stage enroll trước")

    # ---- Bước 2: validation + chọn ngưỡng ------------------------------
    selected_threshold = args.threshold
    if args.stage in ("val", "all"):
        t0 = time.time()
        val_df = run_attempts(engine, db, subjects, lfw_dir, "val",
                              args.conditions, seed=seed)
        val_raw = val_df.drop(columns=["accepted", "outcome"])
        val_raw.to_csv(res_dir / f"lfw_val_attempts{suffix}.csv", index=False, encoding="utf-8-sig")
        if selected_threshold is None:
            if "chuan" in args.conditions:
                sweep, info = threshold_sweep(val_df[val_df["condition"] == "chuan"])
                sweep.to_csv(res_dir / f"lfw_threshold_sweep{suffix}.csv", index=False, encoding="utf-8-sig")
                selected_threshold = info["threshold"]
                info["chosen_from"] = "validation/chuan"
                info["max_enrolled"] = args.max_enrolled
                info["max_unenrolled"] = args.max_unenrolled
                with open(res_dir / f"lfw_selected_threshold{suffix}.json", "w", encoding="utf-8") as f:
                    json.dump(info, f, ensure_ascii=False, indent=2)
                print(f"[val] ngưỡng chọn trên validation = {selected_threshold:.2f} "
                      f"(vùng tối ưu {info['plateau_min']:.2f}–{info['plateau_max']:.2f}; "
                      f"genuine thấp nhất {info['min_genuine_similarity_val']:.3f}; "
                      f"impostor cao nhất {info['max_impostor_similarity_val']:.3f})", flush=True)
            else:
                selected_threshold = float(cfg["thresholds"]["cosine"])
                print(f"[val] không có điều kiện 'chuan' -> dùng ngưỡng mặc định {selected_threshold}", flush=True)
        val_df = outcomes_from_attempts(val_raw, float(selected_threshold))
        val_sum = summarize_all(val_df, args.conditions)
        val_sum["threshold"] = float(selected_threshold)
        val_sum.to_csv(res_dir / f"lfw_val_summary{suffix}.csv", index=False, encoding="utf-8-sig")
        print(f"[val] xong {len(val_df)} lượt trong {time.time()-t0:.1f}s", flush=True)
    if selected_threshold is None:
        thr_path = res_dir / f"lfw_selected_threshold{suffix}.json"
        if thr_path.exists():
            selected_threshold = json.load(open(thr_path, encoding="utf-8"))["threshold"]
        else:
            selected_threshold = float(cfg["thresholds"]["cosine"])

    # Cập nhật ngưỡng vào config nếu chưa có
    if args.threshold is None and args.stage in ("enroll", "val"):
        pass

    # ---- Bước 3: test ---------------------------------------------------
    if args.stage in ("test", "all"):
        t0 = time.time()
        test_df = run_attempts(engine, db, subjects, lfw_dir, "test",
                               args.conditions, seed=seed, threshold=float(selected_threshold))
        test_df.insert(0, "threshold", float(selected_threshold))
        test_df.to_csv(res_dir / f"lfw_test_attempts{suffix}.csv", index=False, encoding="utf-8-sig")
        test_sum = summarize_all(test_df, args.conditions)
        test_sum["threshold"] = float(selected_threshold)
        test_sum.to_csv(res_dir / f"lfw_test_summary{suffix}.csv", index=False, encoding="utf-8-sig")
        meta = {
            "threshold": float(selected_threshold), "conditions": args.conditions,
            "n_subjects": len(subjects), "n_enrolled": len(db),
            "model": cfg["model"], "seed": seed,
            "elapsed_test_seconds": time.time() - t0,
            "elapsed_total_seconds": time.time() - t_start,
        }
        with open(res_dir / f"lfw_test_meta{suffix}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        pd.set_option("display.width", 200)
        cols = ["condition", "det_rate_genuine", "tpr", "frr", "far", "accuracy", "auc", "latency_mean_ms"]
        print(f"[test] xong {len(test_df)} lượt trong {time.time()-t0:.1f}s", flush=True)
        print(test_sum[cols].round(3).to_string(index=False), flush=True)
    print(f"Hoàn tất sau {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
