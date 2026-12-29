"""Tạo bộ chia dữ liệu LFW cố định cho thí nghiệm.

- Chọn 40 danh tính có nhiều ảnh nhất (>= MIN_IMAGES_PER_PERSON ảnh) từ LFW-funneled.
- Bốc ngẫu nhiên (seed cố định) 40 danh tính: 30 người đăng ký (E01..E30),
  10 người không đăng ký (U01..U10) đóng vai trò "người lạ".
- Mỗi danh tính: 5 ảnh đăng ký, 3 ảnh validation, 8 ảnh test (xáo trộn bằng seed).

Kết quả: data/lfw/split.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LFW_DIR = PROJECT_ROOT / "data" / "lfw" / "lfw_funneled"
SPLIT_PATH = PROJECT_ROOT / "data" / "lfw" / "split.json"

MIN_IMAGES_PER_PERSON = 20
N_ENROLLED = 30
N_UNENROLLED = 10
N_ENROLL, N_VAL, N_TEST = 5, 3, 8
SEED = 42


def build_split(seed: int = SEED, min_images: int = MIN_IMAGES_PER_PERSON,
                n_enrolled: int = N_ENROLLED, n_unenrolled: int = N_UNENROLLED) -> dict:
    if not LFW_DIR.exists():
        raise FileNotFoundError(f"Không thấy thư mục LFW: {LFW_DIR}")
    person_dirs = sorted([p for p in LFW_DIR.iterdir() if p.is_dir()])
    images_by_person = {p.name: sorted(str(f.relative_to(LFW_DIR)).replace("\\", "/")
                                        for f in p.glob("*.jpg"))
                        for p in person_dirs}
    eligible = sorted([name for name, imgs in images_by_person.items()
                       if len(imgs) >= min_images])
    if len(eligible) < n_enrolled + n_unenrolled:
        raise RuntimeError(f"Chỉ có {len(eligible)} danh tính đủ {min_images} ảnh; "
                           f"cần {n_enrolled + n_unenrolled}")

    rng = random.Random(seed)
    chosen = rng.sample(eligible, n_enrolled + n_unenrolled)
    rng.shuffle(chosen)
    enrolled_names = sorted(chosen[:n_enrolled])
    unenrolled_names = sorted(chosen[n_enrolled:])

    subjects = []
    for i, name in enumerate(enrolled_names, 1):
        imgs = images_by_person[name][:]
        random.Random(f"{seed}-{name}").shuffle(imgs)
        subjects.append({
            "subject_id": f"E{i:02d}", "lfw_name": name, "enrolled": True,
            "enroll": imgs[:N_ENROLL], "val": imgs[N_ENROLL:N_ENROLL + N_VAL],
            "test": imgs[N_ENROLL + N_VAL:N_ENROLL + N_VAL + N_TEST],
        })
    for i, name in enumerate(unenrolled_names, 1):
        imgs = images_by_person[name][:]
        random.Random(f"{seed}-{name}").shuffle(imgs)
        subjects.append({
            "subject_id": f"U{i:02d}", "lfw_name": name, "enrolled": False,
            "enroll": [], "val": imgs[:N_VAL],
            "test": imgs[N_ENROLL:N_ENROLL + N_TEST],
        })

    split = {
        "dataset": "LFW-funneled (Labeled Faces in the Wild)",
        "source": "https://ndownloader.figshare.com/files/5976015",
        "seed": seed,
        "min_images_per_person": min_images,
        "n_enrolled": n_enrolled, "n_unenrolled": n_unenrolled,
        "n_enroll": N_ENROLL, "n_val": N_VAL, "n_test": N_TEST,
        "eligible_identities": len(eligible),
        "subjects": subjects,
    }
    return split


def main() -> None:
    ap = argparse.ArgumentParser(description="Tạo split LFW cố định")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=str, default=str(SPLIT_PATH))
    args = ap.parse_args()
    split = build_split(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)

    n_enr = sum(1 for s in split["subjects"] if s["enrolled"])
    n_un = sum(1 for s in split["subjects"] if not s["enrolled"])
    print(f"Đã ghi {out}")
    print(f"  Danh tính đủ điều kiện: {split['eligible_identities']}")
    print(f"  Đăng ký: {n_enr} người | Không đăng ký: {n_un} người")
    print(f"  Tổng ảnh test: {n_enr * N_TEST} genuine + {n_un * N_TEST} impostor "
          f"= {(n_enr + n_un) * N_TEST} lượt/điều kiện")
    print(f"  Tổng ảnh validation: {n_enr * N_VAL} genuine + {n_un * N_VAL} impostor")


if __name__ == "__main__":
    main()
