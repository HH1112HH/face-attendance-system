"""Đăng ký khuôn mặt cho một người vào cơ sở dữ liệu (template trung bình embedding).

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\register_faces.py ^
      --id NV001 --name "Nguyen Van A" --images duong_dan\\anh1.jpg duong_dan\\anh2.jpg ...
  (hoặc --images mot_thu_muc)
  ... --list          # xem danh sách người đã đăng ký
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.enrollment import (get_enrollment_cfg, pick_template,  # noqa: E402
                            warn_duplicates)
from src.face_engine import FaceEngine  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def gather_images(inputs: List[str]) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted([q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS]))
        elif p.is_file():
            paths.append(p)
        else:
            print(f"[bỏ qua] không tìm thấy: {item}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Đăng ký khuôn mặt vào DB")
    ap.add_argument("--id", type=str, help="Mã người, ví dụ NV001")
    ap.add_argument("--name", type=str, help="Họ và tên")
    ap.add_argument("--images", nargs="+", help="Các file ảnh hoặc thư mục ảnh")
    ap.add_argument("--db", type=str, default=None, help="Đường dẫn file DB .npz")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--list", action="store_true", help="Liệt kê DB và thoát")
    ap.add_argument("--remove", type=str, default=None, help="Xóa một mã người khỏi DB")
    args = ap.parse_args()

    cfg = load_config(args.config)
    db_path = Path(args.db) if args.db else (cfg["_paths"]["outputs"] / "db" / "face_db.npz")

    if args.list:
        if not db_path.exists():
            print(f"DB chưa tồn tại: {db_path}")
            return
        db = FaceDatabase.load(db_path)
        print(f"DB: {db_path} — {len(db)} người")
        for info in db.info():
            print(f"  {info['person_id']:>8s} | {info['name']:<30s} | {info['samples']} ảnh")
        return

    if args.remove:
        db = FaceDatabase.load(db_path) if db_path.exists() else FaceDatabase()
        ok = db.remove_person(args.remove)
        if ok:
            db.save(db_path)
            print(f"Đã xóa {args.remove} khỏi DB")
        else:
            print(f"Không có mã {args.remove} trong DB")
        return

    if not (args.id and args.name and args.images):
        ap.error("Cần --id, --name và --images (hoặc dùng --list / --remove)")

    images = gather_images(args.images)
    if not images:
        print("Không có ảnh hợp lệ.")
        return

    db = FaceDatabase.load(db_path) if db_path.exists() else FaceDatabase()
    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    embs = []
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  [lỗi đọc] {p}")
            continue
        faces = engine.analyze(img)
        if faces:
            embs.append(faces[0].embedding)
            print(f"  [OK] {p.name}: det={faces[0].det_score:.3f} face={faces[0].face_px:.0f}px")
        else:
            print(f"  [BỎ QUA] {p.name}: không phát hiện khuôn mặt")
    if not embs:
        print("Không có ảnh nào phát hiện được khuôn mặt -> chưa đăng ký.")
        return
    e_cfg = get_enrollment_cfg(cfg)
    # Dựng template dùng chung logic với register_gui.py: tự loại tối đa 1 ảnh outlier (nếu đủ ảnh)
    try:
        pick = pick_template(embs, outlier_cosine=float(e_cfg["outlier_cosine"]),
                             min_count=min(int(e_cfg["min_count"]), len(embs)))
    except ValueError as exc:
        print(f"Không tạo được template: {exc}")
        return
    used = [embs[i] for i in pick.kept]
    if pick.dropped:
        print("  [loại outlier] ảnh #" + ", #".join(str(i + 1) for i in pick.dropped)
              + " lệch quá xa so với các ảnh còn lại")
    print(f"  cosine chéo giữa {len(used)} ảnh dùng: TB {pick.pairwise_mean:.3f} "
          f"(min {pick.pairwise_min:.3f})")
    dups = warn_duplicates(pick.template, db, float(e_cfg["duplicate_warn_cosine"]),
                           exclude_id=args.id)
    for d in dups:
        print(f"  [cảnh báo] giống {d['person_id']} - {d['name']} (cosine {d['similarity']:.3f}) "
              f"— kiểm tra có trùng người không")
    db.add_person(args.id, args.name, used, replace=True)
    db.save(db_path)
    print(f"Đã đăng ký {args.id} - {args.name} từ {len(used)}/{len(images)} ảnh; lưu tại {db_path}")


if __name__ == "__main__":
    main()
