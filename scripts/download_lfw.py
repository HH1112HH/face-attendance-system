"""Tải và giải nén bộ dữ liệu LFW-funneled (Labeled Faces in the Wild) về data/lfw/.

Chạy: .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\download_lfw.py
Nguồn: https://ndownloader.figshare.com/files/5976015 (bản gương chính thức của sklearn/LFW)
"""
from __future__ import annotations

import sys
import tarfile
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEST = PROJECT_ROOT / "data" / "lfw"
URL = "https://ndownloader.figshare.com/files/5976015"
ARCHIVE_NAME = "lfw-funneled.tgz"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    tgz = DEST / ARCHIVE_NAME
    if not tgz.exists() or tgz.stat().st_size < 100_000_000:
        print(f"Đang tải {URL} ...")
        t0 = time.time()
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        with requests.get(URL, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            got = 0
            with open(tgz, "wb") as f:
                for chunk in r.iter_content(1024 * 512):
                    if chunk:
                        f.write(chunk); got += len(chunk)
            print(f"  đã tải {got/1e6:.1f} MB trong {time.time()-t0:.0f}s")
    else:
        print(f"Đã có {tgz} ({tgz.stat().st_size/1e6:.1f} MB) — bỏ qua tải.")

    out_dir = DEST
    n = 0
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                target = (out_dir / m.name).resolve()
                if str(target).startswith(str(out_dir.resolve())):
                    tf.extract(m, out_dir)
                    n += 1
    print(f"Đã giải nén {n} ảnh vào {out_dir / 'lfw_funneled'}")
    print("Bước tiếp theo: chạy scripts/prepare_lfw.py để tạo split.json")


if __name__ == "__main__":
    sys.exit(main())
