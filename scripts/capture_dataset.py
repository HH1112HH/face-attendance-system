"""Công cụ chụp ảnh cho nhóm theo chuẩn dữ liệu (5 ảnh đăng ký + 8 ảnh test/điều kiện).

Ví dụ:
  # Ảnh đăng ký (đủ sáng, chính diện): 5 ảnh
  python scripts/capture_dataset.py --person-id E01 --name "Ho Van Thien Hoang" ^
      --mode enroll --count 5 --consent
  # Ảnh test cho từng điều kiện: 8 ảnh/điều kiện
  python scripts/capture_dataset.py --person-id E01 --mode test --condition thieu_sang --count 8 --consent

Lưu vào: data/nhom_photos/<person_id>/enroll/*.jpg
         data/nhom_photos/<person_id>/test/<condition>/*.jpg
         data/nhom_photos/<person_id>/info.json
Phím: SPACE = chụp (sau đếm ngược) | A = bật/tắt tự chụp | Q = thoát
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import conditions as C  # noqa: E402

GUIDES = {
    "enroll": "DU LIEU DANG KY: du sang, ngoi thang, nhin thang camera, cach 0.5-0.8 m. Giu yen khi dem nguoc.",
    "chuan": "CHUAN: du sang, chinh dien, cach camera ~0.5-0.8 m.",
    "thieu_sang": "THIEU SANG: tat bot den / che sang de mat toi hon (van nhin ro khuon mat).",
    "goc_nghieng": "GOC NGHIENG: quay mat sang trai/phai ~30-45 do, nghieng dau nhe; doi chieu moi anh.",
    "khoang_cach": "KHOANG CACH: ngoi xa camera ~1.5-2 m (khuon mat nho trong khung).",
    "mo": "ANH MO: rung tay nhe hoac di chuyen dau khi dem nguoc ket thuc.",
}


def open_camera(index: int):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Chụp ảnh dữ liệu nhóm")
    ap.add_argument("--person-id", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--mode", choices=["enroll", "test"], required=True)
    ap.add_argument("--condition", choices=C.CONDITIONS, default="chuan")
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--countdown", type=float, default=3.0)
    ap.add_argument("--auto", action="store_true", help="Tự chụp liên tiếp không cần SPACE")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--out", type=str, default=str(PROJECT_ROOT / "data" / "nhom_photos"))
    ap.add_argument("--consent", action="store_true",
                    help="Xác nhận người trong ảnh đã đồng ý cho dùng ảnh vào đồ án (ẩn danh khi nộp)")
    args = ap.parse_args()

    if not args.consent:
        ap.error("Cần --consent: xác nhận có sự đồng ý của người được chụp ảnh.")

    cond = "chuan" if args.mode == "enroll" else args.condition
    person_dir = Path(args.out) / args.person_id
    save_dir = person_dir / ("enroll" if args.mode == "enroll" else f"test/{args.condition}")
    save_dir.mkdir(parents=True, exist_ok=True)
    prefix = "enroll" if args.mode == "enroll" else f"test_{args.condition}"

    info_path = person_dir / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {
        "person_id": args.person_id, "name": args.name, "consent": True, "photos": []}
    info["name"] = args.name or info.get("name", "")
    info["consent"] = True

    cap = open_camera(args.camera)
    if cap is None:
        print("Không mở được webcam.")
        sys.exit(1)

    show = not args.no_window
    win = "Capture dataset - " + args.person_id
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 800, 600)

    existing = len(list(save_dir.glob(f"{prefix}_*.jpg")))
    saved = 0
    t_start = time.time()
    countdown_start = None
    auto = bool(args.auto or args.no_window)
    last_capture = 0.0
    messages: list[tuple[float, str]] = []

    def say(text: str, seconds: float = 2.5):
        messages.append((time.time() + seconds, text))
        print(text, flush=True)

    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                break
            if args.flip:
                frame = cv2.flip(frame, 1)
            now = time.time()
            key = -1
            vis = frame.copy()
            cv2.putText(vis, GUIDES.get(cond, "")[:100], (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
            status = f"{args.person_id} | {prefix} | da chup {saved}/{args.count} | tu dong: {'ON' if auto else 'OFF'}"
            cv2.putText(vis, status, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            if countdown_start is None and auto and (now - last_capture) > 1.2:
                countdown_start = now
            if countdown_start is not None:
                remain = args.countdown - (now - countdown_start)
                if remain > 0:
                    cv2.putText(vis, f"{remain:.1f}", (vis.shape[1] // 2 - 40, vis.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 0), 5)
                else:
                    fn = save_dir / f"{prefix}_{existing + saved + 1:03d}.jpg"
                    cv2.imwrite(str(fn), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved += 1
                    last_capture = time.time()
                    countdown_start = None
                    info["photos"].append({
                        "file": str(fn.relative_to(person_dir)).replace("\\", "/"),
                        "mode": args.mode, "condition": cond,
                        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
                    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
                    say(f"  [{saved}/{args.count}] da luu {fn.name}")
                    if auto:
                        countdown_start = None

            if show:
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = not auto
                say(f"Tu dong: {'ON' if auto else 'OFF'}", 1.5)
            if key in (ord("s"), ord(" "), 13) and countdown_start is None:
                countdown_start = time.time()

            if args.no_window and (now - t_start) > max(20.0, args.count * (args.countdown + 3.0)):
                break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Xong: đã lưu {saved}/{args.count} ảnh vào {save_dir}")


if __name__ == "__main__":
    main()
