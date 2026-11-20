"""Chụp ảnh từ webcam để tạo dữ liệu huấn luyện.

Ví dụ:  python capture_dataset.py --label ruler
Phím:   SPACE chụp 1 ảnh | A bật/tắt chụp tự động | Q thoát
Ảnh lưu ở dataset/raw/<label>/ (tên label dùng ASCII, không dấu).

Mẹo: mỗi vật chụp 100-200 ảnh, thay đổi góc, vị trí, nền, ánh sáng, có/không có tay cầm.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="tên lớp, ví dụ: ruler, pen, cell_phone, bottle")
    ap.add_argument("--out", default="dataset/raw")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0.5, help="giây giữa 2 ảnh ở chế độ tự động")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("*.jpg")))

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc camera.")

    auto, last = False, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        key = cv2.waitKey(1) & 0xFF
        save = key == ord(" ") or (auto and now - last >= args.interval)
        if key == ord("a"):
            auto = not auto
        elif key in (ord("q"), 27):
            break

        if save:
            cv2.imwrite(str(out_dir / f"{args.label}_{int(now * 1000)}.jpg"), frame)
            count += 1
            last = now

        view = frame.copy()
        status = f"{args.label}: {count} anh | AUTO {'ON' if auto else 'OFF'}"
        cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(view, "SPACE chup | A tu dong | Q thoat", (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.imshow("Chup du lieu", view)



    cap.release()
    cv2.destroyAllWindows()
    print(f"Tong cong {count} anh trong {out_dir}")


if __name__ == "__main__":
    main()


