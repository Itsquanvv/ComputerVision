"""Chia ảnh + nhãn YOLO (.txt) thành tập train/val.

Ví dụ:  python split_dataset.py --src dataset/labeled --dst dataset --val 0.2
--src là thư mục chứa ảnh (.jpg/.png) và file .txt cùng tên (xuất định dạng YOLO
từ Roboflow / CVAT / Label Studio / labelImg). Ảnh không có file nhãn sẽ bị bỏ qua.
Nếu Roboflow đã xuất sẵn train/valid thì không cần chạy script này.
"""
import argparse
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/labeled")
    ap.add_argument("--dst", default="dataset")
    ap.add_argument("--val", type=float, default=0.2, help="tỉ lệ tập validation")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    exts = {".jpg", ".jpeg", ".png"}
    imgs = [p for p in src.iterdir() if p.suffix.lower() in exts and p.with_suffix(".txt").exists()]
    if not imgs:
        raise SystemExit(f"Khong tim thay cap anh + .txt trong {src}")

    random.seed(42)
    random.shuffle(imgs)
    n_val = max(1, int(len(imgs) * args.val))

    for i, img in enumerate(imgs):
        split = "val" if i < n_val else "train"
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dst / "images" / split / img.name)
        shutil.copy2(img.with_suffix(".txt"), dst / "labels" / split / (img.stem + ".txt"))

    print(f"Xong: {len(imgs) - n_val} train, {n_val} val -> {dst}")


if __name__ == "__main__":
    main()
