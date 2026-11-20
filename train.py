"""Huấn luyện (fine-tune) YOLOv8 nhận diện các vật thể riêng của bạn.

Ví dụ:
  python train.py                                   # segmentation (nhãn polygon) - đo chính xác hơn
  python train.py --model yolov8n.pt                # detection (nhãn hộp bao) - gán nhãn nhanh hơn
  python train.py --epochs 100 --batch 16 --device 0

Sau khi xong, đặt model.weights trong config.yaml = đường dẫn best.pt được in ra.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--model", default="yolov8n-seg.pt", help="yolov8n-seg.pt (mask) hoặc yolov8n.pt (box)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="giảm xuống 4 nếu thiếu RAM")
    ap.add_argument("--device", default="", help='"" tự chọn | cpu | 0 (GPU)')
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        patience=20,        # dừng sớm nếu không cải thiện
        workers=2,
        name="size_model",
        exist_ok=True,
    )
    print("\nModel tot nhat:", model.trainer.best)
    print("Hay dat model.weights trong config.yaml = duong dan tren.")


if __name__ == "__main__":
    main()
