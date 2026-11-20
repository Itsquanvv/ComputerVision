"""Tu dong chup anh, tach vien gan nhan va huan luyen YOLOv8-seg truc tiep tu webcam.

Chay:  python auto_train.py --label notebook
Phim:  SPACE chup 1 anh | A bat/tat tu dong chup | T bat dau train | Q thoat
"""
import argparse
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def load_cfg(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_object_polygon(frame, roi_box, bg_blur=None):
    """Tu dong tim duong vien lien khoi cua vat the, tranh bat nham chu ben trong."""
    x1, y1, x2, y2 = roi_box
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    blur_bgr = cv2.GaussianBlur(roi, (7, 7), 0)
    gray = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2GRAY)

    if bg_blur is not None:
        # So sanh khac biet mau 3 kenh BGR voi nen trong da luu
        diff = cv2.absdiff(blur_bgr, bg_blur)
        diff_gray = np.max(diff, axis=2)
        _, mask = cv2.threshold(diff_gray, 25, 255, cv2.THRESH_BINARY)
    else:
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        thresh_type = cv2.THRESH_BINARY_INV if np.mean(border) > 127 else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)

    # Ket hop tim bien Canny de giu canh bia sach
    edges = cv2.Canny(gray, 35, 110)
    mask = cv2.bitwise_or(mask, edges)

    # Gop cac chu/hoa tiet ben trong thanh 1 khoi dac duy nhat
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    raw_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, raw_contours, -1, 255, thickness=cv2.FILLED)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    valid = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.0015 * rw * rh or area > 0.85 * rw * rh:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx <= 2 or by <= 2 or (bx + bw) >= rw - 2 or (by + bh) >= rh - 2:
            continue
        valid.append((area, c))

    if not valid:
        return None

    _, best_c = max(valid, key=lambda item: item[0])
    peri = cv2.arcLength(best_c, True)
    approx = cv2.approxPolyDP(best_c, 0.012 * peri, True)
    pts = approx.reshape(-1, 2) if len(approx) >= 3 else cv2.boxPoints(cv2.minAreaRect(best_c))
    return pts.astype(np.float32) + np.array([x1, y1], np.float32)


def prepare_and_train(raw_root: Path, epochs: int, imgsz: int, device: str):
    classes = sorted([d.name for d in raw_root.iterdir() if d.is_dir() and list(d.glob("*.jpg"))])
    if not classes:
        print("Khong tim thay du lieu anh nao de train!")
        return

    dst = Path("dataset")
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        p = dst / sub
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    pairs = []
    for cls_id, cls_name in enumerate(classes):
        for img_path in (raw_root / cls_name).glob("*.jpg"):
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                pairs.append((cls_id, img_path, txt_path))

    if len(pairs) < 5:
        print("Can it nhat 5 anh de bat dau train. Hay chup them anh!")
        return

    random.seed(42)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * 0.2))

    for i, (cls_id, img_path, txt_path) in enumerate(pairs):
        split = "val" if i < n_val else "train"
        shutil.copy2(img_path, dst / "images" / split / img_path.name)
        # Ghi lai file nhan voi dung chi so cls_id hien tai
        coords = txt_path.read_text(encoding="utf-8").strip().split()[1:]
        (dst / "labels" / split / txt_path.name).write_text(
            f"{cls_id} " + " ".join(coords) + "\n", encoding="utf-8"
        )

    # Cap nhat dataset/data.yaml
    data_yaml = {
        "path": "dataset",
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(classes)},
    }
    with open(dst / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    print(f"\nBat dau train {len(pairs)} anh cho cac lop: {classes} ...")
    model = YOLO("yolov8n-seg.pt")
    model.train(
        data=str(dst / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        device=device or None,
        patience=15,
        workers=2,
        name="size_model",
        exist_ok=True,
    )

    best_weights = str(model.trainer.best).replace("\\", "/")
    cfg = load_cfg("config.yaml")
    cfg["model"]["weights"] = best_weights
    if isinstance(cfg.get("classes_filter"), list) and cfg["classes_filter"]:
        for c in classes:
            if c not in cfg["classes_filter"]:
                cfg["classes_filter"].append(c)
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print(f"\nHOAN TAT! Da tu dong cap nhat model moi ({best_weights}) vao config.yaml.")
    print("Bay gio ban co the chay ngay: python measure_app.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="Ten vat the (khong dau, vd: notebook, eraser)")
    ap.add_argument("--epochs", type=int, default=30, help="So vong train (mac dinh 30)")
    ap.add_argument("--interval", type=float, default=0.35, help="Giay giua 2 lan chup tu dong")
    args = ap.parse_args()

    cfg = load_cfg("config.yaml")
    cam_cfg = cfg["camera"]
    raw_root = Path("dataset/raw_auto")
    out_dir = raw_root / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("*.jpg")))

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_cfg["index"], backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc camera.")

    auto, last, trigger_train = False, 0.0, False
    bg_gray = None
    cv2.namedWindow("Tu dong chup & train")    
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        roi_box = (int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.85))
        

        now = time.time()
        key = cv2.waitKey(1) & 0xFF

        #thoát màn hình
        if cv2.getWindowProperty("Tu dong chup & train", cv2.WND_PROP_VISIBLE) < 1:
          break

        if key == ord("b"):
            roi_bg = cv2.cvtColor(frame[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]], cv2.COLOR_BGR2GRAY)
            bg_gray = cv2.GaussianBlur(roi_bg, (7, 7), 0)
        elif key == ord("a"):
            auto = not auto
        elif key == ord("t"):
            trigger_train = True
            break
        elif key in (ord("q"), 27):
            break

        poly = detect_object_polygon(frame, roi_box, bg_gray)

        want_save = key == ord(" ") or (auto and now - last >= args.interval)
        if want_save and poly is not None:
            stem = f"{args.label}_{int(now * 1000)}"
            cv2.imwrite(str(out_dir / f"{stem}.jpg"), frame)
            norm = np.column_stack([np.clip(poly[:, 0] / w, 0, 1), np.clip(poly[:, 1] / h, 0, 1)])
            line = "0 " + " ".join(f"{px:.6f} {py:.6f}" for px, py in norm) + "\n"
            (out_dir / f"{stem}.txt").write_text(line, encoding="utf-8")
            count += 1
            last = now

        view = frame.copy()
        cv2.rectangle(view, (roi_box[0], roi_box[1]), (roi_box[2], roi_box[3]), (255, 200, 0), 2)
        if poly is not None:
            cv2.polylines(view, [poly.astype(np.int32)], True, (0, 220, 0), 2)
            msg = "Da bat duoc vien vat the"
        else:
            msg = "Dat vat nam gon trong khung vang"

        cv2.putText(view, f"{args.label}: {count} anh | AUTO {'ON' if auto else 'OFF'} | {msg}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(view, "B: luu nen | SPACE: chup | A: tu dong | T: TRAIN NGAY | Q: thoat",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Tu dong chup & train", view)


    cap.release()
    cv2.destroyAllWindows()

    if trigger_train:
        prepare_and_train(
            raw_root=raw_root,
            epochs=args.epochs,
            imgsz=cfg["model"]["imgsz"],
            device=cfg["model"].get("device", ""),
        )


if __name__ == "__main__":
    main()