"""Ứng dụng nhận diện + đo kích thước vật thể thời gian thực bằng webcam laptop.

Chạy:  python measure_app.py
Phím:  Q/Esc thoát | C hiệu chuẩn tay | R xoá hiệu chuẩn tay | S lưu ảnh + ghi CSV
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from utils.measure import SizeSmoother, grabcut_contour, oriented_rect
from utils.scale import ArucoScale, ManualScale

WIN = "Do kich thuoc vat the"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, ORANGE, RED, CYAN = (0, 200, 0), (0, 150, 255), (0, 0, 255), (255, 200, 0)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def open_camera(cam_cfg):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_cfg["index"], backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc camera. Thu doi camera.index trong config.yaml (0, 1, 2...).")
    return cap


def put_text(img, text, org, color=(255, 255, 255), scale=0.6, thick=2):
    """Vẽ chữ có nền đen (cv2.putText chỉ hỗ trợ ASCII, nên nhãn không dấu)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def current_scale(aruco, manual):
    if aruco.active:
        return aruco.px_per_cm, "ArUco"
    if manual.px_per_cm:
        return manual.px_per_cm, "Manual"
    return None, None


def save_snapshot(display, rows):
    Path("snapshots").mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"snapshots/{stamp}.jpg", display)
    csv_path = Path("measurements.csv")
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time", "class", "confidence", "length_cm", "width_cm", "scale_source"])
        for r in rows:
            w.writerow([stamp, *r])
    print(f"Da luu snapshots/{stamp}.jpg va {len(rows)} dong vao measurements.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--weights", default=None, help="ghi đè model.weights trong config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["model"]

    # Hỗ trợ nạp 1 model (chuỗi) hoặc nhiều model cùng lúc (danh sách)
    w_cfg = args.weights or mcfg["weights"]
    weights_list = [w_cfg] if isinstance(w_cfg, str) else list(w_cfg)
    models = [YOLO(w) for w in weights_list]


    allowed = set(cfg.get("classes_filter") or [])
    catalog = {k: tuple(v) for k, v in (cfg.get("reference_sizes_cm") or {}).items()}
    refine = cfg.get("measure", {}).get("refine", "grabcut")

    aruco = ArucoScale(**cfg["scale"])
    manual = ManualScale()
    smoother = SizeSmoother(alpha=cfg.get("measure", {}).get("smooth_alpha", 0.7))
    cap = open_camera(cfg["camera"])

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, manual.on_mouse)
    fps, prev = 0.0, time.time()
    saved_scale = (None, None)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Khong doc duoc khung hinh tu camera.")
            break

        aruco.update(frame)
        px_per_cm, src = current_scale(aruco, manual)
        if px_per_cm:
            saved_scale = (px_per_cm, src)
        else:
            px_per_cm, src = saved_scale

        display = frame.copy()
        rows = []

        if aruco.corners is not None:
            cv2.polylines(display, [aruco.corners.astype(np.int32)], True, CYAN, 2)

        for m_idx, m in enumerate(models):
            res = m.predict(
                frame,
                conf=mcfg["conf"],
                imgsz=mcfg["imgsz"],
                device=mcfg.get("device") or None,
                verbose=False,
            )[0]

            for i in range(len(res.boxes)):
                name = res.names[int(res.boxes.cls[i])]

                if allowed and name not in allowed:
                    continue

                conf = float(res.boxes.conf[i])
                xyxy = res.boxes.xyxy[i].cpu().numpy()

                # 1) Lấy contour: mask của model segmentation -> GrabCut -> khung bao
                pts, has_contour = None, False
                if res.masks is not None and len(res.masks.xy[i]) >= 3:
                    pts, has_contour = res.masks.xy[i], True
                elif refine == "grabcut":
                    pts = grabcut_contour(frame, xyxy)
                    has_contour = pts is not None
                if pts is None:
                    x1, y1, x2, y2 = xyxy
                    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)

                # 2) Hình chữ nhật xoay -> kích thước pixel (làm mượt theo thời gian)
                (cx, cy), l_px, w_px, box = oriented_rect(pts)
                l_px, w_px = smoother.update(name, (cx, cy), (l_px, w_px))

                # 3) Đổi sang cm
                if px_per_cm:
                    l_cm, w_cm = l_px / px_per_cm, w_px / px_per_cm
                    size_txt, color = f"{l_cm:.1f} x {w_cm:.1f} cm", GREEN
                    rows.append([name, f"{conf:.2f}", f"{l_cm:.2f}", f"{w_cm:.2f}", src])
                elif name in catalog:
                    size_txt, color = f"~{catalog[name][0]:.1f} x {catalog[name][1]:.1f} cm (ref)", ORANGE
                else:
                    size_txt, color = "chua hieu chuan", RED

                if has_contour:
                    cv2.polylines(display, [pts.astype(np.int32)], True, color, 1)
                cv2.polylines(display, [box], True, color, 2)
                tx, ty = int(box[:, 0].min()), int(box[:, 1].min()) - 10
                if ty < 40:
                    ty = int(box[:, 1].max()) + 28
                put_text(display, f"{name} {conf:.0%}", (tx, ty - 24), (255, 255, 255))
                put_text(display, size_txt, (tx, ty), color)

        smoother.end_frame()

        # HUD
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
        prev = now
        scale_txt = (
            f"Scale: {src} {px_per_cm:.1f} px/cm"
            if px_per_cm
            else "Scale: chua co - dat marker ArUco hoac nhan C"
        )
        put_text(display, f"FPS {fps:.0f} | {scale_txt}", (10, 25), GREEN if px_per_cm else RED)
        put_text(
            display,
            "Q thoat | C hieu chuan tay | R xoa | S luu",
            (10, display.shape[0] - 12),
            (200, 200, 200),
            0.5,
            1,
        )

        if manual.collecting:
            put_text(display, "Click 2 diem tren vat co chieu dai da biet", (10, 55), RED)
        manual.draw(display)
        cv2.imshow(WIN, display)

        if manual.ready_to_ask:
            cv2.waitKey(1)
            try:
                real_cm = float(input("Nhap chieu dai thuc giua 2 diem (cm): ").replace(",", "."))
            except ValueError:
                print("Gia tri khong hop le, huy hieu chuan.")
                real_cm = 0
            manual.finish(real_cm)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            manual.start()
        elif key == ord("r"):
            manual.px_per_cm = None
            aruco = ArucoScale(**cfg["scale"])
            saved_scale = (None, None)
        elif key == ord("s"):
            save_snapshot(display, rows)

        # Thoát chương trình khi nhấn nút X trên góc cửa sổ
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()