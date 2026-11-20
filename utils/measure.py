"""Các hàm tính kích thước vật thể từ contour / mask."""
import cv2
import numpy as np


def oriented_rect(points):
    """Hình chữ nhật xoay nhỏ nhất bao quanh `points` (N,2).

    Trả về: (tâm, chiều dài px, chiều rộng px, 4 góc để vẽ).
    Dùng hình chữ nhật xoay nên đo đúng cả khi vật nằm nghiêng.
    """
    rect = cv2.minAreaRect(np.asarray(points, dtype=np.float32))
    (cx, cy), (w, h), _ = rect
    box = cv2.boxPoints(rect).astype(np.int32)
    return (cx, cy), max(w, h), min(w, h), box


def grabcut_contour(frame, xyxy, max_side=160, pad=6):
    """Tách vật khỏi nền trong khung bao của YOLO bằng GrabCut.

    Dùng khi model chỉ có detection (không có mask). Trả về contour (N,2) theo toạ độ
    của frame gốc, hoặc None nếu tách thất bại (khi đó nên dùng khung bao).
    """
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(fw, x2 + pad), min(fh, y2 + pad)
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if h < 12 or w < 12:
        return None

    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    rect = (max(1, int(pad * s)), max(1, int(pad * s)),
            max(2, sw - 2 * int(pad * s) - 1), max(2, sh - 2 * int(pad * s) - 1))
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * sw * sh:  # quá nhỏ -> GrabCut có lẽ thất bại
        return None
    return c.reshape(-1, 2).astype(np.float32) / s + np.array([x1, y1], np.float32)


class SizeSmoother:
    """Làm mượt kích thước (px) theo thời gian để số liệu không nhảy loạn.

    Ghép detection với 'track' cũ cùng lớp và gần nhất (không cần tracker nặng).
    """

    def __init__(self, alpha=0.7, max_dist=80, ttl=15):
        self.alpha, self.max_dist, self.ttl = alpha, max_dist, ttl
        self.tracks = []

    def update(self, cls, center, values):
        center, values = np.array(center, float), np.array(values, float)
        best, best_d = None, self.max_dist
        for t in self.tracks:
            if t["cls"] != cls or t["hit"]:
                continue
            d = float(np.linalg.norm(center - t["c"]))
            if d < best_d:
                best, best_d = t, d
        if best is None:
            best = {"cls": cls, "c": center, "v": values, "miss": 0, "hit": True}
            self.tracks.append(best)
        else:
            best["c"] = center
            best["v"] = self.alpha * best["v"] + (1 - self.alpha) * values
            best["hit"] = True
        return tuple(best["v"])

    def end_frame(self):
        for t in self.tracks:
            t["miss"] = 0 if t["hit"] else t["miss"] + 1
            t["hit"] = False
        self.tracks = [t for t in self.tracks if t["miss"] < self.ttl]
