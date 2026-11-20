"""Hiệu chuẩn tỉ lệ pixel -> cm.

Camera 2D không tự biết kích thước thật, nên cần 1 vật chuẩn có kích thước đã biết
nằm cùng mặt phẳng với các vật cần đo:
  - ArucoScale : tự động, dùng marker ArUco in ra giấy (khuyến nghị)
  - ManualScale: thủ công, click 2 điểm trên vật có chiều dài đã biết (ví dụ thước kẻ)
"""
import time

import cv2
import numpy as np


class ArucoScale:
    def __init__(self, dict_name="DICT_4X4_50", marker_id=0, marker_size_cm=5.0,
                 smooth=0.85, hold_seconds=3.0):
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        self.marker_id = marker_id
        self.marker_size_cm = marker_size_cm
        self.smooth = smooth
        self.hold_seconds = hold_seconds
        self.px_per_cm = None
        self.corners = None  # 4 góc marker ở frame hiện tại (None nếu không thấy)
        self._last_seen = 0.0

    @property
    def active(self):
        """True nếu marker mới được nhìn thấy trong `hold_seconds` giây gần đây."""
        return self.px_per_cm is not None and (time.time() - self._last_seen) <= self.hold_seconds

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        self.corners = None
        if ids is None:
            return
        for c, marker_id in zip(corners, ids.flatten()):
            if int(marker_id) != self.marker_id:
                continue
            pts = c.reshape(4, 2)
            side_px = np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)])
            value = float(side_px) / self.marker_size_cm
            if self.px_per_cm is None or not self.active:
                self.px_per_cm = value  # lần đầu / vừa thấy lại: lấy ngay
            else:
                self.px_per_cm = self.smooth * self.px_per_cm + (1 - self.smooth) * value
            self.corners = pts
            self._last_seen = time.time()
            return


class ManualScale:
    def __init__(self):
        self.px_per_cm = None
        self.points = []
        self.collecting = False
        self.ready_to_ask = False

    def start(self):
        self.points, self.collecting, self.ready_to_ask = [], True, False

    def on_mouse(self, event, x, y, flags, param):
        if self.collecting and event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            if len(self.points) == 2:
                self.collecting = False
                self.ready_to_ask = True

    def finish(self, real_cm):
        """Gọi sau khi đã có 2 điểm; real_cm <= 0 nghĩa là huỷ."""
        if len(self.points) == 2 and real_cm > 0:
            (x1, y1), (x2, y2) = self.points
            dist = float(np.hypot(x2 - x1, y2 - y1))
            if dist > 5:
                self.px_per_cm = dist / real_cm
        self.points, self.ready_to_ask = [], False

    def draw(self, img):
        for p in self.points:
            cv2.circle(img, p, 5, (0, 0, 255), -1)
        if len(self.points) == 2:
            cv2.line(img, self.points[0], self.points[1], (0, 0, 255), 2)
