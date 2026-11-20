"""Tạo ảnh marker ArUco để in ra giấy làm vật chuẩn.

Ví dụ:  python generate_marker.py            ->  aruco_marker_0.png
In ở tỉ lệ 100% (không chọn "fit to page"), rồi DÙNG THƯỚC đo cạnh ô vuông ĐEN
(không tính viền trắng) và ghi số đó vào scale.marker_size_cm trong config.yaml.
"""
import argparse

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--px", type=int, default=600, help="kích thước ảnh marker (pixel)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    img = cv2.aruco.generateImageMarker(dictionary, args.id, args.px)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)  # viền trắng cần thiết
    out = args.out or f"aruco_marker_{args.id}.png"
    cv2.imwrite(out, img)
    print(f"Da tao {out}")


if __name__ == "__main__":
    main()
