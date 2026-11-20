# Đo kích thước vật thể thời gian thực bằng webcam (Python + YOLOv8 + OpenCV)

Ứng dụng nhận diện vật thể (thước kẻ, bút, điện thoại, chai nước...) qua camera laptop và hiển thị
**chiều dài x chiều rộng (cm)** ngay trên hình.

## Cách hoạt động

1. **Nhận diện**: YOLOv8 (huấn luyện sẵn cho các vật của bạn) cho biết đó là vật gì và nằm ở đâu.
2. **Tách hình dạng**: dùng mask của YOLOv8-seg (hoặc GrabCut nếu model chỉ có hộp bao), rồi lấy
   hình chữ nhật xoay nhỏ nhất -> đo đúng cả khi vật nằm nghiêng.
3. **Đổi pixel -> cm**: camera 2D không tự biết kích thước thật, nên cần **vật chuẩn** có kích thước
   biết trước: marker ArUco in ra giấy (tự động) hoặc click 2 điểm trên thước kẻ (thủ công).
4. Nếu chưa có hiệu chuẩn, hiển thị kích thước tham chiếu trong `config.yaml` kèm nhãn `(ref)` (màu cam).

## Cấu trúc

```
object_size_measure/
├── measure_app.py        # ỨNG DỤNG CHÍNH (thời gian thực)
├── capture_dataset.py    # chụp ảnh huấn luyện từ webcam
├── split_dataset.py      # chia train/val sau khi gán nhãn
├── train.py              # huấn luyện YOLOv8
├── generate_marker.py    # tạo marker ArUco để in
├── config.yaml           # cấu hình
├── dataset/data.yaml     # khai báo lớp cho huấn luyện
└── utils/                # scale.py (hiệu chuẩn), measure.py (đo, làm mượt)
```

## Cài đặt (PowerShell, Python 3.9-3.12)

```powershell
cd object_size_measure
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux: `source .venv/bin/activate`. Chỉ cài `opencv-python`, đừng cài thêm `opencv-contrib-python`.

## Bước 1 - Chạy thử ngay (không cần huấn luyện)

```powershell
python generate_marker.py      # tạo aruco_marker_0.png -> in ở tỉ lệ 100% (không "fit to page")
```

- Dùng thước **đo cạnh ô vuông đen** của marker đã in, sửa `scale.marker_size_cm` trong `config.yaml`.
- Đặt tờ giấy có marker lên mặt bàn, rồi chạy:

```powershell
python measure_app.py
```

Model mặc định (COCO) nhận được điện thoại (`cell phone`), chai (`bottle`), cốc, sách, kéo...
**Thước kẻ và bút không có trong COCO** -> cần Bước 2.

Phím tắt: `Q` thoát | `C` hiệu chuẩn tay (click 2 điểm trên vật đã biết chiều dài, nhập cm vào
terminal) | `R` xoá hiệu chuẩn tay | `S` lưu ảnh vào `snapshots/` và ghi `measurements.csv`.

## Bước 2 - Huấn luyện nhận diện thước kẻ, bút và các vật khác

**2.1 Chụp dữ liệu** (mỗi vật 100-200 ảnh; đổi góc, nền, ánh sáng, khoảng cách):

```powershell
python capture_dataset.py --label ruler
python capture_dataset.py --label pen
python capture_dataset.py --label cell_phone
python capture_dataset.py --label bottle
```

**2.2 Gán nhãn** (bắt buộc làm bằng tay, dùng công cụ có sẵn):
- Khuyến nghị: [Roboflow](https://roboflow.com) hoặc CVAT, vẽ **polygon** quanh vật -> xuất định dạng
  *YOLOv8 Segmentation*. Đo chính xác hơn.
- Nhanh hơn: vẽ **hộp bao** (labelImg, Roboflow) -> xuất *YOLOv8*, rồi huấn luyện với `--model yolov8n.pt`.
  Lúc chạy, app sẽ dùng GrabCut để tách vật trong hộp.

**2.3 Chia dữ liệu** (bỏ qua nếu Roboflow đã chia sẵn train/valid; khi đó chỉnh đường dẫn trong `dataset/data.yaml`):

```powershell
python split_dataset.py --src dataset/labeled --dst dataset --val 0.2
```

Sửa `dataset/data.yaml` cho đúng tên và thứ tự lớp.

**2.4 Huấn luyện:**

```powershell
python train.py                   # nhãn polygon (seg)
python train.py --model yolov8n.pt   # nhãn hộp bao
```

CPU huấn luyện được nhưng chậm; có GPU NVIDIA thì thêm `--device 0`. Khi xong, đặt
`model.weights` trong `config.yaml` thành đường dẫn `best.pt` được in ra (ví dụ
`runs/segment/size_model/weights/best.pt`), rồi chạy lại `python measure_app.py`.

## Độ chính xác - cần biết

Phép đo chỉ đúng khi:
- Vật nằm **phẳng, cùng mặt phẳng với marker** (cùng mặt bàn). Vật cao/dày hoặc ở xa mặt phẳng marker
  sẽ bị đo sai (vật gần camera hơn trông to hơn). Chai nước đứng thẳng chỉ đo được "bề ngang nhìn thấy",
  còn chiều cao sẽ sai; nên đặt nằm ngang để đo chiều dài.
- Camera nhìn **vuông góc** xuống mặt bàn (ví dụ kê laptop/màn hình cho camera hướng xuống, hoặc
  đặt vật ở giữa khung hình). Góc nghiêng làm méo tỉ lệ.
- Marker rõ nét, không bị chói/nhàu, và đã nhập **đúng** `marker_size_cm`.

Với điều kiện tốt, sai số thường vào khoảng vài phần trăm; hãy tự kiểm tra bằng thước thật trước khi tin số liệu.
Webcam laptop có méo ống kính nhẹ ở rìa khung hình -> đặt vật gần giữa khung hình.

## Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Không mở được camera | Đổi `camera.index` (0/1/2), đóng ứng dụng khác đang dùng camera |
| `module 'cv2' has no attribute 'aruco'` | `pip uninstall opencv-python opencv-contrib-python` rồi `pip install opencv-python>=4.8` |
| Không thấy marker | Tăng ánh sáng, giữ viền trắng quanh marker, in to hơn (`--px`), cạnh thật >= 4 cm |
| Số đo nhảy | Tăng `measure.smooth_alpha` (0.8-0.9); kiểm tra ánh sáng ổn định |
| FPS thấp | Dùng `yolov8n`, giảm `model.imgsz` (416), đặt `measure.refine: none`, giảm `camera.width/height` |
| Nhận nhầm / không nhận | Thêm ảnh huấn luyện đa dạng hơn, giảm `model.conf` hoặc huấn luyện thêm epoch |
| Chữ trên cửa sổ không dấu | Giới hạn của `cv2.putText` (chỉ ASCII) |
