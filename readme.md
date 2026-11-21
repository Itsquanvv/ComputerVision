# 📏 Ứng Dụng Đo Kích Thước Vật Thể Thời Gian Thực (YOLOv8 + ArUco)

Ứng dụng sử dụng thị giác máy tính (Computer Vision) kết hợp mô hình **YOLOv8** và thẻ tham chiếu **ArUco Marker** để nhận diện và đo kích thước thực tế (dài × rộng tính bằng `cm`) của các vật thể qua camera theo thời gian thực.

### ✨ Tính năng nổi bật
* **Chạy song song đa mô hình (Hybrid Detection):** Kết hợp mô hình gốc `yolov8n-seg.pt` (nhận diện điện thoại, chai nước, cốc, sách...) và mô hình tự huấn luyện `models/best.pt` cho các vật thể đặc thù.
* **Khóa tỉ lệ ArUco thông minh (Scale Lock):** Chỉ cần đưa thẻ ArUco vào khung hình một lần để hệ thống tự động tính tỉ lệ `px/cm` và khóa cố định; sau đó bạn có thể cất thẻ đi để thoải mái đặt vật thể vào đo.
* **Hiệu chuẩn thủ công (Manual Calibration):** Hỗ trợ đo bằng cách chọn 2 điểm có khoảng cách biết trước nếu không có sẵn thẻ ArUco.
* **Tối ưu phần cứng đa nền tảng:** Hỗ trợ tăng tốc FPS trên cả card đồ họa rời **NVIDIA (CUDA)** và card tích hợp **Intel Iris Xe / UHD (OpenVINO)**.

---

## 1. Cài đặt môi trường

### Yêu cầu hệ thống
* **Python 3.11 hoặc 3.12** (trên Windows, nhớ tích chọn **Add python.exe to PATH** khi cài đặt).
* Webcam tích hợp hoặc camera rời.

### Các bước thiết lập
1. **Tải mã nguồn về máy:**
   ```bash
   git clone https://github.com/Itsquanvv/ComputerVision.git
   cd ComputerVision
   ```

2. **Tạo môi trường ảo `.venv`:**
   ```powershell
   python -m venv .venv
   ```

3. **Kích hoạt môi trường ảo:**
   * **Trên Windows (PowerShell):**
     ```powershell
     .venv\Scripts\activate
     ```
     > **Lưu ý:** Nếu Windows PowerShell hiện thông báo chặn quyền chạy file script, bạn chạy lệnh sau rồi gõ lại `.venv\Scripts\activate`:
     > ```powershell
     > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
     > ```
   * **Trên macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Cài đặt các thư viện cần thiết:**
   ```powershell
   pip install -r requirements.txt
   ```
   *(Hoặc cài trực tiếp: `pip install ultralytics opencv-python pyyaml numpy`)*

---

## 2. Tối ưu hiệu suất theo Card đồ họa

Tùy thuộc vào phần cứng máy tính đang sử dụng, bạn hãy cấu hình theo một trong hai hướng dẫn dưới đây để đạt tốc độ khung hình (FPS) cao nhất:

### Phương án A: Máy dùng Card tích hợp Intel (Intel Iris Xe / UHD)
Sử dụng **OpenVINO** của Intel giúp khai thác nhân đồ họa tích hợp (FP16) và tăng tốc độ xử lý gấp 2–4 lần so với chạy PyTorch thuần trên CPU:

1. **Cài đặt thư viện OpenVINO:**
   ```powershell
   pip install openvino
   ```

2. **Xuất các model sang định dạng OpenVINO (độ phân giải `416`):**
   ```powershell
   yolo export model=models/best.pt format=openvino imgsz=416 half=True
   yolo export model=yolov8n-seg.pt format=openvino imgsz=416 half=True
   ```

3. **Cập nhật file `config.yaml`:**
   Trỏ đường dẫn sang 2 thư mục vừa tạo và tắt `grabcut` để giảm tải cho CPU:
   ```yaml
   model:
     weights:
       - yolov8n-seg_openvino_model
       - models/best_openvino_model
     conf: 0.35
     imgsz: 416
     device: "intel:gpu"   # Đổi thành "" nếu driver Intel đời cũ báo lỗi

   measure:
     refine: none
     smooth_alpha: 0.8
   ```

---

### Phương án B: Máy dùng Card đồ họa rời NVIDIA (CUDA)
Tận dụng nhân CUDA giúp chạy mượt ở độ phân giải cao (`640`), bật được tách viền `grabcut` và tăng tốc quá trình huấn luyện model:

1. **Kiểm tra và cài đặt PyTorch bản hỗ trợ CUDA:**
   ```powershell
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   * Nếu kết quả trả về `False`, hãy chạy 2 lệnh sau để cài bản PyTorch có CUDA:
     ```powershell
     pip uninstall -y torch torchvision
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
     ```

2. **Cập nhật file `config.yaml`:**
   ```yaml
   model:
     weights:
       - yolov8n-seg.pt
       - models/best.pt
     conf: 0.40
     imgsz: 640
     device: 0

   measure:
     refine: grabcut
     smooth_alpha: 0.7
   ```

---

## 3. Hướng dẫn sử dụng ứng dụng đo

1. **Chuẩn bị thẻ ArUco Marker:**
   * Chạy `python generate_marker.py` (hoặc dùng ảnh marker có sẵn) để in thẻ ra giấy.
   * Dùng thước đo chính xác chiều dài cạnh ô vuông đen (tính bằng `cm`) và điền vào mục `scale.marker_size_cm` trong `config.yaml`.

2. **Khởi động chương trình:**
   ```powershell
   python measure_app.py
   ```

3. **Thao tác đo & Phím tắt:**
   * Đưa thẻ ArUco vào vùng nhìn của camera cho đến khi góc trên bên trái hiện chữ màu xanh **`Scale: ArUco XX.X px/cm`**, sau đó có thể cất thẻ đi và đặt vật thể vào đo *(lưu ý giữ nguyên độ cao và góc nghiêng camera)*.
   * **`C`**: Hiệu chuẩn thủ công — click 2 điểm trên một vật đã biết chiều dài trên màn hình, sau đó nhập số `cm` thực tế vào Terminal.
   * **`R`**: Xóa tỉ lệ hiệu chuẩn hiện tại (reset cả ArUco và thủ công) để đo lại từ đầu.
   * **`S`**: Chụp ảnh màn hình kèm bảng số đo và lưu vào thư mục `snapshots/`.
   * **`Q`** / **`ESC`** / nút **`X`**: Thoát ứng dụng.

---

## 4. Tự huấn luyện thêm vật thể mới (Tùy chọn)

Nếu muốn ứng dụng nhận diện thêm các vật thể riêng:
1. **Thu thập ảnh:** Chạy `python capture_dataset.py` và bấm phím chụp nhiều góc độ vật thể.
2. **Gán nhãn:** Mở `labelme`, vẽ khung bao (`Rectangle`) quanh vật thể, lưu file `.json` vào `dataset/labeled` và chuyển đổi sang định dạng YOLO:
   ```powershell
   labelme2yolo --json_dir dataset/labeled --val_size 0.2 --output_format bbox
   ```
3. **Huấn luyện mô hình:**
   * Trên CPU: `python train.py --model yolov8n.pt --epochs 50`
   * Trên card NVIDIA: `python train.py --model yolov8n.pt --epochs 50 --device 0`
4. **Cập nhật model:** Chép file `runs/detect/size_model/weights/best.pt` vào thư mục `models/best.pt`.

---

## 5. Cấu trúc thư mục

```text
object_size_measure/
├── models/
│   └── best.pt              # Trọng số model tự huấn luyện
├── utils/
│   ├── measure.py           # Xử lý contour, GrabCut, tính kích thước
│   └── scale.py             # Nhận diện ArUco & hiệu chuẩn thủ công
├── config.yaml              # Cấu hình camera, model, tỉ lệ marker
├── measure_app.py           # Chương trình chính đo kích thước thời gian thực
├── train.py                 # Script huấn luyện YOLOv8
├── capture_dataset.py       # Script chụp ảnh tạo dữ liệu train
├── generate_marker.py       # Script tạo ảnh thẻ ArUco Marker
└── requirements.txt         # Danh sách thư viện Python
```