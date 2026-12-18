# Recommendation System — Con Cưng (Two-Stage: M² + LightGBM)

Hệ thống gợi ý giỏ hàng tiếp theo (Next-Basket Recommendation) theo kiến trúc **Two-Stage** dựa trên bài báo *M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation* (Peng et al., IEEE TKDE) kết hợp xếp hạng bằng LightGBM.

## Trạng thái hiện tại
- [x] **Bước 1 — Data Engineering & Cleaning** (`src/data_cleaning.py`)
- [x] **Bước 2 — Temporal Split** (`src/split.py`)
- [x] **Notebook kiểm tra dữ liệu** (`notebooks/01_inspect_cleaned_data.ipynb`)
- [ ] **Bước 3 — Stage 1: Sinh ứng viên (M²-gp²t + Popularity 30d)** *(chưa triển khai)*
- [ ] **Bước 4 & 5 — Feature Engineering & Stage 2: LightGBM** *(chưa triển khai)*
- [ ] **Bước 6 — Đánh giá & Notebook điều phối tổng** *(chưa triển khai)*

## Cấu trúc thư mục
```text
Recommendation-system-concung/
├── notebooks/
│   └── 01_inspect_cleaned_data.ipynb   # Notebook chạy trên Colab để kiểm tra Bước 1 & 2
├── src/
│   ├── config.py                       # Đường dẫn Drive, quy tắc làm sạch, mốc chia tập
│   ├── data_cleaning.py                # Bước 1: làm sạch, ép kiểu, gom giỏ, ánh xạ ID
│   └── split.py                        # Bước 2: chia 3 cửa sổ Train / Val / Test
├── requirements.txt
└── README.md
```

## Cách chạy trên Google Colab (High-RAM)
1. Mở Google Colab và chọn runtime **High-RAM**.
2. Mở file `notebooks/01_inspect_cleaned_data.ipynb` từ GitHub (hoặc upload lên Colab).
3. Chạy lần lượt các cell:
   - Mount Google Drive và `git clone` / `git pull` repo.
   - Chỉnh `DATA_RAW_DIR` trỏ tới thư mục `doan/` của bạn (mặc định `/content/drive/MyDrive/doan`).
   - Chạy Bước 1 (tạo file sạch trong `doan_processed/`) và Bước 2 (tạo nhãn `train/val/test` trong `doan_processed/splits/`).
   - Quan sát bảng dtype, Sanity Check, biểu đồ phân phối và thống kê cold-start / repeat-purchase trước khi chuyển sang Bước 3.
