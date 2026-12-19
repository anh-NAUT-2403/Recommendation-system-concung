# Recommendation System — Con Cưng (Two-Stage: M² + LightGBM)

Hệ thống gợi ý giỏ hàng tiếp theo (Next-Basket Recommendation) theo kiến trúc **Two-Stage** dựa trên bài báo *M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation* (Peng et al., IEEE TKDE) kết hợp xếp hạng bằng LightGBM.

## Trạng thái hiện tại
- [x] **Bước 1 — Data Engineering & Cleaning** (`src/data_cleaning.py`) — 13 tháng (`01/2024 – 01/2025`), 38.49M dòng sạch
- [x] **Bước 2 — Temporal Split** (`src/split.py`) — `train` (T12/2024), `val` (T01/2025), `test` (T02/2025 – `final_groundtruth.pkl`)
- [x] **Bước 3 — Stage 1: Sinh ứng viên** (`src/m2_model.py`, `src/candidates.py`, `notebooks/02_stage1_candidates.ipynb`) — `M²-gp²t` (PyTorch) + `Popularity 30d`
- [ ] **Bước 4 & 5 — Feature Engineering & Stage 2: LightGBM** *(chưa triển khai)*
- [ ] **Bước 6 — Đánh giá & Notebook điều phối tổng** *(chưa triển khai)*

## Cấu trúc thư mục
```text
Recommendation-system-concung/
├── notebooks/
│   ├── 01_inspect_cleaned_data.ipynb   # Kiểm tra Bước 1 & Bước 2 trên Colab
│   └── 02_stage1_candidates.ipynb      # Chạy & theo dõi toàn cục Stage 1 (Phần A: Chạy | Phần B: Trực quan)
├── src/
│   ├── config.py                       # Đường dẫn Drive, CleaningConfig, SplitConfig, Stage1Config
│   ├── data_cleaning.py                # Bước 1: làm sạch, ép kiểu, gom giỏ, ánh xạ ID, append_jan2025
│   ├── split.py                        # Bước 2: chia 3 cửa sổ Train / Val / Test
│   ├── m2_model.py                     # Bước 3: mô hình M²-gp²t bằng PyTorch (GPU/CPU)
│   └── candidates.py                   # Bước 3: Popularity 30d, POEP, gộp ứng viên & chấm điểm toàn cục
├── requirements.txt
└── README.md
```

## Cách chạy trên Google Colab
1. **Bước 1 & 2:** Mở `notebooks/01_inspect_cleaned_data.ipynb` trên Colab **High-RAM**.
2. **Bước 3 (Stage 1):** Mở `notebooks/02_stage1_candidates.ipynb` trên Colab **GPU (T4/L4) + High-RAM**:
   - Chạy hết **PHẦN A** (Cell A1 → A3) để train `M²-gp²t`, sinh ứng viên và lưu vào `doan_processed/stage1/`.
   - Chuyển sang **PHẦN B** (Cell B1 → B6) để xem bảng Benchmark (`Pop30d`, `POEP`, `M²-gp²t`, `Merged`), biểu đồ Loss, phân bố Gate α, đóng góp nguồn và tách Warm vs Cold-start.
