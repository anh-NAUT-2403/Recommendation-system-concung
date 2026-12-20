# Recommendation System — Con Cưng (Two-Stage: M² + LightGBM)

Hệ thống gợi ý giỏ hàng tiếp theo (Next-Basket Recommendation) theo kiến trúc **Two-Stage** dựa trên bài báo *M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation* (Peng et al., IEEE TKDE) kết hợp xếp hạng bằng LightGBM.

## Trạng thái hiện tại (Phase 1 — Baseline v1)
- [x] **Bước 1 — Data Engineering & Cleaning** (`src/data_cleaning.py`) — 13 tháng (`01/2024 – 01/2025`), 38.49M dòng sạch
- [x] **Bước 2 — Temporal Split** (`src/split.py`) — `train` (T12/2024), `val` (T01/2025), `test` (T02/2025 – `final_groundtruth.pkl`)
- [x] **Bước 3 — Stage 1: Sinh ứng viên** (`src/m2_model.py`, `src/candidates.py`, `notebooks/02_stage1_candidates.ipynb`) — Sparse GPU `M²-gp²t` + `Popularity 30d`
- [x] **Bước 4 & 5 — Feature Engineering & Stage 2 LightGBM** (`src/features.py`, `src/ranker.py`, `notebooks/03_stage2_lightgbm.ipynb`) — 19 đặc trưng Baseline + LightGBM Binary Classifier
- [ ] **Phase 2 — Nâng cấp bộ lọc ứng viên, đặc trưng nâng cao & Final Retrain (`test`)** *(chưa triển khai)*

## Cấu trúc thư mục
```text
Recommendation-system-concung/
├── notebooks/
│   ├── 01_inspect_cleaned_data.ipynb   # Bước 1 & 2: Làm sạch, chia tập & kiểm tra dữ liệu
│   ├── 02_stage1_candidates.ipynb      # Bước 3: Stage 1 (Phần A: Chạy | Phần B: Trực quan)
│   └── 03_stage2_lightgbm.ipynb        # Bước 4 & 5: Feature + Stage 2 LightGBM (Phần A | Phần B)
├── src/
│   ├── config.py                       # Đường dẫn Drive, Cleaning / Split / Stage1 / Stage2 Config
│   ├── data_cleaning.py                # Bước 1: làm sạch, ép kiểu, gom giỏ, ánh xạ ID, append_jan2025
│   ├── split.py                        # Bước 2: chia 3 cửa sổ Train / Val / Test
│   ├── m2_model.py                     # Bước 3: mô hình M²-gp²t bằng PyTorch (Sparse GPU)
│   ├── candidates.py                   # Bước 3: Popularity 30d, POEP, gộp ứng viên & chấm điểm
│   ├── features.py                     # Bước 4: trích xuất 19 đặc trưng Baseline & negative downsampling
│   └── ranker.py                       # Bước 5: train LightGBM, dự đoán 100% VAL & benchmark đối chứng
├── requirements.txt
└── README.md
```

## Cách chạy trên Google Colab
1. **Bước 1 & 2:** Mở `notebooks/01_inspect_cleaned_data.ipynb` (CPU High-RAM).
2. **Bước 3 (Stage 1):** Mở `notebooks/02_stage1_candidates.ipynb` (GPU T4 + High-RAM).
3. **Bước 4 & 5 (Stage 2):** Mở `notebooks/03_stage2_lightgbm.ipynb` (CPU High-RAM):
   - Chạy hết **PHẦN A** (Cell A1 → A3) để tạo 19 đặc trưng, train LightGBM và chấm điểm trên 100% tập `val`.
   - Xem toàn bộ bảng đối chứng, đường cong học, Feature Importance và mẫu tái xếp hạng ở **PHẦN B** (Cell B1 → B6).
