# Recommendation System — Con Cưng (Two-Stage: M² + LightGBM)

Hệ thống gợi ý giỏ hàng tiếp theo (Next-Basket Recommendation) theo kiến trúc **Two-Stage** dựa trên bài báo *M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation* (Peng et al., IEEE TKDE) kết hợp xếp hạng bằng LightGBM.

## Trạng thái hiện tại
- [x] **Phase 1 — Baseline v1** *(giữ nguyên 100% trong `stage1/` & `stage2/` để đối chiếu)*:
  - Bước 1–2: Làm sạch 13 tháng (`38.49M` dòng) & Temporal Split (`src/data_cleaning.py`, `src/split.py`)
  - Bước 3 (Stage 1 v1): `M²-gp²t` Top-50 + `Pop 30d` Top-50 (`src/m2_model.py`, `src/candidates.py`)
  - Bước 4–5 (Stage 2 v1): 19 đặc trưng + `LightGBM` (`src/features.py`, `src/ranker.py`) → VAL `Recall@10 = 0.2924`, `NDCG@10 = 0.2859`
- [x] **Phase 2 — Bước 2A (Stage 1 v2 — 4 nguồn):** `src/stage1_v2.py` + `notebooks/04_stage1_v2_candidates.ipynb` (`M² Top-80` + `ALS Top-30` + `Item-CF Top-30` + `Pop 30d Toàn quốc & Cửa hàng/Tỉnh`, lưu riêng tại `stage1_v2/`)
- [ ] **Phase 2 — Bước 2B & 2C:** Nâng cấp Feature Engineering + `LGBMRanker` + Final Retrain (`test` 02/2025)

## Cấu trúc thư mục
```text
Recommendation-system-concung/
├── notebooks/
│   ├── 01_inspect_cleaned_data.ipynb   # Bước 1 & 2: Làm sạch, chia tập & kiểm tra dữ liệu
│   ├── 02_stage1_candidates.ipynb      # Baseline v1 — Stage 1 (2 nguồn)
│   ├── 03_stage2_lightgbm.ipynb        # Baseline v1 — Feature + Stage 2 LightGBM
│   └── 04_stage1_v2_candidates.ipynb   # Phase 2 (2A) — Stage 1 v2 (4 nguồn) & đối chiếu v1
├── src/
│   ├── config.py                       # Đường dẫn Drive & Config cho v1 và v2
│   ├── data_cleaning.py                # Bước 1: làm sạch, ép kiểu, gom giỏ, ánh xạ ID
│   ├── split.py                        # Bước 2: chia 3 cửa sổ Train / Val / Test
│   ├── m2_model.py                     # Bước 3: mô hình M²-gp²t bằng PyTorch (Sparse GPU)
│   ├── candidates.py                   # Baseline v1 — Stage 1 (giữ nguyên để đối chiếu)
│   ├── features.py                     # Baseline v1 — 19 đặc trưng
│   ├── ranker.py                       # Baseline v1 — LightGBM Binary
│   └── stage1_v2.py                    # Phase 2 (2A) — Stage 1 v2 (M²-80 + ALS + Item-CF + Local Pop)
├── requirements.txt
└── README.md
```

## Cách chạy trên Google Colab
1. **Bước 1 & 2:** Mở `notebooks/01_inspect_cleaned_data.ipynb` (CPU High-RAM).
2. **Bước 3 (Stage 1):** Mở `notebooks/02_stage1_candidates.ipynb` (GPU T4 + High-RAM).
3. **Bước 4 & 5 (Stage 2):** Mở `notebooks/03_stage2_lightgbm.ipynb` (CPU High-RAM):
   - Chạy hết **PHẦN A** (Cell A1 → A3) để tạo 19 đặc trưng, train LightGBM và chấm điểm trên 100% tập `val`.
   - Xem toàn bộ bảng đối chứng, đường cong học, Feature Importance và mẫu tái xếp hạng ở **PHẦN B** (Cell B1 → B6).
