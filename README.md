# Recommendation System — Con Cưng (Two-Stage: M² + LightGBM)

Hệ thống gợi ý giỏ hàng tiếp theo (Next-Basket Recommendation) theo kiến trúc **Two-Stage** dựa trên bài báo *M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation* (Peng et al., IEEE TKDE) kết hợp xếp hạng bằng LightGBM.

## Trạng thái hiện tại
- [x] **Phase 1 — Baseline v1** *(giữ nguyên 100% trong `stage1/` & `stage2/` để đối chiếu)*:
  - Bước 1–2: Làm sạch 13 tháng (`38.49M` dòng) & Temporal Split (`src/data_cleaning.py`, `src/split.py`)
  - Bước 3 (Stage 1 v1): `M²-gp²t` Top-50 + `Pop 30d` Top-50 (`src/m2_model.py`, `src/candidates.py`)
  - Bước 4–5 (Stage 2 v1): 19 đặc trưng + `LightGBM` (`src/features.py`, `src/ranker.py`) → VAL `Recall@10 = 0.2924`, `NDCG@10 = 0.2859`
- [x] **Phase 2 — Bước 2A (Stage 1 v2 — 4 nguồn):** `src/stage1_v2.py` + `notebooks/04_stage1_v2_candidates.ipynb` → VAL `PoolRecall = 0.4924` (`Warm 0.5765`, `Cold 0.1480`)
- [x] **Phase 2 — Bước 2B (Stage 2 v2 — 44 đặc trưng + Binary vs LambdaRank):** `src/features_v2.py`, `src/ranker_v2.py`, `notebooks/05_stage2_v2_lightgbm.ipynb` → VAL `Binary R@10 = 0.3046 / NDCG@10 = 0.2954`, `LambdaRank R@10 = 0.3049 / NDCG@10 = 0.2949` (`Cold R@10 = 0.0534`, +15.5% vs v1)
- [x] **Phase 2 — Bước 2C (Final Retrain `train + val` & Test Ablation Study):** `src/final_test.py`, `notebooks/06_final_test_evaluation.ipynb` → TEST `Recall@10 = 0.2963`, `NDCG@10 = 0.2810` (`+11.56%` vs Chỉ M², `+16.95%` vs Chỉ LightGBM, Cold-start `+66.7%` vs v1)
- [x] **Demo App cho Laptop yếu (Offline SQLite Search):** `src/export_demo_bundle.py`, `notebooks/07_export_demo_bundle.ipynb`, `demo/app.py`
- [x] **Vòng đời tự cải tiến MLOps (đơn giản):** `src/mlops_lifecycle.py` (giám sát Drift, cổng duyệt `Champion vs Challenger`, lưu `registry.json` & Rollback)
- [x] **Slide bảo vệ 10 phút (15 slides):** `docs/Slide_Bao_Ve_DS300_San_Pham_Em_Be.pptx` (`scripts/build_defense_slides.py`)
- [x] **Báo cáo môn học dạng Paper (DOCX):** `docs/Bao_Cao_DS300_He_Thong_Goi_Y_San_Pham_Em_Be.docx` (`scripts/build_report_docx.py`)

## Cấu trúc thư mục
```text
Recommendation-system-concung/
├── demo/
│   ├── app.py                          # Giao diện Streamlit tối giản (2 bảng đối chiếu Xanh/Đỏ, < 10ms)
│   └── requirements_demo.txt           # Chỉ cần streamlit, pandas, plotly
├── docs/
│   ├── Slide_Bao_Ve_DS300_San_Pham_Em_Be.pptx                # 15 slide bảo vệ 10 phút (Pink & Blue Modern)
│   ├── Bao_Cao_DS300_He_Thong_Goi_Y_San_Pham_Em_Be.docx      # Báo cáo DS300 dạng bài báo khoa học (Paper)
│   ├── assets/                                               # Logo UIT, sơ đồ kiến trúc, công thức LaTeX
│   └── slide_charts/                                         # Biểu đồ 250 DPI từ kết quả thật trên tập Test
├── notebooks/
│   ├── 01_inspect_cleaned_data.ipynb   # Bước 1 & 2: Làm sạch, chia tập & kiểm tra dữ liệu
│   ├── 02_stage1_candidates.ipynb      # Baseline v1 — Stage 1 (2 nguồn)
│   ├── 03_stage2_lightgbm.ipynb        # Baseline v1 — Feature (19) + LightGBM Binary
│   ├── 04_stage1_v2_candidates.ipynb   # Phase 2 (2A) — Stage 1 v2 (4 nguồn) & đối chiếu v1
│   ├── 05_stage2_v2_lightgbm.ipynb     # Phase 2 (2B) — Feature v2 (44) + Binary vs LambdaRank
│   ├── 06_final_test_evaluation.ipynb  # Phase 2 (2C) — Final Retrain & Ablation trên tập Test (02/2025)
│   └── 07_export_demo_bundle.ipynb     # Đóng gói concung_demo.db (~15 MB) tải về laptop demo
├── src/
│   ├── config.py                       # Đường dẫn Drive & Config cho v1, v2 và Final Test
│   ├── data_cleaning.py                # Bước 1: làm sạch, ép kiểu, gom giỏ, ánh xạ ID
│   ├── split.py                        # Bước 2: chia 3 tập Train / Val / Test theo thời gian
│   ├── m2_model.py                     # Bước 3: mô hình M²-gp²t bằng PyTorch (Sparse GPU)
│   ├── candidates.py                   # Baseline v1 — Stage 1 (giữ nguyên để đối chiếu)
│   ├── features.py                     # Baseline v1 — 19 đặc trưng
│   ├── ranker.py                       # Baseline v1 — LightGBM Binary
│   ├── stage1_v2.py                    # Phase 2 (2A) — Stage 1 v2 (4 nguồn)
│   ├── features_v2.py                  # Phase 2 (2B) — 44 đặc trưng nâng cao
│   ├── ranker_v2.py                    # Phase 2 (2B) — LightGBM Binary & LambdaRank + đối chiếu v1
│   ├── final_test.py                   # Phase 2 (2C) — Final Retrain (train+val) & Test Ablation Study
│   ├── export_demo_bundle.py           # Xuất SQLite concung_demo.db cho Demo Laptop
│   └── mlops_lifecycle.py              # MLOps: giám sát Drift, cổng Champion/Challenger, Registry & Rollback
├── scripts/
│   └── build_defense_slides.py         # Script dựng 13 slide bảo vệ (.pptx)
├── requirements.txt
└── README.md
```

## Cách chạy Demo trên Laptop yếu (không cần GPU / PyTorch / LightGBM)
1. Chạy **1 lần duy nhất** `notebooks/07_export_demo_bundle.ipynb` trên Google Colab (~1 phút) → tạo file `doan_processed/demo_bundle/concung_demo.db` (~15 MB).
2. Tải `concung_demo.db` về đặt vào thư mục `demo/` trên laptop.
3. Mở terminal trên laptop và chạy:
   ```bash
   pip install -r demo/requirements_demo.txt
   streamlit run demo/app.py
   ```
