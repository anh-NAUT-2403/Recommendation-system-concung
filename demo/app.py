"""Con Cưng Next-Basket Recommendation Demo (Minimalist Offline SQLite Search).

Runs smoothly on any lightweight laptop via indexed SQLite search (< 10ms).
Zero custom HTML cards — 100% native Streamlit components (clean in both Light & Dark mode).
Launch with: `streamlit run demo/app.py`
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PathConfig
from src.mlops_lifecycle import (
    MLOpsConfig,
    check_drift,
    load_registry,
    register_candidate_model,
    rollback_champion,
    save_registry,
)

st.set_page_config(
    page_title="Con Cưng — Demo Gợi ý Giỏ hàng (M² + LightGBM)",
    page_icon="🍼",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DB_CANDIDATES = [
    Path(__file__).resolve().parent / "concung_demo.db",
    Path(__file__).resolve().parent.parent / "demo_bundle" / "concung_demo.db",
    Path("/content/drive/MyDrive/doan_processed/demo_bundle/concung_demo.db"),
]


def _resolve_db_path(custom_path: str) -> Optional[Path]:
    if custom_path.strip():
        p = Path(custom_path.strip()).expanduser()
        if p.exists():
            return p
    for cand in DEFAULT_DB_CANDIDATES:
        if cand.exists():
            return cand
    return None


@st.cache_resource
def get_conn(db_path_str: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path_str, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@st.cache_data
def load_metadata(db_path_str: str) -> Dict[str, Any]:
    conn = get_conn(db_path_str)
    rows = conn.execute("SELECT key, value_json FROM metadata").fetchall()
    return {r["key"]: json.loads(r["value_json"]) for r in rows}


@st.cache_data
def list_users_by_filter(db_path_str: str, filter_mode: str) -> pd.DataFrame:
    conn = get_conn(db_path_str)
    if filter_mode == "Khách cũ (WARM)":
        q = "SELECT * FROM users WHERE segment = 'WARM' ORDER BY n_hits_top10 DESC, customer_id ASC"
    elif filter_mode == "Khách mới (COLD)":
        q = "SELECT * FROM users WHERE segment = 'COLD' ORDER BY n_hits_top10 DESC, customer_id ASC"
    else:
        q = "SELECT * FROM users ORDER BY n_hits_top10 DESC, customer_id ASC"
    return pd.read_sql_query(q, conn)


def lookup_customer(
    db_path_str: str, cid: int
) -> Tuple[Optional[Dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    t0 = time.perf_counter()
    conn = get_conn(db_path_str)
    u_row = conn.execute("SELECT * FROM users WHERE customer_id = ?", (cid,)).fetchone()
    if u_row is None:
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0
    recs = pd.read_sql_query(
        "SELECT * FROM recommendations WHERE customer_id = ? ORDER BY rank ASC",
        conn,
        params=(cid,),
    )
    hist = pd.read_sql_query(
        "SELECT * FROM user_history WHERE customer_id = ? ORDER BY recency_order ASC",
        conn,
        params=(cid,),
    )
    gt = pd.read_sql_query(
        "SELECT * FROM ground_truth WHERE customer_id = ? ORDER BY in_top10 DESC, item_idx ASC",
        conn,
        params=(cid,),
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return dict(u_row), recs, hist, gt, latency_ms


def fmt_vnd(val: Any) -> str:
    try:
        v = float(val)
        if pd.isna(v) or v <= 0:
            return "—"
        return f"{int(round(v)):,} ₫".replace(",", ".")
    except Exception:
        return "—"


def fmt_date(dk: Any) -> str:
    s = str(int(dk)) if pd.notna(dk) else ""
    if len(s) == 8:
        return f"{s[6:8]}/{s[4:6]}/{s[0:4]}"
    return s


def _style_match_rows(df: pd.DataFrame, match_col: str) -> Any:
    """Highlight matching rows green and non-matching rows red (works in Light & Dark mode)."""
    def _row_bg(row: pd.Series) -> list[str]:
        if str(row[match_col]).startswith("✅"):
            return ["background-color: rgba(16, 185, 129, 0.25);"] * len(row)
        return ["background-color: rgba(239, 68, 68, 0.22);"] * len(row)

    return df.style.apply(_row_bg, axis=1)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🍼 Con Cưng RecSys")
    st.caption("Offline Batch Search — 0% tải AI/GPU")
    custom_db = st.text_input(
        "Đường dẫn `concung_demo.db`",
        value="",
        placeholder="Tự tìm trong demo/concung_demo.db",
    )
    db_path = _resolve_db_path(custom_db)

    if db_path is None:
        st.error(
            "Chưa tìm thấy `concung_demo.db`.\n\n"
            "Chạy Notebook 07 trên Colab (~1 phút), tải file về đặt vào thư mục `demo/`."
        )
        st.stop()

    meta = load_metadata(str(db_path))
    bundle_info = meta.get("bundle_info", {})
    final_rep = meta.get("final_test_report", {})

    st.success(f"DB: `{db_path.name}` ({db_path.stat().st_size / (1024*1024):.1f} MB)")
    st.metric("Tổng khách trong gói Demo", f"{bundle_info.get('n_demo_users', 0):,}")
    c1, c2 = st.columns(2)
    c1.metric("WARM", f"{bundle_info.get('n_warm_users', 0):,}")
    c2.metric("COLD", f"{bundle_info.get('n_cold_users', 0):,}")


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.header("🍼 Demo Gợi ý Giỏ hàng Con Cưng (Two-Stage M² + LightGBM)")

tab1, tab2, tab3 = st.tabs(
    [
        "🛍️ Tra cứu & Đối chiếu Khách hàng",
        "📊 Hiệu năng & Ablation Study (9 Phương pháp)",
        "🔄 Kiểm chứng MLOps (Vòng đời tự cải tiến)",
    ]
)

# ===========================================================================
# TAB 1: MINIMALIST 2-TABLE SIDE-BY-SIDE COMPARISON
# ===========================================================================
with tab1:
    c_filt, c_sel, c_rand = st.columns([1.4, 3.2, 0.9])
    with c_filt:
        filter_mode = st.selectbox(
            "Nhóm khách hàng",
            ["Tất cả", "Khách cũ (WARM)", "Khách mới (COLD)"],
        )
    filtered_df = list_users_by_filter(str(db_path), filter_mode)
    options_cids = filtered_df["customer_id"].astype(int).tolist()
    labels_map = {
        int(r["customer_id"]): (
            f"KH #{int(r['customer_id'])} | {r['segment']} | "
            f"Khớp {int(r['n_hits_top10'])}/{int(r['n_gt_items'])} món | {r['province']}"
        )
        for _, r in filtered_df.iterrows()
    }

    with c_rand:
        st.write("")
        if st.button("🎲 Ngẫu nhiên", use_container_width=True):
            st.session_state["picked_cid"] = random.choice(options_cids)

    default_idx = 0
    if "picked_cid" in st.session_state and st.session_state["picked_cid"] in options_cids:
        default_idx = options_cids.index(st.session_state["picked_cid"])

    with c_sel:
        selected_cid = st.selectbox(
            f"Chọn hoặc gõ mã khách hàng ({len(options_cids):,} khách)",
            options=options_cids,
            index=default_idx,
            format_func=lambda x: labels_map.get(x, str(x)),
        )
        st.session_state["picked_cid"] = int(selected_cid)

    target_cid = int(selected_cid)
    user_info, recs_df, hist_df, gt_df, latency_ms = lookup_customer(str(db_path), target_cid)

    if user_info is None:
        st.warning(f"Không tìm thấy `customer_id = {target_cid}` trong gói Demo.")
    else:
        # Compact 1-row summary strip
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Khách hàng", f"#{user_info['customer_id']}", user_info["segment"])
        m2.metric("Khu vực", user_info["province"], user_info["membership"])
        m3.metric("Lịch sử (≤ 01/25)", f"{user_info['n_hist_baskets']} giỏ", f"{user_info['n_hist_items']} lượt mua")
        m4.metric(
            "Khớp Top-10 / Thực tế",
            f"{user_info['n_hits_top10']} / {user_info['n_gt_items']} món",
            f"{user_info['n_new_item_hits_top10']} món mới" if user_info["n_new_item_hits_top10"] > 0 else "Lặp lại",
        )
        m5.metric("Tốc độ tra cứu", f"{latency_ms:.2f} ms", "SQLite Index")

        st.caption("Chú thích màu: **Xanh lá** = Khớp giữa Gợi ý Top-10 và Ground Truth T02/2025 | **Đỏ** = Không khớp")

        col_pred, col_gt = st.columns([1.35, 1.0], gap="medium")

        with col_pred:
            st.subheader("🎯 Danh sách Top-10 Món Gợi ý (Model)")
            pred_tbl = pd.DataFrame(
                {
                    "Hạng": recs_df["rank"].astype(int),
                    "Mã SP": recs_df["item_id"].astype(str),
                    "Thương hiệu": recs_df["brand"].astype(str),
                    "Giá": recs_df["price"].apply(fmt_vnd),
                    "Điểm": recs_df["score"].round(3),
                    "Kết quả": recs_df["is_hit"].map({1: "✅ Khớp", 0: "❌ Không khớp"}),
                    "Lý do gợi ý": recs_df["reason_tags"].astype(str),
                }
            )
            st.dataframe(
                _style_match_rows(pred_tbl, "Kết quả"),
                use_container_width=True,
                hide_index=True,
                height=395,
            )

        with col_gt:
            st.subheader(f"📦 Thực tế Mua trong Ground Truth T02/2025 ({len(gt_df)} món)")
            if len(gt_df) == 0:
                st.info("Khách hàng này không có giao dịch trong Ground Truth.")
            else:
                gt_tbl = pd.DataFrame(
                    {
                        "Mã SP": gt_df["item_id"].astype(str),
                        "Thương hiệu": gt_df["brand"].astype(str),
                        "Nhóm L2": gt_df["category_l2_id"].astype(int),
                        "Giá": gt_df["price"].apply(fmt_vnd),
                        "Trạng thái": gt_df["in_top10"].map({1: "✅ Khớp Top-10", 0: "❌ Không khớp"}),
                    }
                )
                st.dataframe(
                    _style_match_rows(gt_tbl, "Trạng thái"),
                    use_container_width=True,
                    hide_index=True,
                    height=395,
                )

        with st.expander(f"🧾 Xem lịch sử 10 món mua gần nhất trước 02/2025 ({len(hist_df)} món)", expanded=False):
            if len(hist_df) == 0:
                st.info("Khách Cold-start — chưa từng mua hàng trước 02/2025.")
            else:
                hist_show = pd.DataFrame(
                    {
                        "Mã SP": hist_df["item_id"].astype(str),
                        "Thương hiệu": hist_df["brand"].astype(str),
                        "Nhóm L2": hist_df["category_l2_id"].astype(int),
                        "Giá": hist_df["price"].apply(fmt_vnd),
                        "Số lần mua": hist_df["buy_count"].astype(int),
                        "Ngày mua cuối": hist_df["last_date_key"].apply(fmt_date),
                    }
                )
                st.dataframe(hist_show, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: ANALYTICS & 9-METHOD ABLATION STUDY
# ===========================================================================
with tab2:
    bm = final_rep.get("benchmarks_test", {})
    deltas = final_rep.get("ablation_deltas", {})
    full_m = bm.get("final_v2_two_stage_lambdarank", {})

    if not bm:
        st.info("Chưa có dữ liệu `final_test_report` trong DB.")
    else:
        d_m2 = deltas.get("full_v2_vs_m2_only", {}).get("all", {})
        d_v1 = deltas.get("full_v2_vs_v1_two_stage", {}).get("all", {})
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("ALL Recall@10", f"{full_m['all']['recall@10']*100:.2f}%", f"+{d_m2.get('recall@10_pct', 0):.2f}% vs Chỉ M²")
        k2.metric("ALL NDCG@10", f"{full_m['all']['ndcg@10']*100:.2f}%", f"+{d_m2.get('ndcg@10_pct', 0):.2f}% vs Chỉ M²")
        k3.metric("WARM Recall@10", f"{full_m['warm']['recall@10']*100:.2f}%", f"+{d_v1.get('recall@10_pct', 0):.2f}% ALL vs v1")
        k4.metric("COLD Recall@10", f"{full_m['cold']['recall@10']*100:.2f}%", "+66.7% vs Baseline v1")

        st.divider()
        col_a, col_b = st.columns([1.15, 1.0])
        with col_a:
            st.subheader("🔬 Ablation Study: M² vs LightGBM vs Two-Stage")
            seg_pick = st.radio(
                "Phân khúc:",
                ["all", "warm", "cold"],
                format_func=lambda s: {"all": "Tất cả (ALL)", "warm": "Khách cũ (WARM)", "cold": "Khách mới (COLD)"}[s],
                horizontal=True,
            )
            ab_items = [
                ("baseline_1_m2", "Chỉ M² (Bài báo gốc)"),
                ("ablation_lgbm_only_no_m2", "Chỉ LightGBM (Không M²)"),
                ("baseline_v1_two_stage", "Two-Stage v1 (Baseline)"),
                ("final_v2_two_stage_lambdarank", "Two-Stage v2 FULL"),
            ]
            ab_rows = []
            for key, lbl in ab_items:
                if key in bm and seg_pick in bm[key]:
                    ab_rows.append({"Mô hình": lbl, "Chỉ số": "Recall@10", "Giá trị": bm[key][seg_pick]["recall@10"]})
                    ab_rows.append({"Mô hình": lbl, "Chỉ số": "NDCG@10", "Giá trị": bm[key][seg_pick]["ndcg@10"]})
            fig_ab = px.bar(
                pd.DataFrame(ab_rows),
                x="Mô hình",
                y="Giá trị",
                color="Chỉ số",
                barmode="group",
                text_auto=".4f",
                color_discrete_map={"Recall@10": "#e11d48", "NDCG@10": "#0ea5e9"},
            )
            fig_ab.update_layout(height=380, margin=dict(t=20, b=20))
            st.plotly_chart(fig_ab, use_container_width=True)

        with col_b:
            st.subheader("🧠 Top-15 Đặc trưng quan trọng nhất")
            fi_df = pd.DataFrame(final_rep.get("feature_importance_final", [])).head(15).iloc[::-1]
            fi_df["Nhóm"] = fi_df["feature"].apply(lambda f: "Đặc trưng từ M²" if f.startswith("m2_") else "Hành vi & Ngữ cảnh")
            fig_fi = px.bar(
                fi_df,
                x="gain_pct",
                y="feature",
                color="Nhóm",
                orientation="h",
                text_auto=".2f",
                color_discrete_map={"Đặc trưng từ M²": "#e11d48", "Hành vi & Ngữ cảnh": "#3b82f6"},
                labels={"gain_pct": "Tỷ trọng Gain (%)", "feature": "Đặc trưng"},
            )
            fig_fi.update_layout(height=410, margin=dict(t=20, b=20), legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig_fi, use_container_width=True)

        st.subheader("📈 Bảng đối chiếu 9 phương pháp (100% Tập Test — 644,970 khách hàng)")
        ordered = [
            ("baseline_0_pop30d", "1. Pop 30d (1 tầng)"),
            ("baseline_05_poep", "2. POEP (1 tầng)"),
            ("stage1_v2_itemcf_top30", "3. Item-CF 180d (1 tầng)"),
            ("stage1_v2_als_top30", "4. ALS (1 tầng)"),
            ("baseline_1_m2", "5. M²-gp²t (Bài báo gốc — Chỉ M²)"),
            ("ablation_lgbm_only_no_m2", "6. Chỉ LightGBM — KHÔNG có M²"),
            ("ablation_lgbm_no_m2_features", "7. Two-Stage v2 — Bỏ 5 đặc trưng M²"),
            ("baseline_v1_two_stage", "8. Two-Stage v1 (Baseline 19 feat)"),
            ("final_v2_two_stage_lambdarank", "9. Two-Stage v2 FULL (44 feat, LambdaRank)"),
        ]
        tbl_rows = []
        for k, lbl in ordered:
            if k not in bm:
                continue
            m = bm[k]
            tbl_rows.append(
                {
                    "Phương pháp": lbl,
                    "ALL R@10": round(m["all"]["recall@10"], 4),
                    "ALL NDCG@10": round(m["all"]["ndcg@10"], 4),
                    "ALL MAP@10": round(m["all"]["map@10"], 4),
                    "WARM R@10": round(m["warm"]["recall@10"], 4),
                    "COLD R@10": round(m["cold"]["recall@10"], 4),
                }
            )
        st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3: INTERACTIVE MLOPS LIFECYCLE VERIFICATION (REAL src/mlops_lifecycle.py)
# ===========================================================================
with tab3:
    st.subheader("🔄 Kiểm chứng Vòng đời Tự Cải Tiến (MLOps — `src/mlops_lifecycle.py`)")
    st.caption(
        "Gọi trực tiếp các hàm thật trong `src/mlops_lifecycle.py` (lưu tại `demo/mlops/registry.json`) "
        "— dùng để kiểm chứng 3 cơ chế: **Giám sát Drift**, **Cổng duyệt Champion vs Challenger**, và **Rollback**."
    )

    demo_paths = PathConfig(
        raw_dir=Path(__file__).resolve().parent,
        processed_dir=Path(__file__).resolve().parent,
    )
    mlops_cfg = MLOpsConfig()

    def _init_demo_registry(force_reset: bool = False) -> Dict[str, Any]:
        reg = load_registry(demo_paths)
        if force_reset or reg["champion"] is None:
            reg = {"champion": None, "history": [], "drift_logs": [], "updated_at": None}
            save_registry(reg, demo_paths)
            bm_src = final_rep.get("benchmarks_test", {})
            v1_m = bm_src.get("baseline_v1_two_stage", {}).get(
                "all", {"recall@10": 0.28291, "ndcg@10": 0.27152, "map@10": 0.20729}
            )
            v2_m = bm_src.get("final_v2_two_stage_lambdarank", {}).get(
                "all", {"recall@10": 0.29625, "ndcg@10": 0.28098, "map@10": 0.21449}
            )
            register_candidate_model(
                version="v1.0-lgbm-binary",
                model_path="stage2/lgbm_baseline_v1.txt",
                metrics_all=v1_m,
                data_period="01/2024 → 12/2024",
                notes="Baseline v1 (2 nguồn + 19 đặc trưng)",
                paths=demo_paths,
                cfg=mlops_cfg,
            )
            register_candidate_model(
                version="v2.0-lgbm-lambdarank",
                model_path="final_test/lgbm_v2_lambdarank_final.txt",
                metrics_all=v2_m,
                data_period="01/2024 → 01/2025",
                notes="Two-Stage v2 (4 nguồn + 44 đặc trưng)",
                paths=demo_paths,
                cfg=mlops_cfg,
            )
            reg = load_registry(demo_paths)
        return reg

    reg = _init_demo_registry(force_reset=False)
    champ = reg["champion"]

    # --- 1. Active Champion & Rollback ---
    st.markdown("#### 1. Mô hình đang chạy trên Production (`Champion`)")
    k1, k2, k3, k4 = st.columns([2.2, 1.1, 1.1, 1.6])
    k1.metric("Phiên bản đang chạy", champ["version"], champ["data_period"])
    k2.metric("Recall@10", f"{champ['metrics_all'].get('recall@10', 0):.4f}")
    k3.metric("NDCG@10", f"{champ['metrics_all'].get('ndcg@10', 0):.4f}")
    with k4:
        b_rb, b_rs = st.columns(2)
        if b_rb.button("↩️ Rollback", use_container_width=True, help="Khôi phục bản Champion cũ hơn"):
            try:
                restored = rollback_champion(demo_paths)
                st.success(f"Đã khôi phục về `{restored['version']}`!")
                st.rerun()
            except RuntimeError as exc:
                st.warning(str(exc))
        if b_rs.button("🔄 Reset", use_container_width=True, help="Đưa Registry về trạng thái mặc định v1 → v2"):
            _init_demo_registry(force_reset=True)
            st.rerun()

    st.divider()

    # --- 2. Drift Monitoring + Champion vs Challenger side-by-side ---
    col_drift, col_gate = st.columns(2, gap="large")

    with col_drift:
        st.markdown("#### 2. Giám sát tụt phong độ (`check_drift`)")
        base_r10 = float(champ["metrics_all"].get("recall@10", 0.2963))
        base_cold = 0.2097
        sim_r10 = st.slider(
            "Giả lập Recall@10 thực tế tháng tới",
            min_value=0.2200,
            max_value=0.3300,
            value=round(base_r10, 4),
            step=0.0020,
            format="%.4f",
        )
        sim_cold = st.slider(
            "Giả lập tỷ lệ khách mới (Cold-start) tháng tới",
            min_value=0.10,
            max_value=0.40,
            value=0.21,
            step=0.01,
            format="%.2f",
        )
        drift_res = check_drift(
            baseline_cold_rate=base_cold,
            current_cold_rate=sim_cold,
            baseline_recall10=base_r10,
            current_recall10=sim_r10,
            period_label="Tháng kế tiếp (Giả lập)",
            cfg=mlops_cfg,
        )
        if drift_res["retrain_triggered"]:
            st.error(
                "🚨 **PHÁT HIỆN DRIFT — TỰ ĐỘNG KÍCH HOẠT TRAIN LẠI!**\n\n"
                + "\n".join(f"- {r}" for r in drift_res["reasons"])
            )
        else:
            st.success(
                f"✅ **Hệ thống ổn định** (Chênh lệch Recall@10: {-drift_res['recall_drop_pct']:+.2f}%, "
                f"Cold-start: {drift_res['cold_rate_diff']:+.2%})"
            )

    with col_gate:
        st.markdown("#### 3. Cổng kiểm duyệt (`Champion vs Challenger`)")
        st.write("Bấm thử 2 kịch bản nạp mô hình ứng viên mới sau khi train lại:")
        g1, g2 = st.columns(2)
        if g1.button("🚀 Nạp bản TỐT hơn (v2.1)", use_container_width=True):
            out = register_candidate_model(
                version="v2.1-improved",
                model_path="final_test/lgbm_v2_1_improved.txt",
                metrics_all={"recall@10": 0.3050, "ndcg@10": 0.2890, "map@10": 0.2210},
                data_period="01/2024 → 02/2025",
                notes="Challenger mới vượt trội sau khi nạp thêm dữ liệu",
                paths=demo_paths,
                cfg=mlops_cfg,
            )
            st.session_state["last_gate"] = out["gate"]
            st.rerun()

        if g2.button("🛑 Nạp bản LỖI (v2.1-bad)", use_container_width=True):
            out = register_candidate_model(
                version="v2.1-bad-experiment",
                model_path="final_test/lgbm_v2_1_bad.txt",
                metrics_all={"recall@10": 0.2533, "ndcg@10": 0.2429, "map@10": 0.1842},
                data_period="01/2024 → 02/2025",
                notes="Challenger train lỗi / thiếu tín hiệu M²",
                paths=demo_paths,
                cfg=mlops_cfg,
            )
            st.session_state["last_gate"] = out["gate"]
            st.rerun()

        if "last_gate" in st.session_state:
            lg = st.session_state["last_gate"]
            if lg["decision"] == "PROMOTE":
                st.success(f"✅ **PROMOTE:** {lg['reason']}")
            else:
                st.error(f"❌ **REJECT:** {lg['reason']}")

    # --- 4. Registry History Table ---
    st.markdown("#### 4. Lịch sử phiên bản trong `registry.json`")
    hist_entries = [champ] + list(reversed(reg.get("history", [])))
    hist_rows = [
        {
            "Phiên bản": e["version"],
            "Trạng thái": e.get("status", ""),
            "Dữ liệu": e.get("data_period", ""),
            "Recall@10": e["metrics_all"].get("recall@10"),
            "NDCG@10": e["metrics_all"].get("ndcg@10"),
            "Quyết định Gate": e.get("gate_decision", ""),
            "Lý do": e.get("gate_reason", ""),
        }
        for e in hist_entries
    ]
    st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

