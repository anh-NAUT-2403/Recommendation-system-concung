"""Con Cưng Next-Basket Recommendation Demo (Offline Batch Lookup — Zero AI Load).

Runs smoothly on any lightweight laptop via indexed SQLite search (< 10ms).
Only requires: `pip install -r demo/requirements_demo.txt`
Launch with:   `streamlit run demo/app.py`
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config & custom styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Con Cưng — Hệ thống Gợi ý Giỏ hàng (Two-Stage M² + LightGBM)",
    page_icon="🍼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #e11d48 0%, #fb7185 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(225, 29, 72, 0.18);
    }
    .hero-banner h1 { margin: 0; font-size: 1.55rem; font-weight: 700; }
    .hero-banner p { margin: 0.35rem 0 0 0; opacity: 0.94; font-size: 0.95rem; }
    .rec-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.7rem;
        background: #ffffff;
        color: #0f172a;
        transition: box-shadow 0.15s ease;
    }
    .rec-card-hit {
        border: 2px solid #10b981;
        background: #f0fdf4;
        color: #0f172a;
    }
    .rec-card b, .rec-card-hit b {
        color: #0f172a;
    }
    .rec-rank {
        display: inline-block;
        background: #e11d48;
        color: white;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 2px 9px;
        border-radius: 999px;
        margin-right: 8px;
    }
    .rec-hit-badge {
        display: inline-block;
        background: #10b981;
        color: white;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 2px 9px;
        border-radius: 999px;
        margin-left: 6px;
    }
    .rec-new-badge {
        display: inline-block;
        background: #6366f1;
        color: white;
        font-weight: 600;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 999px;
        margin-left: 6px;
    }
    .rec-meta { color: #334155; font-size: 0.85rem; margin-top: 0.35rem; }
    .rec-reason {
        color: #0f172a;
        font-size: 0.84rem;
        margin-top: 0.4rem;
        padding: 4px 8px;
        background: #f1f5f9;
        border-radius: 6px;
        border-left: 3px solid #e11d48;
    }
    .profile-box {
        background: #f8fafc;
        color: #0f172a;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .profile-box h4, .profile-box b, .profile-box div {
        color: #0f172a;
    }
    .seg-warm {
        background: #dbeafe; color: #1d4ed8; font-weight: 700;
        padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
    }
    .seg-cold {
        background: #fef3c7; color: #b45309; font-weight: 700;
        padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Database connection & cached lookup helpers
# ---------------------------------------------------------------------------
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
def list_users_by_filter(db_path_str: str, filter_mode: str, limit: int = 200) -> pd.DataFrame:
    conn = get_conn(db_path_str)
    if filter_mode == "🌟 Khách mẫu nổi bật (có so sánh No-M²)":
        q = """
            SELECT * FROM users
            WHERE showcase_tag = 'showcase'
            ORDER BY n_hits_top10 DESC, n_new_item_hits_top10 DESC
            LIMIT ?
        """
    elif filter_mode == "🔁 Khách cũ (WARM) — Trúng cao":
        q = """
            SELECT * FROM users
            WHERE segment = 'WARM' AND n_hits_top10 >= 2
            ORDER BY n_hits_top10 DESC, n_hist_baskets DESC
            LIMIT ?
        """
    elif filter_mode == "✨ Khách cũ (WARM) — Đoán trúng món MỚI":
        q = """
            SELECT * FROM users
            WHERE segment = 'WARM' AND n_new_item_hits_top10 >= 1
            ORDER BY n_new_item_hits_top10 DESC, n_hits_top10 DESC
            LIMIT ?
        """
    elif filter_mode == "❄️ Khách mới (COLD) — Trúng thật":
        q = """
            SELECT * FROM users
            WHERE segment = 'COLD' AND n_hits_top10 >= 1
            ORDER BY n_hits_top10 DESC, n_gt_items DESC
            LIMIT ?
        """
    else:
        q = "SELECT * FROM users ORDER BY n_hits_top10 DESC LIMIT ?"
    return pd.read_sql_query(q, conn, params=(limit,))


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


# ---------------------------------------------------------------------------
# Sidebar: DB Path & Quick info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🍼 Con Cưng RecSys Demo")
    st.caption("Chế độ **Offline Batch Search** — 0% tải AI/GPU trên laptop.")
    custom_db = st.text_input(
        "Đường dẫn file `concung_demo.db`",
        value="",
        placeholder="Tự động tìm trong demo/concung_demo.db",
    )
    db_path = _resolve_db_path(custom_db)

    if db_path is None:
        st.error(
            "Chưa tìm thấy file `concung_demo.db`!\n\n"
            "Hãy chạy **Notebook 07** trên Colab (~1 phút), tải file "
            "`concung_demo.db` (~15 MB) về đặt cùng thư mục `demo/` "
            "hoặc nhập đường dẫn vào ô trên."
        )
        st.stop()

    meta = load_metadata(str(db_path))
    bundle_info = meta.get("bundle_info", {})
    final_rep = meta.get("final_test_report", {})

    st.success(f"Đã nạp DB: `{db_path.name}` ({db_path.stat().st_size / (1024*1024):.1f} MB)")
    st.metric("Số khách trong gói Demo", f"{bundle_info.get('n_demo_users', 0):,}")
    c1, c2 = st.columns(2)
    c1.metric("Khách cũ", f"{bundle_info.get('n_warm_users', 0):,}")
    c2.metric("Khách mới", f"{bundle_info.get('n_cold_users', 0):,}")
    st.divider()
    st.markdown(
        "**Kiến trúc đang chạy:**\n"
        "- Stage 1 v2: `M²` + `ALS` + `Item-CF` + `Pop`\n"
        "- Stage 2 v2: `LightGBM LambdaRank` (44 feat)\n"
        "- Serving: Pre-computed SQLite Cache"
    )

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🍼 Hệ thống Gợi ý Giỏ hàng Tiếp theo — Con Cưng (Two-Stage M² + LightGBM)</h1>
        <p>Demo tra cứu siêu tốc (&lt; 10ms) từ kết quả chấm sẵn trên 100% tập Ground Truth Tháng 02/2025 (644,970 khách hàng)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "🛍️ Demo Gợi ý Khách hàng",
        "📊 Hiệu năng & Ablation Study (9 Phương pháp)",
        "⚙️ Kiến trúc Batch Serving (Laptop nhẹ)",
    ]
)

# ===========================================================================
# TAB 1: LIVE CUSTOMER RECOMMENDATION LOOKUP
# ===========================================================================
with tab1:
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 2.2, 1.3, 1.5])
    with ctrl1:
        filter_mode = st.selectbox(
            "Lọc nhóm khách hàng mẫu",
            [
                "🌟 Khách mẫu nổi bật (có so sánh No-M²)",
                "🔁 Khách cũ (WARM) — Trúng cao",
                "✨ Khách cũ (WARM) — Đoán trúng món MỚI",
                "❄️ Khách mới (COLD) — Trúng thật",
                "📋 Tất cả khách trong gói Demo",
            ],
        )
    filtered_df = list_users_by_filter(str(db_path), filter_mode, limit=200)
    if len(filtered_df) == 0:
        filtered_df = list_users_by_filter(str(db_path), "📋 Tất cả khách trong gói Demo", limit=200)

    options_cids = filtered_df["customer_id"].astype(int).tolist()
    labels_map = {
        int(r["customer_id"]): (
            f"KH #{int(r['customer_id'])} | {r['segment']} | "
            f"Trúng {int(r['n_hits_top10'])}/{int(r['n_gt_items'])} món"
            + (f" ({int(r['n_new_item_hits_top10'])} mới)" if int(r["n_new_item_hits_top10"]) > 0 else "")
            + f" | {r['province']}"
        )
        for _, r in filtered_df.iterrows()
    }

    with ctrl2:
        selected_cid = st.selectbox(
            "Chọn khách hàng từ danh sách",
            options=options_cids,
            format_func=lambda x: labels_map.get(x, str(x)),
        )
    with ctrl3:
        manual_cid_str = st.text_input(
            "Hoặc nhập `customer_id`",
            value="",
            placeholder="VD: 847735",
        )
    with ctrl4:
        st.write("")
        show_gt = st.toggle("Đối chiếu đáp án T02/2025", value=True)

    target_cid = int(manual_cid_str.strip()) if manual_cid_str.strip().isdigit() else int(selected_cid)
    user_info, recs_df, hist_df, gt_df, latency_ms = lookup_customer(str(db_path), target_cid)

    if user_info is None:
        st.warning(
            f"Không tìm thấy `customer_id = {target_cid}` trong gói Demo "
            f"({bundle_info.get('n_demo_users', 0):,} khách mẫu). Hãy chọn từ danh sách bên trái!"
        )
    else:
        left_col, right_col = st.columns([1.15, 1.85], gap="large")

        with left_col:
            seg = user_info["segment"]
            seg_html = (
                '<span class="seg-warm">WARM — Khách cũ</span>'
                if seg == "WARM"
                else '<span class="seg-cold">COLD — Khách mới tinh</span>'
            )
            st.markdown(
                f"""
                <div class="profile-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <h4 style="margin:0;">👤 Khách hàng #{user_info['customer_id']}</h4>
                        {seg_html}
                    </div>
                    <hr style="margin:0.6rem 0;">
                    <div><b>Khu vực:</b> {user_info['province']} ({user_info['region']})</div>
                    <div><b>Giới tính:</b> {user_info['gender']} &nbsp;|&nbsp; <b>Hạng:</b> {user_info['membership']}</div>
                    <div><b>Kênh / App:</b> {user_info['install_app']} &nbsp;|&nbsp; <b>Cửa hàng:</b> #{user_info['location']}</div>
                    <div style="margin-top:0.5rem;">
                        <b>Lịch sử (đến 01/2025):</b> {user_info['n_hist_baskets']} giỏ hàng / {user_info['n_hist_items']} lượt mua
                    </div>
                    <div style="color:#64748b;font-size:0.8rem;margin-top:0.4rem;">
                        ⚡ Tốc độ tra cứu SQLite: <b>{latency_ms:.2f} ms</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if show_gt:
                hit_rate_str = (
                    f"{user_info['n_hits_top10']}/{user_info['n_gt_items']} món thật"
                    if user_info["n_gt_items"] > 0
                    else "0 món"
                )
                k1, k2 = st.columns(2)
                k1.metric("Trúng trong Top-10", hit_rate_str)
                k2.metric("Trúng món MỚI (chưa từng mua)", f"{user_info['n_new_item_hits_top10']} món")

            st.markdown("#### 🧾 Lịch sử mua gần nhất (≤ 01/2025)")
            if len(hist_df) == 0:
                st.info(
                    "Khách hàng này **chưa có lịch sử mua hàng trước 02/2025** (Cold-start). "
                    "Hệ thống tự động sử dụng **Local Popularity (theo tỉnh/cửa hàng)** kết hợp "
                    "**5 đặc trưng nhân khẩu học** để gợi ý."
                )
            else:
                hist_show = hist_df.copy()
                hist_show["Ngày mua cuối"] = hist_show["last_date_key"].apply(fmt_date)
                hist_show["Giá"] = hist_show["price"].apply(fmt_vnd)
                hist_show = hist_show.rename(
                    columns={
                        "item_id": "Mã SP",
                        "brand": "Thương hiệu",
                        "category_l2_id": "Nhóm L2",
                        "buy_count": "Số lần",
                    }
                )
                st.dataframe(
                    hist_show[["Mã SP", "Thương hiệu", "Nhóm L2", "Giá", "Số lần", "Ngày mua cuối"]],
                    use_container_width=True,
                    hide_index=True,
                )

            if show_gt and len(gt_df) > 0:
                with st.expander(f"📦 Xem toàn bộ giỏ hàng mua thật T02/2025 ({len(gt_df)} món)", expanded=False):
                    gt_show = gt_df.copy()
                    gt_show["Trạng thái"] = gt_show["in_top10"].map({1: "✅ Trúng Top-10", 0: "Chưa vào Top-10"})
                    gt_show["Giá"] = gt_show["price"].apply(fmt_vnd)
                    gt_show = gt_show.rename(
                        columns={"item_id": "Mã SP", "brand": "Thương hiệu", "category_l2_id": "Nhóm L2"}
                    )
                    st.dataframe(
                        gt_show[["Mã SP", "Thương hiệu", "Nhóm L2", "Giá", "Trạng thái"]],
                        use_container_width=True,
                        hide_index=True,
                    )

        with right_col:
            st.markdown("#### 🎯 Top-10 Sản phẩm Hệ thống Gợi ý (Two-Stage v2 — LambdaRank)")
            for _, row in recs_df.iterrows():
                is_hit = int(row["is_hit"]) == 1
                is_new = int(row.get("ui_buy_count", 0) or 0) == 0 and seg == "WARM"
                card_cls = "rec-card rec-card-hit" if (show_gt and is_hit) else "rec-card"
                hit_badge = (
                    '<span class="rec-hit-badge">✅ KHÁCH MUA THẬT T02/2025</span>'
                    if (show_gt and is_hit)
                    else ""
                )
                new_badge = '<span class="rec-new-badge">✨ MÓN MỚI</span>' if is_new else ""

                src_parts = []
                if pd.notna(row.get("m2_rank")) and int(row["m2_rank"]) >= 0:
                    src_parts.append(f"M² #{int(row['m2_rank']) + 1}")
                if pd.notna(row.get("als_rank")) and int(row["als_rank"]) >= 0:
                    src_parts.append(f"ALS #{int(row['als_rank']) + 1}")
                if pd.notna(row.get("itemcf_rank")) and int(row["itemcf_rank"]) >= 0:
                    src_parts.append(f"Item-CF #{int(row['itemcf_rank']) + 1}")
                if pd.notna(row.get("no_m2_rank")) and int(row["no_m2_rank"]) > 0:
                    src_parts.append(f"LGBM không M²: #{int(row['no_m2_rank'])}")
                src_text = " &nbsp;|&nbsp; ".join(src_parts) if src_parts else "Pop khu vực / Toàn quốc"

                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div>
                            <span class="rec-rank">#{int(row['rank'])}</span>
                            <b>Mã SP: {row['item_id']}</b> &nbsp;•&nbsp;
                            <b>{row['brand']}</b> &nbsp;•&nbsp;
                            <span style="color:#e11d48;font-weight:700;">{fmt_vnd(row['price'])}</span>
                            {new_badge}{hit_badge}
                        </div>
                        <div class="rec-meta">
                            Nhóm hàng: L1={int(row['category_l1_id'])} / L2={int(row['category_l2_id'])} / L3={int(row['category_l3_id'])}
                            &nbsp;|&nbsp; Độ tuổi: <b>{row['age_group']}</b>
                            &nbsp;|&nbsp; Điểm xếp hạng: <b>{float(row['score']):.3f}</b>
                        </div>
                        <div class="rec-meta">
                            So sánh nguồn: {src_text}
                        </div>
                        <div class="rec-reason">{row['reason_tags']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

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
        k1.metric(
            "ALL Recall@10 (644,970 KH)",
            f"{full_m['all']['recall@10']*100:.2f}%",
            f"+{d_m2.get('recall@10_pct', 0):.2f}% vs Chỉ M²",
        )
        k2.metric(
            "ALL NDCG@10",
            f"{full_m['all']['ndcg@10']*100:.2f}%",
            f"+{d_m2.get('ndcg@10_pct', 0):.2f}% vs Chỉ M²",
        )
        k3.metric(
            "WARM Recall@10 (Khách cũ)",
            f"{full_m['warm']['recall@10']*100:.2f}%",
            f"+{d_v1.get('recall@10_pct', 0):.2f}% ALL vs v1",
        )
        k4.metric(
            "COLD Recall@10 (Khách mới)",
            f"{full_m['cold']['recall@10']*100:.2f}%",
            "+66.7% vs Baseline v1",
        )

        st.divider()

        col_a, col_b = st.columns([1.15, 1.0])
        with col_a:
            st.markdown("#### 🔬 Ablation Study: Chứng minh hiệu quả kết hợp `M² + Two-Stage`")
            seg_pick = st.radio(
                "Chọn phân khúc khách hàng:",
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
            fig_ab.update_layout(height=390, margin=dict(t=20, b=20))
            st.plotly_chart(fig_ab, use_container_width=True)

        with col_b:
            st.markdown("#### 🧠 Top-15 Đặc trưng quan trọng nhất (Đỏ = từ M²)")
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
            fig_fi.update_layout(height=420, margin=dict(t=20, b=20), legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("#### 📈 Bảng đối chiếu đầy đủ 9 phương pháp trên 100% tập Test (Tháng 02/2025)")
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
# TAB 3: OFFLINE BATCH SERVING ARCHITECTURE
# ===========================================================================
with tab3:
    st.markdown("### ⚙️ Kiến trúc Offline Batch Pre-computation (Giải pháp chạy mượt trên mọi Laptop)")
    st.markdown(
        """
        Để hệ thống gợi ý cho **644,970 khách hàng × 27,332 sản phẩm** vận hành mượt mà trên cả máy tính cấu hình yếu
        (không cần GPU, không cần cài PyTorch/LightGBM), hệ thống tách biệt hoàn toàn **2 pha**:

        1. **Pha Offline (Chạy định kỳ trên Server / Google Colab):**
           - Chạy **Stage 1 v2 (4 nguồn: `M²` + `ALS` + `Item-CF` + `Pop`)** tạo ~107 ứng viên/khách.
           - Chạy **Stage 2 v2 (`LightGBM LambdaRank`, 44 đặc trưng)** xếp hạng lại toàn bộ và lấy **Top-10** kèm nhãn giải thích.
           - Đóng gói kết quả vào kho tra cứu có đánh chỉ mục (`SQLite` cho Demo / `Redis` cho Production).
        2. **Pha Online (Chạy trên Laptop Demo / App Khách hàng):**
           - Khi người dùng mở app hoặc tra cứu `customer_id`, giao diện **chỉ thực hiện truy vấn chỉ mục (Index Lookup)**.
           - Thời gian phản hồi thực tế: **< 5–10 mili-giây**, tiêu thụ **< 100 MB RAM**!
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Dung lượng file Demo DB", f"{db_path.stat().st_size / (1024*1024):.2f} MB")
    c2.metric("Số khách sẵn sàng tra cứu", f"{bundle_info.get('n_demo_users', 0):,}")
    c3.metric("Tổng dòng gợi ý chấm sẵn", f"{bundle_info.get('n_recommendations', 0):,}")
