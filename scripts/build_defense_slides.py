"""Generate 11-slide Thesis Defense PowerPoint (.pptx) in Pink & Blue Modern style.

Uses 100% verified metrics from the completed 644,970-user Feb 2025 Test evaluation
(`final_test_report.json`) and embeds full 10-minute Vietnamese speaker notes.
Upload the resulting `.pptx` directly into Canva (1-click import) or PowerPoint.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Color Palette (Pink & Blue Playful Modern — Con Cưng Edition)
# ---------------------------------------------------------------------------
BG_HEX = "#FDFBFA"
NAVY_HEX = "#1E3A5F"
ROSE_HEX = "#E11D48"
PINK_HEX = "#F6C6D8"
PINK_LIGHT_HEX = "#FCE7F0"
BLUE_HEX = "#8EC5EE"
BLUE_LIGHT_HEX = "#E6F2FC"
TEAL_HEX = "#10B981"
SLATE_HEX = "#475569"
MUTED_HEX = "#94A3B8"
WHITE_HEX = "#FFFFFF"

BG = RGBColor(0xFD, 0xFB, 0xFA)
NAVY = RGBColor(0x1E, 0x3A, 0x5F)
ROSE = RGBColor(0xE1, 0x1D, 0x48)
PINK = RGBColor(0xF6, 0xC6, 0xD8)
PINK_LIGHT = RGBColor(0xFC, 0xE7, 0xF0)
BLUE = RGBColor(0x8E, 0xC5, 0xEE)
BLUE_LIGHT = RGBColor(0xE6, 0xF2, 0xFC)
TEAL = RGBColor(0x10, 0xB9, 0x81)
SLATE = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)

FONT = "DejaVu Sans"

OUT_DIR = Path("docs")
CHART_DIR = OUT_DIR / "slide_charts"
OUT_PPTX = OUT_DIR / "Slide_Bao_Ve_ConCung_TwoStage_M2_LightGBM.pptx"


# ---------------------------------------------------------------------------
# 1. Generate Crisp High-Res Charts (250 DPI)
# ---------------------------------------------------------------------------
def generate_charts() -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    paths: dict[str, Path] = {}

    # --- Chart 1: 9-Method Comparison on 100% TEST (644,970 users) ---
    methods = [
        "1. Pop 30d (1 tầng)",
        "2. Item-CF 180d (1 tầng)",
        "3. ALS (1 tầng)",
        "4. POEP (1 tầng)",
        "5. Chỉ LightGBM (Không M²)",
        "6. M²-gp²t (Bài báo gốc)",
        "7. Two-Stage v1 (Baseline)",
        "8. Two-Stage v2 (Bỏ 5 feat M²)",
        "9. Two-Stage v2 FULL (Đề xuất)",
    ]
    r10 = [0.0508, 0.0734, 0.1718, 0.2285, 0.2533, 0.2656, 0.2829, 0.2938, 0.2963]
    ndcg = [0.0468, 0.0618, 0.1236, 0.2046, 0.2429, 0.2439, 0.2715, 0.2790, 0.2810]
    y = np.arange(len(methods))
    h = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 4.9), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    r_colors = [BLUE_HEX] * 8 + [ROSE_HEX]
    n_colors = ["#CBD5E1"] * 8 + ["#F472B6"]
    ax.barh(y - h / 2, r10, height=h, color=r_colors, label="Recall@10")
    ax.barh(y + h / 2, ndcg, height=h, color=n_colors, label="NDCG@10")
    for i, (rv, nv) in enumerate(zip(r10, ndcg)):
        fw = "bold" if i == 8 else "normal"
        col = ROSE_HEX if i == 8 else NAVY_HEX
        ax.text(rv + 0.004, i - h / 2, f"{rv:.4f}", va="center", fontsize=8.5, fontweight=fw, color=col)
        ax.text(nv + 0.004, i + h / 2, f"{nv:.4f}", va="center", fontsize=8.0, color=SLATE_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9.2, color=NAVY_HEX)
    ax.get_yticklabels()[8].set_fontweight("bold")
    ax.get_yticklabels()[8].set_color(ROSE_HEX)
    ax.set_xlim(0, 0.345)
    ax.set_xlabel("Điểm số trên 100% tập Test (644,970 khách hàng — T02/2025)", fontsize=9, color=SLATE_HEX)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor=WHITE_HEX, fontsize=9)
    plt.tight_layout()
    p1 = CHART_DIR / "chart_9methods.png"
    fig.savefig(p1, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["9methods"] = p1

    # --- Chart 2: Ablation Study (ALL / WARM / COLD) ---
    labels = ["Chỉ M²\n(Bài báo)", "Chỉ LGBM\n(Không M²)", "Two-Stage\nv1", "Two-Stage\nv2 FULL"]
    data_ab = {
        "Tất cả (ALL)": ([0.2656, 0.2533, 0.2829, 0.2963], [0.2439, 0.2429, 0.2715, 0.2810]),
        "Khách cũ (WARM)": ([0.3275, 0.3075, 0.3501, 0.3617], [0.3007, 0.2968, 0.3363, 0.3450]),
        "Khách mới (COLD)": ([0.0322, 0.0490, 0.0298, 0.0496], [0.0299, 0.0398, 0.0275, 0.0398]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), facecolor=BG_HEX)
    bar_cols = ["#94A3B8", "#F59E0B", BLUE_HEX, ROSE_HEX]
    for ax, (title, (rv, nv)) in zip(axes, data_ab.items()):
        ax.set_facecolor(BG_HEX)
        x = np.arange(len(labels))
        w = 0.38
        b1 = ax.bar(x - w / 2, rv, width=w, color=bar_cols, label="Recall@10")
        b2 = ax.bar(x + w / 2, nv, width=w, color=bar_cols, alpha=0.45, edgecolor=NAVY_HEX, linewidth=0.7, label="NDCG@10")
        for bars in (b1, b2):
            for bar in bars:
                hh = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, hh + max(rv) * 0.025, f"{hh:.3f}", ha="center", va="bottom", fontsize=7.6, color=NAVY_HEX, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2, color=NAVY_HEX)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY_HEX, pad=8)
        ax.set_ylim(0, max(rv) * 1.24)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=8, loc="upper left", frameon=True, facecolor=WHITE_HEX)
    plt.tight_layout()
    p2 = CHART_DIR / "chart_ablation.png"
    fig.savefig(p2, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["ablation"] = p2

    # --- Chart 3: Top-12 Feature Importance (Red = M², Blue = Behavior/Context) ---
    feats = [
        ("m2_r_hat", 33.48),
        ("m2_p_ugp", 14.48),
        ("ui_days_since_last", 10.30),
        ("m2_rank", 6.23),
        ("m2_s_tpi", 4.61),
        ("user_recency_days", 3.82),
        ("brand_code", 3.82),
        ("category_l3_id", 3.40),
        ("category_l2_id", 2.42),
        ("item_pop_7d", 2.06),
        ("ui_recency_over_interval", 1.90),
        ("num_sources", 1.74),
    ][::-1]
    f_names = [f[0] for f in feats]
    f_vals = [f[1] for f in feats]
    f_cols = [ROSE_HEX if n.startswith("m2_") else BLUE_HEX for n in f_names]

    fig, ax = plt.subplots(figsize=(6.4, 4.3), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    ax.barh(f_names, f_vals, color=f_cols, height=0.68)
    for i, v in enumerate(f_vals):
        ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold", color=NAVY_HEX)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Tỷ trọng đóng góp Gain (%)", fontsize=9, color=SLATE_HEX)
    ax.set_title("Top-12 Feature Importance (Đỏ = 5 đặc trưng M²: 59.36%)", fontsize=9.8, fontweight="bold", color=NAVY_HEX, pad=8)
    ax.tick_params(axis="y", labelsize=8.6, colors=NAVY_HEX)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p3 = CHART_DIR / "chart_fi.png"
    fig.savefig(p3, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["fi"] = p3

    # --- Chart 4: Stage 1 Pool Recall v1 vs v2 (TEST) ---
    segs = ["Tất cả (ALL)", "Khách cũ (WARM)", "Khách mới (COLD)"]
    s1_v1 = [0.4235, 0.5114, 0.0923]
    s1_v2 = [0.4832, 0.5767, 0.1309]
    x = np.arange(len(segs))
    w = 0.34
    fig, ax = plt.subplots(figsize=(5.6, 3.5), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    b1 = ax.bar(x - w / 2, s1_v1, width=w, color=BLUE_HEX, label="Stage 1 v1 (2 nguồn)")
    b2 = ax.bar(x + w / 2, s1_v2, width=w, color=ROSE_HEX, label="Stage 1 v2 (4 nguồn)")
    for bars in (b1, b2):
        for bar in bars:
            hh = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hh + 0.012, f"{hh*100:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_HEX)
    ax.set_xticks(x)
    ax.set_xticklabels(segs, fontsize=9, color=NAVY_HEX)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Pool Recall (Trần Stage 1)", fontsize=9, color=SLATE_HEX)
    ax.set_title("Nâng cấp phễu lọc Stage 1 trên tập Test", fontsize=10, fontweight="bold", color=NAVY_HEX)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor=WHITE_HEX)
    plt.tight_layout()
    p4 = CHART_DIR / "chart_stage1.png"
    fig.savefig(p4, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["stage1"] = p4

    return paths


# ---------------------------------------------------------------------------
# 2. Slide Drawing Helpers (Pink & Blue Playful Modern Template)
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor = BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_oval(slide, left, top, width, height, color: RGBColor) -> None:
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, left, top, width, height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()


def add_rounded_box(
    slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None
):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(1.2)
    else:
        sh.line.fill.background()
    return sh


def add_text(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    size: int = 14,
    bold: bool = False,
    color: RGBColor = NAVY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: list[tuple[str, str]],
    size: int = 13.5,
    space_after: int = 8,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        r0 = p.add_run()
        r0.text = "●  "
        r0.font.name = FONT
        r0.font.size = Pt(size - 2)
        r0.font.color.rgb = ROSE
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = SLATE
    return tb


def add_chrome(slide, slide_num: int, total: int, badge: str, title: str, subtitle: str = "") -> None:
    """Consistent Pink & Blue Modern corner accents + clean header + page number."""
    set_slide_bg(slide)
    # Soft pastel corner blobs (same playful motif as the chosen Canva template)
    add_oval(slide, Inches(11.9), Inches(-0.75), Inches(2.2), Inches(2.2), PINK)
    add_oval(slide, Inches(-0.9), Inches(6.25), Inches(2.1), Inches(2.1), BLUE)
    add_oval(slide, Inches(12.25), Inches(6.6), Inches(1.5), Inches(1.5), PINK_LIGHT)

    # Category pill badge
    pill = add_rounded_box(slide, Inches(0.65), Inches(0.32), Inches(2.5), Inches(0.34), PINK_LIGHT)
    pill.adjustments[0] = 0.5
    add_text(slide, Inches(0.72), Inches(0.35), Inches(2.36), Inches(0.28), badge, size=10.5, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    # Slide title
    add_text(slide, Inches(0.65), Inches(0.72), Inches(11.2), Inches(0.55), title, size=23, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, Inches(0.65), Inches(1.24), Inches(11.4), Inches(0.35), subtitle, size=12, color=SLATE)

    # Footer
    add_text(
        slide,
        Inches(0.65),
        Inches(7.08),
        Inches(9.0),
        Inches(0.3),
        "Đồ án: Hệ thống Gợi ý Giỏ hàng Tiếp theo Con Cưng (Two-Stage M² + LightGBM)",
        size=9.5,
        color=SLATE,
    )
    add_text(
        slide,
        Inches(11.6),
        Inches(7.08),
        Inches(1.1),
        Inches(0.3),
        f"{slide_num} / {total}",
        size=10,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
    )


def add_kpi_card(slide, left, top, width, height, value: str, label: str, sub: str, accent: RGBColor = ROSE, bg: RGBColor = WHITE):
    add_rounded_box(slide, left, top, width, height, bg, border_color=BORDER)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left + Inches(0.15), top + Inches(0.12), width - Inches(0.3), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    add_text(slide, left + Inches(0.12), top + Inches(0.26), width - Inches(0.24), Inches(0.5), value, size=24, bold=True, color=accent, align=PP_ALIGN.CENTER)
    add_text(slide, left + Inches(0.12), top + Inches(0.78), width - Inches(0.24), Inches(0.32), label, size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    if sub:
        add_text(slide, left + Inches(0.12), top + Inches(1.08), width - Inches(0.24), Inches(0.32), sub, size=9.8, color=SLATE, align=PP_ALIGN.CENTER)


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


# ---------------------------------------------------------------------------
# 3. Build 11 Complete Slides (10-Minute Defense Pacing)
# ---------------------------------------------------------------------------
def build_deck() -> Path:
    charts = generate_charts()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 11

    # =========================================================================
    # SLIDE 1: COVER (Pink & Blue Playful Modern Cover)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    # Organic corner pastel blobs matching the exact chosen Canva template
    add_oval(s1, Inches(-1.1), Inches(-1.1), Inches(4.0), Inches(3.6), PINK)
    add_oval(s1, Inches(10.6), Inches(-0.9), Inches(3.6), Inches(3.2), BLUE)
    add_oval(s1, Inches(-0.9), Inches(4.8), Inches(3.8), Inches(3.5), BLUE)
    add_oval(s1, Inches(10.2), Inches(4.7), Inches(4.0), Inches(3.6), PINK)

    # Top badge
    b_pill = add_rounded_box(s1, Inches(4.45), Inches(1.35), Inches(4.43), Inches(0.46), BLUE_LIGHT)
    b_pill.adjustments[0] = 0.5
    add_text(s1, Inches(4.5), Inches(1.4), Inches(4.33), Inches(0.36), "BÁO CÁO ĐỒ ÁN CHUYÊN NGÀNH / TỐT NGHIỆP", size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    add_text(
        s1, Inches(1.4), Inches(2.05), Inches(10.53), Inches(1.6),
        "XÂY DỰNG HỆ THỐNG GỢI Ý GIỎ HÀNG TIẾP THEO\nCHO CHUỖI BÁN LẺ CON CƯNG",
        size=31, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )
    add_text(
        s1, Inches(2.0), Inches(3.65), Inches(9.33), Inches(0.65),
        "Kiến trúc Hai tầng (Two-Stage): Kết hợp Mô hình M²-gp²t, Đa nguồn Ứng viên & LightGBM LambdaRank",
        size=16, bold=True, color=ROSE, align=PP_ALIGN.CENTER,
    )

    info_pill = add_rounded_box(s1, Inches(3.35), Inches(4.65), Inches(6.63), Inches(1.45), PINK_LIGHT, border_color=PINK)
    add_text(
        s1, Inches(3.55), Inches(4.8), Inches(6.23), Inches(1.15),
        "Sinh viên thực hiện: Phan Vũ Anh Tuấn (MSSV: 23521727)\n"
        "Giảng viên hướng dẫn: [Điền tên GVHD]\n"
        "Thời lượng trình bày: 10 phút (kèm Demo trực tiếp)",
        size=13.5, bold=False, color=NAVY, align=PP_ALIGN.CENTER,
    )
    set_notes(s1, """[0:00 – 0:20 | 20 giây]
Kính chào quý thầy cô trong hội đồng. Em là Phan Vũ Anh Tuấn.
Hôm nay em xin trình bày đề tài: "Xây dựng Hệ thống Gợi ý Giỏ hàng Tiếp theo (Next-Basket Recommendation) cho chuỗi bán lẻ Mẹ & Bé Con Cưng" theo kiến trúc Hai tầng kết hợp mô hình M² và LightGBM.
Bài trình bày gồm 10 phút, bao gồm phần Demo trực tiếp trên dữ liệu thật.""")

    # =========================================================================
    # SLIDE 2: BÀI TOÁN & 3 THÁCH THỨC THỰC TẾ
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(
        s2, 2, TOTAL, "01 • ĐẶT VẤN ĐỀ",
        "Bài toán Next-Basket Recommendation & 3 Thách thức tại Con Cưng",
        "Mục tiêu: Dự đoán Top-10 sản phẩm khách hàng sẽ mua trong tháng tiếp theo (T02/2025) từ 27,332 sản phẩm.",
    )
    add_kpi_card(s2, Inches(0.65), Inches(1.75), Inches(2.85), Inches(1.45), "38.49M", "Dòng giao dịch sạch", "13 tháng (01/2024 – 01/2025)", ROSE)
    add_kpi_card(s2, Inches(3.72), Inches(1.75), Inches(2.85), Inches(1.45), "2.57M", "Khách hàng có giao dịch", "Trong tổng 4.57M hồ sơ KH", NAVY)
    add_kpi_card(s2, Inches(6.79), Inches(1.75), Inches(2.85), Inches(1.45), "27,332", "Sản phẩm Mẹ & Bé", "Sữa, tã, ăn dặm, thời trang...", BLUE)
    add_kpi_card(s2, Inches(9.86), Inches(1.75), Inches(2.82), Inches(1.45), "~4.1 món", "Giỏ hàng TB / tháng", "Tỷ lệ mua lặp lại ~27.5%", TEAL)

    # 3 challenge cards
    challenges = [
        ("1. Quy mô lớn & Tràn RAM", "Ma trận 2.57M KH × 27,332 SP nếu bung dày tốn ~270 GB RAM; tập ứng viên lên tới ~70 triệu dòng/tháng.", PINK_LIGHT, ROSE),
        ("2. Mất cân bằng nhãn cực nặng", "Trong phễu ứng viên ~107 món/KH, có >98% nhãn âm (không mua) và <2% nhãn dương (mua thật).", BLUE_LIGHT, NAVY),
        ("3. Cold-start (~21% khách mới)", "644,970 KH tập Test có 135,235 KH mới tinh chưa từng mua trước đó → mô hình lọc cộng tác truyền thống bó tay.", PINK_LIGHT, ROSE),
    ]
    for i, (ctitle, cbody, cbg, cacc) in enumerate(challenges):
        left = Inches(0.65 + i * 4.08)
        add_rounded_box(s2, left, Inches(3.55), Inches(3.88), Inches(3.15), cbg, border_color=BORDER)
        add_text(s2, left + Inches(0.2), Inches(3.75), Inches(3.48), Inches(0.5), ctitle, size=14.5, bold=True, color=cacc)
        add_text(s2, left + Inches(0.2), Inches(4.35), Inches(3.48), Inches(2.15), cbody, size=12.8, color=NAVY)

    set_notes(s2, """[0:20 – 1:10 | 50 giây]
Bài toán đặt ra là dự đoán Top-10 sản phẩm mỗi khách hàng sẽ mua trong tháng tiếp theo trên dữ liệu thực tế của Con Cưng: gần 38.5 triệu dòng giao dịch trong 13 tháng, 2.57 triệu khách hàng và 27,332 sản phẩm.
Điểm đặc thù của ngành Mẹ & Bé là tính chu kỳ (mua tã, sữa định kỳ) xen lẫn khám phá món mới khi bé lớn lên.
Em đối mặt 3 thách thức kỹ thuật chính: (1) Dữ liệu lớn rất dễ tràn RAM, (2) Mất cân bằng nhãn trên 98% âm, và (3) Gần 21% khách hàng tập Test là khách mới tinh Cold-start.""")

    # =========================================================================
    # SLIDE 3: DỮ LIỆU & TEMPORAL SPLIT CHỐNG RÒ RỈ
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3, 3, TOTAL, "02 • DỮ LIỆU & CHIA TẬP",
        "Làm sạch Dữ liệu & Chia tập theo Thời gian (Temporal Split)",
        "Đảm bảo 6/6 Sanity Checks PASS và tuyệt đối không rò rỉ dữ liệu tương lai (Zero Data Leakage).",
    )
    # Left box: Cleaning highlights
    add_rounded_box(s3, Inches(0.65), Inches(1.75), Inches(5.35), Inches(4.95), WHITE, border_color=BORDER)
    add_text(s3, Inches(0.85), Inches(1.92), Inches(4.95), Inches(0.4), "Xử lý & Làm sạch Dữ liệu (6/6 PASS)", size=15, bold=True, color=ROSE)
    add_bullets(
        s3, Inches(0.85), Inches(2.42), Inches(4.95), Inches(4.1),
        [
            ("Giữ item_id dạng chuỗi:", "9,846/27,332 SP (~36%) có số '0' ở đầu → ánh xạ item_idx (int32)."),
            ("Gom giỏ theo (khách, ngày):", "Tạo 14.99M giỏ hàng sạch, loại bỏ trùng lặp hóa đơn trong ngày."),
            ("Không xóa sale_status = 0:", "Phát hiện ~16.5% giao dịch thật ở Ground Truth có sale_status = 0 → giữ lại làm đặc trưng."),
            ("Nhân khẩu học 0% thiếu:", "Chuẩn hóa Unicode NFC cho 6 cột user (tỉnh, vùng, giới tính, hạng, app) → chìa khóa cứu Cold-start."),
            ("Xác minh Ground Truth:", "Đối chiếu 01-2025.pkl xác nhận final_groundtruth.pkl là T02/2025 → bổ sung T01/2025 vào lịch sử."),
        ],
        size=12, space_after=9,
    )

    # Right box: 3 Temporal Windows diagram
    add_rounded_box(s3, Inches(6.25), Inches(1.75), Inches(6.42), Inches(4.95), BLUE_LIGHT, border_color=BLUE)
    add_text(s3, Inches(6.45), Inches(1.92), Inches(6.0), Inches(0.4), "3 Cửa sổ Thời gian Trượt (Sliding Temporal Split)", size=15, bold=True, color=NAVY)

    windows = [
        ("Tập TRAIN", "Lịch sử: 01/2024 → 11/2024 (11 tháng)", "Nhãn: T12/2024\n628,069 KH", WHITE, BLUE),
        ("Tập VAL (Chọn mô hình)", "Lịch sử: 01/2024 → 12/2024 (12 tháng)", "Nhãn: T01/2025\n650,348 KH", WHITE, BLUE),
        ("Tập TEST (Chấm 1 lần cuối)", "Lịch sử: 01/2024 → 01/2025 (13 tháng)", "Ground Truth T02/2025\n644,970 KH", PINK_LIGHT, ROSE),
    ]
    for i, (wname, whist, wlbl, wbg, wacc) in enumerate(windows):
        y0 = Inches(2.55 + i * 1.25)
        add_text(s3, Inches(6.45), y0 - Inches(0.02), Inches(5.8), Inches(0.28), wname, size=12, bold=True, color=NAVY)
        b_hist = add_rounded_box(s3, Inches(6.45), y0 + Inches(0.28), Inches(3.85), Inches(0.68), wbg, border_color=wacc)
        add_text(s3, Inches(6.52), y0 + Inches(0.42), Inches(3.72), Inches(0.42), whist, size=10.8, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        b_lbl = add_rounded_box(s3, Inches(10.42), y0 + Inches(0.28), Inches(2.05), Inches(0.68), wacc)
        add_text(s3, Inches(10.45), y0 + Inches(0.32), Inches(1.98), Inches(0.6), wlbl, size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    add_text(
        s3, Inches(6.45), Inches(6.22), Inches(6.0), Inches(0.38),
        "★ Final Retrain: Khóa siêu tham số trên VAL → gộp nhãn Train + Val train lại trước khi chấm Test.",
        size=10.5, bold=True, color=ROSE,
    )
    set_notes(s3, """[1:10 – 2:00 | 50 giây]
Trước khi mô hình hóa, em làm sạch 72 file dữ liệu gốc cùng dữ liệu tháng 01/2025 với 6 kiểm tra toàn vẹn đều đạt 100%.
Một phát hiện quan trọng là giữ lại các sản phẩm có sale_status=0 vì tới 16.5% đơn mua thật nằm trong nhóm này, và giữ nguyên 0 ở đầu mã sản phẩm.
Về chia tập, em dùng Temporal Split trượt theo thời gian: Train học 11 tháng dự đoán T12/2024, Validation học 12 tháng dự đoán T01/2025 để chọn siêu tham số, và cuối cùng gộp Train+Val để chấm đúng 1 lần duy nhất trên Ground Truth T02/2025 (644,970 khách hàng).""")

    # =========================================================================
    # SLIDE 4: KIẾN TRÚC TỔNG THỂ TWO-STAGE (v1 -> v2)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4, 4, TOTAL, "03 • KIẾN TRÚC HỆ THỐNG",
        "Kiến trúc Hai tầng (Two-Stage): Lọc Đa nguồn → Tái xếp hạng LightGBM",
        "Thu hẹp không gian tìm kiếm từ 27,332 SP → ~107 ứng viên (Stage 1) → Top-10 tối ưu (Stage 2).",
    )
    # 4 pipeline boxes left-to-right
    boxes = [
        ("ĐẦU VÀO", "27,332 SP\n38.49M giao dịch\nHồ sơ 4.57M KH", WHITE, NAVY),
        ("STAGE 1 v2\n(4 Nguồn Ứng viên)", "• M²-gp²t (Top-80)\n• Implicit ALS (Top-30)\n• Item-CF 180d (Top-30)\n• Global & Local Pop 30d\n→ ~107 món/KH", PINK_LIGHT, ROSE),
        ("STAGE 2 v2\n(44 Đặc trưng + Ranker)", "• 12 tín hiệu 4 nguồn\n• Chu kỳ mua lặp lại\n• Brand/Category (món mới)\n• 5 cột nhân khẩu học\n→ LightGBM LambdaRank", BLUE_LIGHT, NAVY),
        ("ĐẦU RA\n(Top-10 / Serving)", "Top-10 cá nhân hóa\nLưu sẵn SQLite/Redis\nTra cứu < 10ms\n(0% tải AI client)", WHITE, TEAL),
    ]
    for i, (ht, bd, bgc, acc) in enumerate(boxes):
        left = Inches(0.55 + i * 3.12)
        add_rounded_box(s4, left, Inches(1.85), Inches(2.82), Inches(3.25), bgc, border_color=acc)
        hdr = add_rounded_box(s4, left + Inches(0.12), Inches(1.98), Inches(2.58), Inches(0.62), acc)
        add_text(s4, left + Inches(0.16), Inches(2.02), Inches(2.5), Inches(0.54), ht, size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s4, left + Inches(0.18), Inches(2.74), Inches(2.46), Inches(2.2), bd, size=11.5, color=NAVY)
        if i < 3:
            add_text(s4, left + Inches(2.82), Inches(3.15), Inches(0.32), Inches(0.5), "➜", size=20, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    # Bottom comparison strip: v1 -> v2
    add_rounded_box(s4, Inches(0.55), Inches(5.38), Inches(12.22), Inches(1.42), WHITE, border_color=PINK)
    add_text(s4, Inches(0.8), Inches(5.5), Inches(11.7), Inches(0.32), "Lộ trình nâng cấp có đối chứng (Giữ nguyên 100% Baseline v1 để so sánh):", size=12.5, bold=True, color=ROSE)
    add_text(
        s4, Inches(0.8), Inches(5.88), Inches(11.7), Inches(0.8),
        "• Baseline v1: Stage 1 (2 nguồn: M² Top-50 + Pop30d Top-50)  +  Stage 2 (19 đặc trưng + LightGBM Binary)\n"
        "• Phiên bản v2 (Đề xuất): Stage 1 (4 nguồn đa dạng + Local Pop)  +  Stage 2 (44 đặc trưng + LightGBM LambdaRank, Final Retrain)",
        size=12, color=NAVY,
    )
    set_notes(s4, """[2:00 – 3:00 | 60 giây]
Để vừa đảm bảo tốc độ trên 27,332 sản phẩm vừa đạt độ chính xác cao, em thiết kế kiến trúc Hai tầng tiêu chuẩn công nghiệp.
Tầng 1 đóng vai trò phễu lọc nhanh, kết hợp 4 nguồn bổ trợ nhau để rút từ 27,332 xuống còn khoảng 107 ứng viên tiềm năng nhất cho mỗi khách hàng.
Tầng 2 trích xuất 44 đặc trưng hành vi, chu kỳ và nhân khẩu học rồi dùng LightGBM LambdaRank chấm điểm và xếp hạng lại ra Top-10 cuối cùng.
Em xây dựng theo 2 phiên bản v1 và v2 tách biệt hoàn toàn để đối chứng hiệu quả từng cải tiến.""")

    # =========================================================================
    # SLIDE 5: STAGE 1 — M²-gp²t & 4 NGUỒN ỨNG VIÊN
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5, 5, TOTAL, "04 • STAGE 1 (CANDIDATES)",
        "Trụ cột M²-gp²t (Sparse GPU) & Mở rộng Phễu lọc 4 Nguồn",
        "Kết hợp sức mạnh dự đoán mua lặp lại của bài báo M² với 3 nguồn khám phá & địa phương.",
    )
    add_rounded_box(s5, Inches(0.65), Inches(1.75), Inches(6.05), Inches(4.95), WHITE, border_color=BORDER)
    add_text(s5, Inches(0.85), Inches(1.92), Inches(5.65), Inches(0.38), "Cơ chế bài báo M²-gp²t (Peng et al., IEEE TKDE)", size=14.5, bold=True, color=ROSE)
    add_bullets(
        s5, Inches(0.85), Inches(2.4), Inches(5.65), Inches(4.15),
        [
            ("Công thức lai cá nhân hóa:", "r̂ = α_u · P_UGP (thói quen mua lặp lại) + (1 - α_u) · S_TPI (chuyển đổi giỏ hàng theo thời gian)."),
            ("Tối ưu Sparse GPU (tăng tốc 7.5×):", "Thay .toarray() 388 GB/epoch bằng F.embedding_bag trên ma trận thưa CSR → giảm từ 163s xuống 21.6s/epoch trên GPU T4 (sai số < 10⁻⁸)."),
            ("ALS & Item-CF 180d:", "Bổ sung khả năng gợi ý món MỚI chưa từng mua (đóng góp >73,000 lượt trúng độc quyền trên VAL)."),
            ("Local Pop 30d (Cửa hàng/Tỉnh):", "Phá băng Cold-start cho 135k khách mới nhờ phản ánh gu mua sắm theo vùng miền."),
        ],
        size=12, space_after=9,
    )

    s5.shapes.add_picture(str(charts["stage1"]), Inches(6.9), Inches(1.85), width=Inches(5.8))
    add_rounded_box(s5, Inches(6.9), Inches(5.55), Inches(5.8), Inches(1.15), PINK_LIGHT, border_color=PINK)
    add_text(
        s5, Inches(7.1), Inches(5.68), Inches(5.4), Inches(0.9),
        "Kết quả Stage 1 v2 trên Tập Test:\n"
        "• PoolRecall tăng +5.97% (42.35% → 48.32%)\n"
        "• Warm: 57.67% (+6.53%)  |  Cold: 13.09% (+3.86%)",
        size=12, bold=True, color=NAVY,
    )
    set_notes(s5, """[3:00 – 4:00 | 60 giây]
Trụ cột của Tầng 1 là mô hình M²-gp²t từ bài báo IEEE TKDE, kết hợp sở thích cá nhân lặp lại và xu hướng chuyển đổi giỏ hàng bằng trọng số α_u học riêng cho từng khách.
Về kỹ thuật, bản cài đặt ban đầu tốn 163 giây mỗi epoch do chuyển ma trận dày lên GPU; em đã tối ưu bằng phép toán thưa F.embedding_bag trên CSR giúp tăng tốc 7.5 lần xuống còn 21.6 giây/epoch với độ chính xác tương đương tuyệt đối.
Kết hợp thêm ALS, Item-CF 180 ngày và Popularity địa phương giúp nâng trần PoolRecall trên tập Test thêm gần 6%, lên mức 48.32%.""")

    # =========================================================================
    # SLIDE 6: STAGE 2 — 44 ĐẶC TRƯNG, LAMBDARANK & TỐI ƯU RAM
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6, 6, TOTAL, "05 • STAGE 2 (RANKING)",
        "44 Đặc trưng Chuyên biệt Con Cưng, LambdaRank & Tối ưu Bộ nhớ",
        "Khai thác chu kỳ tiêu dùng Mẹ & Bé, xử lý 70 triệu dòng ứng viên chỉ tốn 9.2 GB RAM.",
    )
    # 5 feature groups on left
    add_rounded_box(s6, Inches(0.65), Inches(1.75), Inches(6.35), Inches(4.95), WHITE, border_color=BORDER)
    add_text(s6, Inches(0.85), Inches(1.92), Inches(5.95), Inches(0.38), "5 Nhóm Đặc trưng (44 cột — 100% tính ≤ cutoff_date)", size=14.5, bold=True, color=NAVY)
    add_bullets(
        s6, Inches(0.85), Inches(2.4), Inches(5.95), Inches(4.2),
        [
            ("1. Tín hiệu 4 nguồn Stage 1 (12):", "Điểm & hạng từ M², ALS, Item-CF, Pop toàn quốc/địa phương + độ đồng thuận num_sources."),
            ("2. Chu kỳ mua lại User×Item (5):", "Số lần mua, recency, chu kỳ TB ui_avg_interval & tỷ lệ trễ hạn ui_recency_over_interval (bắt nhịp tã/sữa)."),
            ("3. Sở thích Brand & Category (6):", "Số lần & recency theo hãng và nhóm hàng L2/L3 → giúp đoán trúng món MỚI chưa từng mua."),
            ("4. Hồ sơ & Nhân khẩu học (10):", "Mức chi tiêu TB + 5 cột 0% thiếu (tỉnh, vùng, giới tính, hạng, app) cứu Cold-start."),
            ("5. Sản phẩm & Xu hướng 7d/30d (11):", "Giá, danh mục, độ tuổi bé, sale_status, tốc độ tăng trưởng 7 ngày gần nhất."),
        ],
        size=11.8, space_after=8,
    )

    # Right top: LambdaRank vs Binary
    add_rounded_box(s6, Inches(7.2), Inches(1.75), Inches(5.48), Inches(2.35), BLUE_LIGHT, border_color=BLUE)
    add_text(s6, Inches(7.4), Inches(1.9), Inches(5.1), Inches(0.36), "Chọn LightGBM LambdaRank (675 cây)", size=14, bold=True, color=NAVY)
    add_bullets(
        s6, Inches(7.4), Inches(2.32), Inches(5.1), Inches(1.7),
        [
            ("Tối ưu trực tiếp NDCG@10:", "So sánh cặp món trong cùng giỏ từng khách hàng."),
            ("Nhanh gấp 3.4× Binary:", "15 phút vs 52 phút trên VAL, đạt Recall@10 & Cold-start cao nhất (0.3049 / 0.0534)."),
        ],
        size=11.8, space_after=6,
    )

    # Right bottom: Memory Engineering
    add_rounded_box(s6, Inches(7.2), Inches(4.3), Inches(5.48), Inches(2.4), PINK_LIGHT, border_color=PINK)
    add_text(s6, Inches(7.4), Inches(4.45), Inches(5.1), Inches(0.36), "Kỹ thuật Ép cân RAM (70M dòng → 9.2 GB)", size=14, bold=True, color=ROSE)
    add_bullets(
        s6, Inches(7.4), Inches(4.86), Inches(5.1), Inches(1.75),
        [
            ("Downcasting:", "float32 / int16 / int8 + khai báo 11 cột categorical native (không One-Hot)."),
            ("Không dùng pd.merge() 70M dòng:", "Thay bằng tra mảng trực tiếp & tìm kiếm nhị phân khóa int64 + Negative Downsampling 10:1 khi train."),
        ],
        size=11.8, space_after=6,
    )
    set_notes(s6, """[4:00 – 5:00 | 60 giây]
Ở Tầng 2, em mở rộng từ 19 lên 44 đặc trưng thuộc 5 nhóm. Nổi bật là nhóm chu kỳ mua lại giúp phát hiện khách sắp hết tã sữa, nhóm sở thích thương hiệu/danh mục để gợi ý món mới, và 5 cột nhân khẩu học sạch 100% cho khách Cold-start.
Về thuật toán, em so sánh Binary và LambdaRank trên tập Validation và chọn LambdaRank vì tối ưu trực tiếp NDCG@10, mạnh nhất ở Recall@10 và Cold-start, đồng thời train nhanh gấp 3.4 lần.
Nhờ ép kiểu dữ liệu, bỏ pd.merge bằng tra mảng/searchsorted và giảm mẫu âm 10:1, toàn bộ 70 triệu dòng × 44 đặc trưng chỉ tốn 9.2 GB RAM.""")

    # =========================================================================
    # SLIDE 7: KẾT QUẢ 9 PHƯƠNG PHÁP TRÊN 100% TẬP TEST
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(
        s7, 7, TOTAL, "06 • KẾT QUẢ THỰC NGHIỆM",
        "Đánh giá Toàn diện 9 Phương pháp trên 100% Tập Test (644,970 KH)",
        "Tập Ground Truth tháng 02/2025 hoàn toàn độc lập — Two-Stage v2 FULL dẫn đầu mọi chỉ số.",
    )
    s7.shapes.add_picture(str(charts["9methods"]), Inches(0.55), Inches(1.68), width=Inches(8.55))

    # Right KPI column
    add_kpi_card(s7, Inches(9.35), Inches(1.75), Inches(3.35), Inches(1.42), "29.63%", "ALL Recall@10 (R@12: 30.99%)", "NDCG@10: 28.10% | MAP@10: 21.45%", ROSE)
    add_kpi_card(s7, Inches(9.35), Inches(3.35), Inches(3.35), Inches(1.42), "36.17%", "WARM Recall@10 (Khách cũ)", "Trúng > 1/3 giỏ hàng (~1.2 món/Top-10)", NAVY)
    add_kpi_card(s7, Inches(9.35), Inches(4.95), Inches(3.35), Inches(1.42), "4.96%", "COLD Recall@10 (Khách mới)", "+54.2% vs Pop30d | +66.7% vs v1", TEAL)

    set_notes(s7, """[5:00 – 6:00 | 60 giây]
Đây là kết quả chấm điểm 1 lần duy nhất trên 100% tập Ground Truth T02/2025 gồm 644,970 khách hàng.
Hệ thống Two-Stage v2 FULL đứng đầu tuyệt đối trong cả 9 phương pháp: Recall@10 đạt 29.63%, NDCG@10 đạt 28.10%.
Riêng nhóm khách cũ (chiếm 79%), hệ thống đoán trúng 36.17% — tức hơn 1/3 giỏ hàng thực tế của khách, trung bình 1.2 món mua thật trong 10 món gợi ý giữa 27,332 sản phẩm.
Nhóm khách mới Cold-start đạt 4.96%, tăng vọt 66.7% so với bản v1 và cao hơn 54% so với gợi ý bán chạy toàn quốc.""")

    # =========================================================================
    # SLIDE 8: ABLATION STUDY & FEATURE IMPORTANCE
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(
        s8, 8, TOTAL, "07 • ABLATION STUDY",
        "Chứng minh Hiệu quả Cộng hưởng: M² + Hệ thống Hai tầng",
        "Kết hợp M² & LightGBM vượt trội hoàn toàn so với việc chỉ dùng từng thành phần riêng lẻ.",
    )
    s8.shapes.add_picture(str(charts["ablation"]), Inches(0.55), Inches(1.62), width=Inches(12.2))

    # Bottom left: Feature Importance chart
    s8.shapes.add_picture(str(charts["fi"]), Inches(0.55), Inches(4.82), height=Inches(2.18))
    # Wait — let's give FI and takeaway boxes crisp side-by-side layout!
    # Actually let's adjust vertical heights cleanly: ablation top (height 3.1), bottom row (FI + 3 insight cards)
    # Remove the picture we just placed to re-place with balanced dimensions
    s8.shapes._spTree.remove(s8.shapes[-1]._element)
    s8.shapes._spTree.remove(s8.shapes[-1]._element)

    s8.shapes.add_picture(str(charts["ablation"]), Inches(0.55), Inches(1.65), width=Inches(7.45))
    s8.shapes.add_picture(str(charts["fi"]), Inches(8.15), Inches(1.65), width=Inches(4.65))

    # 3 crisp ablation takeaway boxes at bottom
    takeaways = [
        ("vs Chỉ M² (Bài báo gốc)", "+11.56% R@10  |  +15.21% NDCG@10", "Stage 2 bổ sung chu kỳ, ngữ cảnh & địa phương giúp xếp hạng chuẩn hơn hẳn.", PINK_LIGHT, ROSE),
        ("vs Chỉ LightGBM (Không M²)", "+16.95% R@10  |  +15.66% NDCG@10", "Bỏ M² làm điểm rơi từ 29.63% → 25.33%; 5 cột M² đóng góp tới 59.36% Gain!", BLUE_LIGHT, NAVY),
        ("vs Baseline v1 Two-Stage", "+4.72% ALL  |  +66.7% Cold-start", "4 nguồn ứng viên + 44 đặc trưng + LambdaRank nâng cấp đồng đều cả 3 nhóm.", WHITE, TEAL),
    ]
    for i, (t1, t2, t3, tbg, tacc) in enumerate(takeaways):
        left = Inches(0.55 + i * 4.14)
        add_rounded_box(s8, left, Inches(5.05), Inches(3.96), Inches(1.8), tbg, border_color=tacc)
        add_text(s8, left + Inches(0.15), Inches(5.15), Inches(3.66), Inches(0.32), t1, size=11.5, bold=True, color=NAVY)
        add_text(s8, left + Inches(0.15), Inches(5.48), Inches(3.66), Inches(0.35), t2, size=12, bold=True, color=tacc)
        add_text(s8, left + Inches(0.15), Inches(5.86), Inches(3.66), Inches(0.88), t3, size=10.5, color=SLATE)

    set_notes(s8, """[6:00 – 7:10 | 70 giây]
Để trả lời câu hỏi quan trọng nhất: "Sự kết hợp giữa M² và LightGBM thực sự hiệu quả hơn như thế nào?", em thực hiện Ablation Study trên cùng 644,970 khách hàng.
Thứ nhất, so với chỉ dùng bài báo gốc M², hệ thống 2 tầng tăng 11.56% Recall@10 và 15.21% NDCG@10.
Thứ hai, nếu bỏ hoàn toàn M² đi và chỉ dùng LightGBM với ALS/Item-CF/Pop, Recall@10 tụt mạnh từ 29.63% xuống 25.33% — tức hệ thống đầy đủ vượt tới 16.95%.
Nhìn biểu đồ Feature Importance bên phải, 5 đặc trưng của M² (màu đỏ) đóng góp trực tiếp tới 59.36% tổng Gain — khẳng định M² là xương sống, còn LightGBM dùng các đặc trưng hành vi và nhân khẩu học để tối ưu thứ hạng.""")

    # =========================================================================
    # SLIDE 9: DEMO TRỰC TIẾP & KIẾN TRÚC BATCH SERVING
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(
        s9, 9, TOTAL, "08 • DEMO TRỰC TIẾP",
        "Ứng dụng Demo Tra cứu Siêu tốc (< 10ms) — Kiến trúc Batch Serving",
        "Tách biệt pha Offline Scoring (Colab/Server) và Online Lookup (SQLite 14.5 MB trên Laptop).",
    )
    add_rounded_box(s9, Inches(0.65), Inches(1.8), Inches(6.05), Inches(4.85), WHITE, border_color=BORDER)
    add_text(s9, Inches(0.85), Inches(1.98), Inches(5.65), Inches(0.4), "Cách triển khai thực tế trên máy cấu hình yếu", size=15, bold=True, color=ROSE)
    add_bullets(
        s9, Inches(0.85), Inches(2.48), Inches(5.65), Inches(3.95),
        [
            ("Offline Pre-computation:", "Chạy mô hình AI định kỳ hàng đêm/tuần, lưu sẵn Top-10 kèm nhãn giải thích vào SQLite (Demo) / Redis (Production)."),
            ("Online Search < 10ms:", "Giao diện Streamlit chỉ truy vấn chỉ mục (Index Lookup), 0% tải GPU/PyTorch/LightGBM trên máy trạm."),
            ("Gói Demo gọn 14.5 MB:", "Chứa 5,050 khách hàng thật (3,705 WARM + 1,345 COLD) với nút chọn ngẫu nhiên minh bạch."),
            ("Đối chiếu trực quan:", "2 bảng song song (Top-10 Gợi ý vs Ground Truth T02/2025) — tô XANH dòng khớp, ĐỎ dòng không khớp."),
        ],
        size=12.2, space_after=10,
    )

    add_rounded_box(s9, Inches(6.95), Inches(1.8), Inches(5.72), Inches(4.85), BLUE_LIGHT, border_color=BLUE)
    add_text(s9, Inches(7.15), Inches(1.98), Inches(5.32), Inches(0.4), "Kịch bản Demo trực tiếp (1.5 phút)", size=15, bold=True, color=NAVY)
    steps_demo = [
        ("1. Khách cũ (WARM)", "Chọn KH #4179342 (khớp 10/11 món) hoặc #368770 — cho thấy chu kỳ mua lặp lại & điểm đồng thuận đa nguồn."),
        ("2. Đoán trúng món MỚI", "Mở KH #847735 — trúng 4/10 món chưa từng mua trước đó (2 món bị bản không M² đẩy rớt khỏi Top-10)."),
        ("3. Khách mới (COLD)", "Lọc nhóm COLD — chứng minh Local Pop theo tỉnh + nhân khẩu học vẫn đoán trúng món mua thật."),
        ("4. Bấm '🎲 Ngẫu nhiên'", "Chứng minh hệ thống chạy mượt < 10ms trên dữ liệu thật bất kỳ, không dàn dựng."),
    ]
    for i, (st_t, st_b) in enumerate(steps_demo):
        y0 = Inches(2.55 + i * 0.98)
        add_rounded_box(s9, Inches(7.15), y0, Inches(5.32), Inches(0.86), WHITE, border_color=BORDER)
        add_text(s9, Inches(7.3), y0 + Inches(0.06), Inches(5.05), Inches(0.28), st_t, size=11.5, bold=True, color=ROSE)
        add_text(s9, Inches(7.3), y0 + Inches(0.34), Inches(5.05), Inches(0.46), st_b, size=10.5, color=NAVY)

    set_notes(s9, """[7:10 – 8:40 | 90 giây — CHUYỂN SANG MỞ STREAMLIT DEMO]
Để hệ thống sẵn sàng chạy mượt trên máy cấu hình thấp, em áp dụng kiến trúc Offline Batch Serving: mô hình AI chạy định kỳ rồi lưu sẵn Top-10 vào SQLite có đánh chỉ mục (chỉ 14.5 MB cho 5,050 khách), giúp giao diện tìm kiếm trong chưa tới 10 mili-giây.
(Bây giờ em xin phép mở trực tiếp giao diện Streamlit để demo nhanh 3 tình huống: 1 khách cũ, 1 khách đoán trúng món mới, 1 khách Cold-start và bấm chọn ngẫu nhiên.)""")

    # =========================================================================
    # SLIDE 10: ĐỊNH HƯỚNG MLOPS & VÒNG ĐỜI TỰ CẢI TIẾN
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(
        s10, 10, TOTAL, "09 • MLOPS & TƯƠNG LAI",
        "Định hướng MLOps: Vòng đời Tự Cải Tiến Khép Kín & Mở rộng",
        "Giúp hệ thống liên tục thích nghi với mùa vụ, sản phẩm mới và độ tuổi phát triển của bé.",
    )
    mlops_steps = [
        ("1. Thu thập dữ liệu", "Tự động nối hóa đơn mới & log click/mua thật vào kho Parquet sạch.", PINK_LIGHT, ROSE),
        ("2. Giám sát Drift", "Chạy 6 Sanity Checks; cảnh báo khi Cold-start tăng hoặc Recall tụt > 3%.", BLUE_LIGHT, NAVY),
        ("3. Auto Retrain", "Trượt cửa sổ hàng tháng (Airflow), train lại Stage 1 v2 + LambdaRank.", PINK_LIGHT, ROSE),
        ("4. Model Registry", "Lưu vết code, tham số, metrics & model (MLflow) theo phiên bản.", BLUE_LIGHT, NAVY),
        ("5. Champion/Challenger", "Chỉ tự động lên Production khi Challenger vượt Champion trên VAL.", PINK_LIGHT, ROSE),
        ("6. Batch + A/B Test", "Đẩy Top-20 lên Redis (<10ms), đo A/B thực tế rồi quay lại Bước 1.", BLUE_LIGHT, TEAL),
    ]
    for i, (mt, mb, mbg, macc) in enumerate(mlops_steps):
        row = i // 3
        col = i % 3
        left = Inches(0.65 + col * 4.1)
        top = Inches(1.8 + row * 1.95)
        add_rounded_box(s10, left, top, Inches(3.85), Inches(1.68), mbg, border_color=macc)
        add_text(s10, left + Inches(0.18), top + Inches(0.16), Inches(3.5), Inches(0.36), mt, size=13.5, bold=True, color=macc)
        add_text(s10, left + Inches(0.18), top + Inches(0.58), Inches(3.5), Inches(0.95), mb, size=11.5, color=NAVY)

    add_rounded_box(s10, Inches(0.65), Inches(5.78), Inches(12.05), Inches(1.05), WHITE, border_color=BORDER)
    add_text(
        s10, Inches(0.85), Inches(5.9), Inches(11.65), Inches(0.85),
        "Hướng phát triển tiếp theo:  (1) Học vòng đời chuyển đổi độ tuổi bé (sữa số 1 → số 2, tã S → M → L) bằng SASRec/Transformer;  "
        "(2) Dùng PhoBERT embedding tên sản phẩm giải quyết Item Cold-start;  (3) Ensemble kết hợp Binary + LambdaRank.",
        size=11.8, color=NAVY,
    )
    set_notes(s10, """[8:40 – 9:20 | 40 giây]
Để hệ thống vận hành bền vững ngoài thực tế, em đề xuất vòng đời MLOps tự cải tiến 6 bước khép kín: tự động nạp hóa đơn mới, giám sát Data Drift và tụt chất lượng, kích hoạt train lại theo cửa sổ trượt hàng tháng, quản lý phiên bản bằng MLflow, kiểm duyệt tự động qua cổng Champion-vs-Challenger trước khi đẩy kết quả lên Redis và chạy A/B Testing.
Trong tương lai, mô hình có thể mở rộng thêm SASRec để học chu kỳ lớn lên của bé và PhoBERT cho sản phẩm mới nhập kho.""")

    # =========================================================================
    # SLIDE 11: KẾT LUẬN & Q&A
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_oval(s11, Inches(-1.0), Inches(-1.0), Inches(3.5), Inches(3.2), BLUE)
    add_oval(s11, Inches(10.8), Inches(-0.8), Inches(3.4), Inches(3.0), PINK)
    add_oval(s11, Inches(-0.8), Inches(5.0), Inches(3.4), Inches(3.0), PINK)
    add_oval(s11, Inches(10.5), Inches(4.8), Inches(3.6), Inches(3.2), BLUE)

    add_text(s11, Inches(1.2), Inches(1.05), Inches(10.9), Inches(0.65), "KẾT LUẬN & ĐÓNG GÓP CHÍNH", size=27, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    concls = [
        ("1. Hệ thống 2 tầng hoàn chỉnh trên Big Data", "Xử lý sạch 38.49M giao dịch Con Cưng, tối ưu Sparse GPU (nhanh 7.5×) và RAM (70M dòng chỉ 9.2 GB)."),
        ("2. Kết quả vượt trội & Ablation Study chặt chẽ", "Đạt 29.63% R@10 (Warm 36.17%, Cold 4.96%) trên 644,970 KH Test — vượt Chỉ M² (+11.6%), Chỉ LightGBM (+17.0%) và Cold-start v1 (+66.7%)."),
        ("3. Sẵn sàng triển khai thực tế", "Đóng gói Demo Offline Batch Serving (< 10ms, 14.5 MB) cùng kiến trúc MLOps vòng đời tự cải tiến."),
    ]
    for i, (ct, cb) in enumerate(concls):
        y0 = Inches(1.95 + i * 1.15)
        add_rounded_box(s11, Inches(1.75), y0, Inches(9.83), Inches(0.96), WHITE, border_color=PINK if i % 2 == 0 else BLUE)
        add_text(s11, Inches(2.0), y0 + Inches(0.1), Inches(9.3), Inches(0.32), ct, size=13.5, bold=True, color=ROSE if i % 2 == 0 else NAVY)
        add_text(s11, Inches(2.0), y0 + Inches(0.45), Inches(9.3), Inches(0.45), cb, size=11.8, color=SLATE)

    add_text(s11, Inches(2.0), Inches(5.65), Inches(9.33), Inches(0.6), "Cảm ơn Quý Thầy Cô đã lắng nghe!", size=24, bold=True, color=ROSE, align=PP_ALIGN.CENTER)
    add_text(s11, Inches(2.0), Inches(6.25), Inches(9.33), Inches(0.4), "Kính mời Hội đồng đặt câu hỏi & góp ý (Q&A)", size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    set_notes(s11, """[9:20 – 10:00 | 40 giây]
Tóm lại, đồ án đã hoàn thiện 3 mục tiêu cốt lõi: xây dựng pipeline hai tầng tối ưu bộ nhớ và tốc độ trên 38.5 triệu giao dịch; chứng minh bằng Ablation Study rằng sự kết hợp M² + LightGBM vượt trội ở mọi phân khúc đặc biệt là Cold-start; và đóng gói giao diện Demo tra cứu dưới 10ms sẵn sàng vận hành.
Em xin chân thành cảm ơn quý thầy cô đã lắng nghe và rất mong nhận được câu hỏi góp ý từ hội đồng!""")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Successfully generated {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
