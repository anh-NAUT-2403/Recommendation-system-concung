"""Generate clean, minimalist 13-slide Thesis Defense PowerPoint (.pptx).

Style: Pink & Blue Playful Modern (Baby Products edition).
Every slide title is strictly kept single-line (< 48 chars, 21pt) with generous
spacing so zero text overlap can occur in PowerPoint, Google Slides, or Canva.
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
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Color Palette (Pink & Blue Playful Modern — Baby Products Edition)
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
OUT_PPTX = OUT_DIR / "Slide_Bao_Ve_DS300_San_Pham_Em_Be.pptx"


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

    fig, ax = plt.subplots(figsize=(8.6, 4.9), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    ax.barh(y - h / 2, r10, height=h, color=[BLUE_HEX] * 8 + [ROSE_HEX], label="Recall@10")
    ax.barh(y + h / 2, ndcg, height=h, color=["#CBD5E1"] * 8 + ["#F472B6"], label="NDCG@10")
    for i, (rv, nv) in enumerate(zip(r10, ndcg)):
        fw = "bold" if i == 8 else "normal"
        col = ROSE_HEX if i == 8 else NAVY_HEX
        ax.text(rv + 0.004, i - h / 2, f"{rv:.4f}", va="center", fontsize=8.6, fontweight=fw, color=col)
        ax.text(nv + 0.004, i + h / 2, f"{nv:.4f}", va="center", fontsize=8.0, color=SLATE_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9.3, color=NAVY_HEX)
    ax.get_yticklabels()[8].set_fontweight("bold")
    ax.get_yticklabels()[8].set_color(ROSE_HEX)
    ax.set_xlim(0, 0.348)
    ax.set_xlabel("Điểm số trên 100% tập Test (644,970 khách hàng — T02/2025)", fontsize=9.2, color=SLATE_HEX)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor=WHITE_HEX, fontsize=9)
    plt.tight_layout()
    p1 = CHART_DIR / "chart_9methods.png"
    fig.savefig(p1, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["9methods"] = p1

    # --- Chart 2: Ablation Study (ALL / WARM / COLD) — Wide & Crisp ---
    labels = ["Chỉ M²\n(Bài báo)", "Chỉ LGBM\n(Không M²)", "Two-Stage\nv1", "Two-Stage\nv2 FULL"]
    data_ab = {
        "Tất cả khách hàng (ALL)": ([0.2656, 0.2533, 0.2829, 0.2963], [0.2439, 0.2429, 0.2715, 0.2810]),
        "Khách cũ (WARM)": ([0.3275, 0.3075, 0.3501, 0.3617], [0.3007, 0.2968, 0.3363, 0.3450]),
        "Khách mới (COLD)": ([0.0322, 0.0490, 0.0298, 0.0496], [0.0299, 0.0398, 0.0275, 0.0398]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.3), facecolor=BG_HEX)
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
                ax.text(bar.get_x() + bar.get_width() / 2, hh + max(rv) * 0.022, f"{hh:.3f}", ha="center", va="bottom", fontsize=8.3, color=NAVY_HEX, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8, color=NAVY_HEX)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY_HEX, pad=10)
        ax.set_ylim(0, max(rv) * 1.24)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=8.5, loc="upper left", frameon=True, facecolor=WHITE_HEX)
    plt.tight_layout()
    p2 = CHART_DIR / "chart_ablation.png"
    fig.savefig(p2, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["ablation"] = p2

    # --- Chart 3: Top-10 Feature Importance Table/Bar Chart ---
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
    ][::-1]
    f_names = [f[0] for f in feats]
    f_vals = [f[1] for f in feats]
    f_cols = [ROSE_HEX if i >= 5 else BLUE_HEX for i in range(len(f_names))]

    fig, ax = plt.subplots(figsize=(6.2, 4.7), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    ax.barh(f_names, f_vals, color=f_cols, height=0.66)
    for i, v in enumerate(f_vals):
        fw = "bold" if i >= 5 else "normal"
        ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=9, fontweight=fw, color=NAVY_HEX)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Tỷ lệ đóng góp Gain (%)", fontsize=9.5, color=SLATE_HEX)
    ax.set_title("Top-10 Đặc trưng đóng góp cao nhất (Đỏ = Top-5 chính)", fontsize=10, fontweight="bold", color=NAVY_HEX, pad=10)
    ax.tick_params(axis="y", labelsize=9.2, colors=NAVY_HEX)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p3 = CHART_DIR / "chart_fi.png"
    fig.savefig(p3, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["fi"] = p3

    # --- Chart 4: Stage 1 Pool Recall (v1 vs v2) ---
    segs = ["Tất cả (ALL)", "Khách cũ (WARM)", "Khách mới (COLD)"]
    s1_v1 = [0.4235, 0.5114, 0.0923]
    s1_v2 = [0.4832, 0.5767, 0.1309]
    x = np.arange(len(segs))
    w = 0.34
    fig, ax = plt.subplots(figsize=(5.6, 3.8), facecolor=BG_HEX)
    ax.set_facecolor(BG_HEX)
    b1 = ax.bar(x - w / 2, s1_v1, width=w, color=BLUE_HEX, label="2 nguồn (M² + Pop)")
    b2 = ax.bar(x + w / 2, s1_v2, width=w, color=ROSE_HEX, label="4 nguồn (+ ALS, Item-CF, Local Pop)")
    for bars in (b1, b2):
        for bar in bars:
            hh = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hh + 0.014, f"{hh*100:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY_HEX)
    ax.set_xticks(x)
    ax.set_xticklabels(segs, fontsize=9, color=NAVY_HEX)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Pool Recall (Trần Stage 1)", fontsize=9, color=SLATE_HEX)
    ax.set_title("Hiệu quả mở rộng phễu lọc 4 nguồn (Tập Test)", fontsize=10, fontweight="bold", color=NAVY_HEX)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, frameon=True, facecolor=WHITE_HEX, loc="upper right")
    plt.tight_layout()
    p4 = CHART_DIR / "chart_stage1.png"
    fig.savefig(p4, dpi=250, facecolor=BG_HEX)
    plt.close(fig)
    paths["stage1"] = p4

    # --- Formula PNG: Crisp LaTeX-style M² equation (300 DPI, transparent) ---
    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig, ax = plt.subplots(figsize=(6.4, 0.72))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            r"$\hat{r}_{u,i} \;=\; \alpha_u \cdot P_{\mathrm{UGP}}(u, i) \;+\; (1 - \alpha_u) \cdot S_{\mathrm{TPI}}(u, i)$",
            ha="center",
            va="center",
            fontsize=17,
            color=NAVY_HEX,
        )
        plt.tight_layout(pad=0.05)
        p5 = CHART_DIR / "formula_m2.png"
        fig.savefig(p5, dpi=300, transparent=True)
        plt.close(fig)
    paths["formula_m2"] = p5

    # --- 3 Component Formula PNGs for M² Deep-Dive Slide ---
    comp_formulas = [
        ("formula_ugp", r"$P_{\mathrm{UGP}}(u, i) = \frac{\mathrm{count}(u, i)}{T_u - 1}$", (4.2, 0.72), 16.5),
        ("formula_tpi", r"$\mathbf{g}_u = \sum_{t=1}^{T_u-1} \gamma^{\,T_u-1-t}\,\mathbf{b}_{u,t} \;\rightarrow\; \mathbf{h}_u = \mathrm{ReLU}(\mathbf{W}_e \mathbf{g}_u)$", (6.2, 0.72), 13.5),
        ("formula_alpha", r"$\alpha_u = \sigma(\mathbf{w}_\alpha^\top \mathbf{f}_u + b_\alpha) \;\in\; (0, 1)$", (4.6, 0.65), 15.0),
    ]
    with plt.rc_context({"mathtext.fontset": "cm"}):
        for key, tex, fsize, pts in comp_formulas:
            fig, ax = plt.subplots(figsize=fsize)
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")
            ax.axis("off")
            ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=pts, color=NAVY_HEX)
            plt.tight_layout(pad=0.04)
            fp = CHART_DIR / f"{key}.png"
            fig.savefig(fp, dpi=300, transparent=True)
            plt.close(fig)
            paths[key] = fp

    return paths


# ---------------------------------------------------------------------------
# 2. Slide Drawing Helpers (Guaranteed Zero Overlap)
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
    slide, left, top, width, height, text: str,
    size: int = 14, bold: bool = False, color: RGBColor = NAVY, align: PP_ALIGN = PP_ALIGN.LEFT,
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


def add_math_text(
    slide, left, top, width, height, text: str,
    size: int = 14, bold: bool = False, color: RGBColor = NAVY, align: PP_ALIGN = PP_ALIGN.LEFT,
):
    """Render text with real PowerPoint subscripts for `_{...}` segments (zero underscores)."""
    import re
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)

    for p_idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
        p.alignment = align
        pos = 0
        for m in re.finditer(r"_\{([^}]+)\}", line):
            if m.start() > pos:
                r = p.add_run()
                r.text = line[pos:m.start()]
                r.font.name = FONT
                r.font.size = Pt(size)
                r.font.bold = bold
                r.font.color.rgb = color
            r_sub = p.add_run()
            r_sub.text = m.group(1)
            r_sub.font.name = FONT
            r_sub.font.size = Pt(max(size - 2, 8))
            r_sub.font.bold = bold
            r_sub.font.color.rgb = color
            r_sub._r.get_or_add_rPr().set("baseline", "-25000")
            pos = m.end()
        if pos < len(line) or not line:
            r = p.add_run()
            r.text = line[pos:]
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
    return tb


def add_bullets(
    slide, left, top, width, height, items: list[tuple[str, str]],
    size: int = 13, space_after: int = 8,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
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
    """Single-line crisp title + generous vertical clearance so text NEVER overlaps."""
    set_slide_bg(slide)
    add_oval(slide, Inches(12.05), Inches(-0.8), Inches(2.1), Inches(2.1), PINK)
    add_oval(slide, Inches(-0.9), Inches(6.3), Inches(2.0), Inches(2.0), BLUE)
    add_oval(slide, Inches(12.3), Inches(6.65), Inches(1.4), Inches(1.4), PINK_LIGHT)

    pill = add_rounded_box(slide, Inches(0.65), Inches(0.28), Inches(2.65), Inches(0.34), PINK_LIGHT)
    pill.adjustments[0] = 0.5
    add_text(slide, Inches(0.72), Inches(0.31), Inches(2.5), Inches(0.28), badge, size=10.5, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    # Strictly single-line title (21pt, width 11.4")
    add_text(slide, Inches(0.65), Inches(0.70), Inches(11.4), Inches(0.48), title, size=21, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, Inches(0.65), Inches(1.24), Inches(11.6), Inches(0.36), subtitle, size=12, color=SLATE)

    add_text(
        slide, Inches(0.65), Inches(7.08), Inches(9.2), Inches(0.28),
        "DS300: Hệ thống Gợi ý Giỏ hàng Tiếp theo cho Sản phẩm Em bé (M² + LightGBM)",
        size=9.5, color=SLATE,
    )
    add_text(
        slide, Inches(11.6), Inches(7.08), Inches(1.1), Inches(0.28),
        f"{slide_num} / {total}", size=10, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def add_kpi_card(slide, left, top, width, height, value: str, label: str, sub: str, accent: RGBColor = ROSE, bg: RGBColor = WHITE):
    add_rounded_box(slide, left, top, width, height, bg, border_color=BORDER)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left + Inches(0.16), top + Inches(0.12), width - Inches(0.32), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    add_text(slide, left + Inches(0.12), top + Inches(0.26), width - Inches(0.24), Inches(0.48), value, size=24, bold=True, color=accent, align=PP_ALIGN.CENTER)
    add_text(slide, left + Inches(0.12), top + Inches(0.78), width - Inches(0.24), Inches(0.32), label, size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    if sub:
        add_text(slide, left + Inches(0.12), top + Inches(1.10), width - Inches(0.24), Inches(0.30), sub, size=9.8, color=SLATE, align=PP_ALIGN.CENTER)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# ---------------------------------------------------------------------------
# 3. Build 13 Clean, Airy Slides (10-Minute Defense Pacing)
# ---------------------------------------------------------------------------
def build_deck() -> Path:
    charts = generate_charts()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 16

    # =========================================================================
    # SLIDE 1: TRANG BÌA (Gọn gàng, tên GVHD ở trên & to hơn tên SV)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    add_oval(s1, Inches(-1.1), Inches(-1.1), Inches(4.0), Inches(3.6), PINK)
    add_oval(s1, Inches(10.6), Inches(-0.9), Inches(3.6), Inches(3.2), BLUE)
    add_oval(s1, Inches(-0.9), Inches(4.8), Inches(3.8), Inches(3.5), BLUE)
    add_oval(s1, Inches(10.2), Inches(4.7), Inches(4.0), Inches(3.6), PINK)

    add_text(
        s1, Inches(1.2), Inches(1.75), Inches(10.93), Inches(1.45),
        "HỆ THỐNG GỢI Ý GIỎ HÀNG TIẾP THEO\nCHO SẢN PHẨM EM BÉ",
        size=32, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )
    add_text(
        s1, Inches(2.0), Inches(3.32), Inches(9.33), Inches(0.55),
        "Kết hợp M²-gp²t & LightGBM theo Kiến trúc Hai tầng",
        size=17, bold=True, color=ROSE, align=PP_ALIGN.CENTER,
    )

    add_rounded_box(s1, Inches(2.65), Inches(4.35), Inches(8.03), Inches(1.48), PINK_LIGHT, border_color=PINK)
    add_text(
        s1, Inches(2.85), Inches(4.54), Inches(7.63), Inches(0.52),
        "Giảng viên hướng dẫn: Huỳnh Văn Tín",
        size=16.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )
    add_text(
        s1, Inches(2.85), Inches(5.16), Inches(7.63), Inches(0.45),
        "Sinh viên thực hiện: Phan Vũ Anh Tuấn (MSSV: 23521727)",
        size=13.5, bold=False, color=SLATE, align=PP_ALIGN.CENTER,
    )
    set_notes(s1, """[0:00 – 0:20 | 20 giây]
Kính chào quý thầy cô trong hội đồng. Em là Phan Vũ Anh Tuấn.
Hôm nay em xin trình bày đề tài xây dựng Hệ thống Gợi ý Giỏ hàng Tiếp theo cho bán lẻ sản phẩm cho em bé, kết hợp mô hình M² và LightGBM theo kiến trúc hai tầng.""")

    # =========================================================================
    # SLIDE 2: GIỚI THIỆU BÀI TOÁN GỢI Ý TÃ, SỮA TẠI CON CƯNG (MỚI)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(
        s2, 2, TOTAL, "01 • GIỚI THIỆU BÀI TOÁN",
        "Bài toán Gợi ý Sản phẩm Mẹ & Bé (Tã, Sữa)",
        "Làm sao dự đoán chính xác Top-10 sản phẩm khách hàng sẽ mua trong tháng tiếp theo?",
    )
    cards_s2 = [
        ("Đặc thù mua sắm cho sản phẩm em bé", "Khách hàng chủ yếu là ba mẹ mua tã, sữa bột, khăn ướt, đồ ăn dặm.\n\nNhu cầu diễn ra định kỳ mỗi tháng nhưng thay đổi liên tục khi bé lớn lên.", PINK_LIGHT, ROSE),
        ("Hai hành vi diễn ra song song", "• Mua lặp lại (Repeat): Hết bịch tã, hết hộp sữa quen lại mua tiếp.\n\n• Khám phá món mới (Explore): Bé lớn lên đổi tã size S → M → L, đổi sữa số 1 → số 2.", BLUE_LIGHT, NAVY),
        ("Mục tiêu của hệ thống", "Từ lịch sử giỏ hàng quá khứ, dự đoán Top-10 sản phẩm khách sẽ mua ở tháng kế tiếp.\n\nGiúp khách tìm nhanh đúng món cần, tăng trải nghiệm & doanh thu.", WHITE, TEAL),
    ]
    for i, (t, b, bgc, acc) in enumerate(cards_s2):
        left = Inches(0.65 + i * 4.1)
        add_rounded_box(s2, left, Inches(1.95), Inches(3.88), Inches(4.55), bgc, border_color=acc)
        add_text(s2, left + Inches(0.22), Inches(2.2), Inches(3.44), Inches(0.6), t, size=15.5, bold=True, color=acc)
        add_text(s2, left + Inches(0.22), Inches(2.95), Inches(3.44), Inches(3.3), b, size=13.2, color=NAVY)

    set_notes(s2, """[0:20 – 1:05 | 45 giây]
Trước hết, em xin giới thiệu ngắn gọn về bài toán tại bán lẻ sản phẩm cho em bé.
Khách hàng sản phẩm cho em bé chủ yếu là các bậc phụ huynh mua tã, sữa, đồ ăn dặm. Hành vi mua sắm có 2 đặc thù song song: vừa mua lặp lại theo chu kỳ khi hết tã/sữa, vừa thay đổi sản phẩm mới khi em bé lớn dần như lên size tã hoặc đổi số sữa.
Vì vậy mục tiêu đề tài là xây dựng hệ thống dự đoán Top-10 sản phẩm phù hợp nhất cho từng khách hàng trong tháng tiếp theo.""")

    # =========================================================================
    # SLIDE 3: GIỚI THIỆU BỘ DỮ LIỆU NGẮN GỌN & 3 THÁCH THỨC (ĐÃ SỬA ĐÈ CHỮ)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3, 3, TOTAL, "02 • BỘ DỮ LIỆU",
        "Tổng quan Bộ dữ liệu & Thách thức",
        "Dữ liệu giao dịch thực tế trong 13 tháng (01/2024 – 01/2025) và tập đánh giá T02/2025.",
    )
    add_kpi_card(s3, Inches(0.65), Inches(1.82), Inches(2.85), Inches(1.50), "38.49M", "Giao dịch sạch", "Từ 01/2024 đến 01/2025", ROSE)
    add_kpi_card(s3, Inches(3.72), Inches(1.82), Inches(2.85), Inches(1.50), "2.57M", "Khách hàng", "Trong 4.57M hồ sơ KH", NAVY)
    add_kpi_card(s3, Inches(6.79), Inches(1.82), Inches(2.85), Inches(1.50), "27,332", "Sản phẩm", "Đa dạng tã, sữa, đồ bé", BLUE)
    add_kpi_card(s3, Inches(9.86), Inches(1.82), Inches(2.82), Inches(1.50), "~4.1 món", "TB giỏ hàng / tháng", "Tỷ lệ mua lại ~27.5%", TEAL)

    challenges = [
        ("1. Số lượng sản phẩm lớn", "Cần chọn đúng 10 món phù hợp nhất trong 27,332 sản phẩm cho hơn 644,000 khách hàng.", PINK_LIGHT, ROSE),
        ("2. Mất cân bằng dữ liệu", "Mỗi khách chỉ mua ~4 món/tháng → hơn 98% cặp (khách, sản phẩm) là không mua.", BLUE_LIGHT, NAVY),
        ("3. Khách hàng mới (Cold-start)", "Khoảng 21% khách ở tập Test (135,235 người) chưa từng có lịch sử mua trước đó.", PINK_LIGHT, ROSE),
    ]
    for i, (ct, cb, cbg, cacc) in enumerate(challenges):
        left = Inches(0.65 + i * 4.1)
        add_rounded_box(s3, left, Inches(3.72), Inches(3.88), Inches(2.75), cbg, border_color=BORDER)
        add_text(s3, left + Inches(0.22), Inches(3.98), Inches(3.44), Inches(0.55), ct, size=14.5, bold=True, color=cacc)
        add_text(s3, left + Inches(0.22), Inches(4.65), Inches(3.44), Inches(1.6), cb, size=13, color=NAVY)

    set_notes(s3, """[1:05 – 1:45 | 40 giây]
Về bộ dữ liệu, em làm việc trên 38.49 triệu giao dịch thực tế trong 13 tháng của 2.57 triệu khách hàng trên 27,332 sản phẩm, trung bình mỗi khách mua khoảng 4.1 món một tháng.
Bài toán gặp 3 thách thức chính: không gian 27,332 sản phẩm rất lớn, dữ liệu mất cân bằng trên 98% nhãn không mua, và khoảng 21% khách tập đánh giá là khách mới tinh chưa có lịch sử giao dịch.""")

    # =========================================================================
    # SLIDE 4: TỔNG QUAN QUY TRÌNH THỰC HIỆN (MỚI — OVERVIEW)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4, 4, TOTAL, "03 • TỔNG QUAN",
        "Tổng quan Quy trình Thực hiện Đồ án",
        "Bức tranh toàn cục gồm 4 giai đoạn trước khi đi vào chi tiết từng thành phần.",
    )
    overview_steps = [
        ("BƯỚC 1", "Làm sạch &\nChia tập dữ liệu", "Gom giỏ theo ngày,\nchuẩn hóa thông tin,\nchia 3 tập Train / Val / Test\ntheo đúng mốc thời gian.", PINK_LIGHT, ROSE),
        ("BƯỚC 2", "Tầng 1 (Stage 1)\nLọc ứng viên", "Kết hợp M²-gp²t cùng\nALS, Item-CF & Pop\nđể rút gọn 27,332 SP\nxuống ~107 ứng viên.", BLUE_LIGHT, NAVY),
        ("BƯỚC 3", "Tầng 2 (Stage 2)\nXếp hạng LightGBM", "Trích xuất 44 đặc trưng\n(điểm M², chu kỳ, hãng,\nnhân khẩu học) để xếp\nhạng ra Top-10.", PINK_LIGHT, ROSE),
        ("BƯỚC 4", "Đánh giá &\nTự cải tiến MLOps", "Đo trên 644,970 KH\nTest, so sánh 9 mô hình\nvà xây dựng vòng đời\ntự động cập nhật.", BLUE_LIGHT, TEAL),
    ]
    for i, (num, st_title, st_desc, bgc, acc) in enumerate(overview_steps):
        left = Inches(0.55 + i * 3.12)
        add_rounded_box(s4, left, Inches(1.95), Inches(2.82), Inches(4.55), bgc, border_color=acc)
        badge = add_rounded_box(s4, left + Inches(0.65), Inches(2.18), Inches(1.52), Inches(0.42), acc)
        badge.adjustments[0] = 0.5
        add_text(s4, left + Inches(0.65), Inches(2.22), Inches(1.52), Inches(0.34), num, size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s4, left + Inches(0.18), Inches(2.82), Inches(2.46), Inches(0.95), st_title, size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_text(s4, left + Inches(0.20), Inches(3.85), Inches(2.42), Inches(2.35), st_desc, size=12.5, color=SLATE, align=PP_ALIGN.CENTER)
        if i < 3:
            add_text(s4, left + Inches(2.82), Inches(3.95), Inches(0.32), Inches(0.5), "➜", size=20, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    set_notes(s4, """[1:45 – 2:25 | 40 giây]
Để quý thầy cô dễ theo dõi, đây là tổng quan 4 bước chính của toàn bộ đề tài:
Bước 1 là làm sạch dữ liệu và chia tập theo thời gian.
Bước 2 là Tầng 1 lọc ứng viên kết hợp bài báo M² cùng 3 nguồn bổ trợ.
Bước 3 là Tầng 2 dùng LightGBM với 44 đặc trưng để chấm điểm và xếp hạng ra Top-10.
Và Bước 4 là đánh giá toàn diện trên tập Test T02/2025 kèm vòng đời tự cải tiến MLOps.""")

    # =========================================================================
    # SLIDE 5: LÀM SẠCH & CHIA TẬP THEO THỜI GIAN (ĐÃ BỎ TỪ KHÓ HIỂU)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5, 5, TOTAL, "04 • TIỀN XỬ LÝ",
        "Làm sạch Dữ liệu & Chia tập theo Thời gian",
        "Đảm bảo dữ liệu sạch, nhất quán và tách biệt hoàn toàn quá khứ với tương lai.",
    )
    add_rounded_box(s5, Inches(0.65), Inches(1.85), Inches(5.45), Inches(4.75), WHITE, border_color=BORDER)
    add_text(s5, Inches(0.88), Inches(2.05), Inches(5.0), Inches(0.4), "Các bước làm sạch chính", size=15.5, bold=True, color=ROSE)
    add_bullets(
        s5, Inches(0.88), Inches(2.60), Inches(5.0), Inches(3.8),
        [
            ("Giữ đúng mã sản phẩm:", "Bảo toàn số '0' ở đầu của 9,846 mã sản phẩm."),
            ("Gom giỏ hàng theo ngày:", "Mỗi cặp (khách hàng, ngày) tạo thành 1 giỏ hàng duy nhất (14.99M giỏ)."),
            ("Giữ lại sản phẩm sale_status = 0:", "Tránh mất ~16.5% giao dịch thật xuất hiện trong tập đánh giá."),
            ("Chuẩn hóa thông tin khách hàng:", "6 trường nhân khẩu học (tỉnh, vùng, giới tính, hạng...) đầy đủ 100%."),
        ],
        size=12.8, space_after=12,
    )

    add_rounded_box(s5, Inches(6.35), Inches(1.85), Inches(6.32), Inches(4.75), BLUE_LIGHT, border_color=BLUE)
    add_text(s5, Inches(6.58), Inches(2.05), Inches(5.85), Inches(0.4), "Phân chia 3 tập Train / Validation / Test", size=15.5, bold=True, color=NAVY)

    windows = [
        ("Tập TRAIN (Huấn luyện)", "Lịch sử: 01/2024 → 11/2024", "Dự đoán T12/2024\n628,069 KH", WHITE, BLUE),
        ("Tập VAL (Tinh chỉnh)", "Lịch sử: 01/2024 → 12/2024", "Dự đoán T01/2025\n650,348 KH", WHITE, BLUE),
        ("Tập TEST (Đánh giá cuối)", "Lịch sử: 01/2024 → 01/2025", "Đáp án T02/2025\n644,970 KH", PINK_LIGHT, ROSE),
    ]
    for i, (wname, whist, wlbl, wbg, wacc) in enumerate(windows):
        y0 = Inches(2.72 + i * 1.25)
        add_text(s5, Inches(6.58), y0, Inches(5.8), Inches(0.28), wname, size=12.5, bold=True, color=NAVY)
        add_rounded_box(s5, Inches(6.58), y0 + Inches(0.32), Inches(3.55), Inches(0.68), wbg, border_color=wacc)
        add_text(s5, Inches(6.64), y0 + Inches(0.47), Inches(3.43), Inches(0.38), whist, size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_rounded_box(s5, Inches(10.25), y0 + Inches(0.32), Inches(2.18), Inches(0.68), wacc)
        add_text(s5, Inches(10.28), y0 + Inches(0.37), Inches(2.12), Inches(0.58), wlbl, size=10.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    set_notes(s5, """[2:25 – 3:10 | 45 giây]
Ở bước tiền xử lý, em chuẩn hóa mã sản phẩm tránh mất số 0 đầu, gom giỏ hàng theo từng ngày để phản ánh đúng mỗi lần đi mua sắm, và giữ lại các sản phẩm có sale_status=0 vì thực tế chúng vẫn xuất hiện nhiều trong tập Ground Truth.
Dữ liệu được chia hoàn toàn theo mốc thời gian: tập Train học từ tháng 1 đến 11/2024 để đoán tháng 12; tập Val học đến hết tháng 12 để đoán tháng 1/2025; và tập Test dùng đủ 13 tháng để đánh giá trên đáp án thật tháng 2/2025.""")

    # =========================================================================
    # SLIDE 6: KIẾN TRÚC HỆ THỐNG HAI TẦNG (ĐÃ BỎ Ô LỘ TRÌNH V1->V2)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6, 6, TOTAL, "05 • KIẾN TRÚC HỆ THỐNG",
        "Kiến trúc Hai tầng (Two-Stage Recommendation)",
        "Tách bài toán thành 2 bước rõ ràng: Lọc nhanh ứng viên (Stage 1) → Xếp hạng tinh (Stage 2).",
    )
    boxes = [
        ("ĐẦU VÀO", "27,332 sản phẩm\n\nLịch sử 13 tháng\n\nThông tin hồ sơ\nkhách hàng", WHITE, NAVY),
        ("TẦNG 1 (STAGE 1)\nLọc 4 Nguồn Ứng viên", "• M²-gp²t (Top-80)\n• ALS (Top-30)\n• Item-CF (Top-30)\n• Pop Toàn quốc &\n  Pop Địa phương\n\n→ Rút còn ~107 món", PINK_LIGHT, ROSE),
        ("TẦNG 2 (STAGE 2)\nXếp hạng LightGBM", "• 44 đặc trưng hành vi,\n  chu kỳ & nhân khẩu\n• Thuật toán\n  LightGBM LambdaRank\n\n→ Chấm điểm & sắp xếp", BLUE_LIGHT, NAVY),
        ("ĐẦU RA", "Top-10 sản phẩm\ncá nhân hóa\ncho từng khách hàng\n\n(Cả khách cũ lẫn\nkhách mới)", WHITE, TEAL),
    ]
    for i, (ht, bd, bgc, acc) in enumerate(boxes):
        left = Inches(0.55 + i * 3.12)
        add_rounded_box(s6, left, Inches(2.05), Inches(2.82), Inches(4.45), bgc, border_color=acc)
        add_rounded_box(s6, left + Inches(0.14), Inches(2.22), Inches(2.54), Inches(0.75), acc)
        add_text(s6, left + Inches(0.18), Inches(2.28), Inches(2.46), Inches(0.65), ht, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s6, left + Inches(0.20), Inches(3.18), Inches(2.42), Inches(3.1), bd, size=12.2, color=NAVY)
        if i < 3:
            add_text(s6, left + Inches(2.82), Inches(4.00), Inches(0.32), Inches(0.5), "➜", size=22, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    set_notes(s6, """[3:10 – 3:55 | 45 giây]
Hệ thống được thiết kế theo kiến trúc hai tầng phổ biến trong các hệ gợi ý lớn:
Tầng 1 đóng vai trò phễu lọc, kết hợp 4 nguồn ứng viên gồm M², ALS, Item-CF và Popularity toàn quốc lẫn địa phương để thu hẹp từ 27,332 sản phẩm xuống còn khoảng 107 ứng viên tiềm năng cho mỗi khách hàng.
Tầng 2 sử dụng LightGBM LambdaRank với 44 đặc trưng để chấm điểm lại toàn bộ ứng viên và chọn ra Top-10 sản phẩm tốt nhất.""")

    # =========================================================================
    # SLIDE 7: CƠ CHẾ TRỌNG TÂM CỦA BÀI BÁO M²-gp²t (GỌN, KHÔNG NÊU TỐI ƯU GPU)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(
        s7, 7, TOTAL, "06 • TẦNG 1 — MÔ HÌNH M²",
        "Cơ chế Trọng tâm của M²-gp²t & Đa nguồn",
        "Kết hợp sức mạnh học giỏ hàng của bài báo M² (IEEE TKDE) với 3 nguồn bổ trợ.",
    )
    add_rounded_box(s7, Inches(0.65), Inches(1.85), Inches(6.05), Inches(4.75), WHITE, border_color=BORDER)
    add_text(s7, Inches(0.88), Inches(2.05), Inches(5.6), Inches(0.4), "Ý tưởng cốt lõi của bài báo M²-gp²t", size=15, bold=True, color=ROSE)

    # Crisp 300-DPI LaTeX math formula inside pink pill
    add_rounded_box(s7, Inches(0.88), Inches(2.55), Inches(5.55), Inches(0.76), PINK_LIGHT, border_color=PINK)
    s7.shapes.add_picture(str(charts["formula_m2"]), Inches(0.98), Inches(2.61), width=Inches(5.35))

    add_bullets(
        s7, Inches(0.88), Inches(3.48), Inches(5.55), Inches(2.95),
        [
            ("Trụ cột chính (M² Top-80):", "Cân bằng giữa thói quen mua lặp lại và xu hướng chuyển đổi giỏ hàng theo thời gian."),
            ("ALS & Item-CF (Top-30 mỗi nguồn):", "Tìm thêm các sản phẩm MỚI khách chưa từng mua dựa trên hành vi cộng đồng."),
            ("Local Pop 30d (Cửa hàng/Tỉnh):", "Gợi ý các sản phẩm bán chạy tại đúng khu vực cho khách mới Cold-start."),
        ],
        size=12.5, space_after=11,
    )

    s7.shapes.add_picture(str(charts["stage1"]), Inches(6.92), Inches(1.90), width=Inches(5.78))
    add_rounded_box(s7, Inches(6.92), Inches(5.82), Inches(5.78), Inches(0.78), BLUE_LIGHT, border_color=BLUE)
    add_text(
        s7, Inches(7.10), Inches(5.96), Inches(5.42), Inches(0.52),
        "Phễu lọc 4 nguồn phủ được 48.3% giỏ hàng thật trên tập Test (Warm 57.7%, Cold 13.1%).",
        size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )
    set_notes(s7, """[3:55 – 4:40 | 45 giây]
Trọng tâm của Tầng 1 là mô hình M²-gp²t từ bài báo của tác giả Peng và cộng sự. Điểm mạnh của M² là kết hợp hai thành phần bằng trọng số cá nhân α_u cho từng khách hàng.
Bên cạnh M², em bổ sung thêm ALS và Item-CF để mở rộng khả năng gợi ý món mới, cùng Popularity theo cửa hàng/tỉnh để giải quyết nhóm khách mới Cold-start.
Nhờ kết hợp 4 nguồn, phễu lọc Tầng 1 đã bao phủ được gần một nửa (48.3%) tổng số món khách thực sự mua ở tháng 2/2025.""")

    # =========================================================================
    # SLIDE 8 (MỚI): CHI TIẾT 3 THÀNH PHẦN CÔNG THỨC TRONG M²-gp²t
    # =========================================================================
    s8_math = prs.slides.add_slide(blank)
    add_chrome(
        s8_math, 8, TOTAL, "06 • CHI TIẾT M²-gp²t",
        "Chi tiết 3 Thành phần Toán học của M²-gp²t",
        "Cách bài báo M² tính toán Sở thích lặp lại, Chuyển đổi giỏ hàng và Trọng số cá nhân.",
    )
    rows_m2 = [
        (
            "1. Sở thích lặp lại (P_{UGP})",
            "formula_ugp",
            Inches(3.25),
            "Tần suất món i xuất hiện trong các giỏ hàng quá khứ của khách u.\nKhông cần tham số học — đo trực tiếp độ trung thành với tã, sữa quen thuộc.",
            PINK_LIGHT, ROSE,
        ),
        (
            "2. Chuyển đổi giỏ hàng (S_{TPI} — ed-Trans)",
            "formula_tpi",
            Inches(4.75),
            "Gom lịch sử giỏ hàng với hệ số suy giảm thời gian γ = 0.7 (giỏ gần nhất nặng hơn),\nsau đó đi qua mạng mã hóa – giải mã (d = 64) để suy ra món tiếp theo phù hợp.",
            BLUE_LIGHT, NAVY,
        ),
        (
            "3. Trọng số pha trộn cá nhân (α_{u})",
            "formula_alpha",
            Inches(3.55),
            "Học riêng cho từng khách từ số lượng giỏ & độ đa dạng sản phẩm đã mua.\nTự động cân bằng giữa mua lại đồ cũ (α lớn) và khám phá đồ mới (α nhỏ).",
            WHITE, TEAL,
        ),
    ]
    for i, (rtitle, fkey, fw, rdesc, bgc, acc) in enumerate(rows_m2):
        y0 = Inches(1.80 + i * 1.66)
        add_rounded_box(s8_math, Inches(0.65), y0, Inches(12.03), Inches(1.48), bgc, border_color=acc)
        # Left title & description
        add_math_text(s8_math, Inches(0.88), y0 + Inches(0.14), Inches(6.55), Inches(0.36), rtitle, size=13.5, bold=True, color=acc)
        add_text(s8_math, Inches(0.88), y0 + Inches(0.54), Inches(6.55), Inches(0.85), rdesc, size=11.4, color=NAVY)
        # Right formula box
        add_rounded_box(s8_math, Inches(7.55), y0 + Inches(0.22), Inches(4.92), Inches(1.04), WHITE, border_color=BORDER)
        f_left = Inches(7.55) + (Inches(4.92) - fw) / 2
        s8_math.shapes.add_picture(str(charts[fkey]), f_left, y0 + Inches(0.38), width=fw)

    set_notes(s8_math, """[4:40 – 5:25 | 45 giây]
Đi sâu hơn vào cơ chế bài báo M²-gp²t, công thức tổng hợp gồm 3 thành phần rõ ràng:
Thành phần 1 là P_UGP: tính trực tiếp tỷ lệ số giỏ hàng có chứa sản phẩm i trên tổng số giỏ của khách — nắm bắt hành vi mua lặp lại.
Thành phần 2 là S_TPI (mạng ed-Trans): tổng hợp các giỏ hàng quá khứ theo hệ số suy giảm thời gian γ = 0.7 để ưu tiên giỏ hàng gần nhất, rồi chiếu qua tầng ẩn 64 chiều để học quy luật chuyển đổi sản phẩm.
Thành phần 3 là trọng số cá nhân α_u đi qua hàm sigmoid: tự động học riêng cho từng người dựa trên độ dài lịch sử và mức độ đa dạng giỏ hàng.""")

    # =========================================================================
    # SLIDE 9 (MỚI): SƠ ĐỒ KIẾN TRÚC GỐC TỪ BÀI BÁO M² (PENG ET AL.)
    # =========================================================================
    s9_arch = prs.slides.add_slide(blank)
    add_chrome(
        s9_arch, 9, TOTAL, "05 • KIẾN TRÚC M² (PAPER)",
        "Sơ đồ Kiến trúc Gốc của Mô hình M²-gp²t",
        "Minh họa luồng xử lý từ chuỗi giỏ hàng lịch sử đến điểm dự đoán (Peng et al., IEEE TKDE).",
    )
    # Left: original paper architecture figure (601x540)
    add_rounded_box(s9_arch, Inches(0.65), Inches(1.80), Inches(5.90), Inches(5.05), WHITE, border_color=BORDER)
    paper_img = OUT_DIR / "assets" / "m2_paper_architecture.png"
    img_h = Inches(4.75)
    img_w = Inches(4.75 * 601 / 540)  # ~5.29 in
    img_left = Inches(0.65) + (Inches(5.90) - img_w) / 2
    s9_arch.shapes.add_picture(str(paper_img), img_left, Inches(1.95), width=img_w, height=img_h)

    # Right: concise 4-step reading guide for Fig. 2 (M²-gp²t)
    add_rounded_box(s9_arch, Inches(6.80), Inches(1.80), Inches(5.88), Inches(5.05), WHITE, border_color=BORDER)
    add_text(s9_arch, Inches(7.05), Inches(2.00), Inches(5.40), Inches(0.38),
             "Cách đọc nhanh Fig. 2 (M²-gp²t)", size=15, bold=True, color=ROSE)
    add_bullets(
        s9_arch, Inches(7.05), Inches(2.50), Inches(5.40), Inches(4.15),
        [
            ("1. Input Baskets:", "Chuỗi giỏ hàng lịch sử b(1)...b(T−1) của từng khách hàng."),
            ("2. Nhánh UGP (xanh dương):", "Tính sở thích mua lặp lại (p) cho các sản phẩm cũ quen thuộc."),
            ("3. Nhánh ed-Trans (xanh lá):", "Gom giỏ có suy giảm thời gian γ, qua Encoder (W) → Decoder (A, Softmax) ra điểm chuyển đổi món mới (s)."),
            ("4. Gating weights (vàng) → r̂:", "Hàm Sigmoid (σ) học trọng số α riêng cho từng khách để trộn nhánh cũ (p) và món mới (s)."),
        ],
        size=12.0, space_after=10,
    )
    set_notes(s9_arch, """[5:25 – 5:45 | 20 giây]
Đây là sơ đồ kiến trúc gốc trong bài báo của Peng và cộng sự (IEEE TKDE).
Từ chuỗi giỏ hàng lịch sử bên trái, mô hình tách thành 2 nhánh: nhánh dưới UGP đo sở thích lặp lại, nhánh trên ed-Trans có suy giảm thời gian γ để học chuyển đổi món mới, và khối gating weights ở giữa tự học trọng số α để trộn ra điểm dự đoán cuối cùng r̂.""")

    # =========================================================================
    # SLIDE 10: HUẤN LUYỆN M² & SỰ PHỐI HỢP 4 NGUỒN STAGE 1
    # =========================================================================
    s9_syn = prs.slides.add_slide(blank)
    add_chrome(
        s9_syn, 10, TOTAL, "06 • HUẤN LUYỆN & ĐA NGUỒN",
        "Huấn luyện M² & Vai trò 4 Nguồn Ứng viên",
        "Cách M² học dự đoán giỏ hàng kế tiếp và lý do cần kết hợp thêm 3 nguồn bổ trợ.",
    )
    # Left column: M² Training flow
    add_rounded_box(s9_syn, Inches(0.65), Inches(1.82), Inches(5.45), Inches(4.82), WHITE, border_color=BORDER)
    add_text(s9_syn, Inches(0.88), Inches(2.02), Inches(5.0), Inches(0.38), "Quy trình huấn luyện M²-gp²t", size=15, bold=True, color=ROSE)
    add_bullets(
        s9_syn, Inches(0.88), Inches(2.54), Inches(5.0), Inches(3.9),
        [
            ("Tạo mẫu huấn luyện tự nhiên:", "Với mỗi khách có ≥ 2 giỏ hàng, lấy giỏ cuối cùng làm nhãn dự đoán và các giỏ trước đó làm đầu vào."),
            ("Hàm mất mát (Cross-Entropy):", "Tối ưu xác suất Softmax trên toàn bộ 27,332 sản phẩm để đẩy đúng các món trong giỏ kế tiếp lên đầu."),
            ("Thuật toán Adagrad + Early Stopping:", "Tự động dừng khi mất mát trên tập kiểm định nội bộ không cải thiện, tránh học vẹt."),
            ("Điểm mạnh & Giới hạn của M²:", "Rất mạnh với khách cũ (Warm R@80 = 53.6%), nhưng cần nguồn khác hỗ trợ khám phá món mới & khách Cold-start."),
        ],
        size=11.8, space_after=10,
    )

    # Right column: 4-Source Stage 1 Complementarity
    add_rounded_box(s9_syn, Inches(6.35), Inches(1.82), Inches(6.33), Inches(4.82), BLUE_LIGHT, border_color=BLUE)
    add_text(s9_syn, Inches(6.58), Inches(2.02), Inches(5.9), Inches(0.38), "Phân công nhiệm vụ 4 nguồn ở Tầng 1", size=15, bold=True, color=NAVY)

    sources = [
        ("1. M²-gp²t (Top-80)", "Trụ cột chính: học mua lặp lại + chuyển đổi giỏ hàng theo thời gian.", ROSE),
        ("2. Implicit ALS (Top-30)", "Phân rã ma trận: tìm món MỚI dựa trên nhóm khách hàng có gu giống nhau.", NAVY),
        ("3. Item-CF 180 ngày (Top-30)", "Đồng xuất hiện trong giỏ: bắt các cặp hay mua kèm (tã + khăn ướt, sữa + bình).", NAVY),
        ("4. Global & Local Pop 30d", "Bán chạy theo cửa hàng/tỉnh: giải quyết trực tiếp 135,235 khách Cold-start.", TEAL),
    ]
    for i, (st, sb, sacc) in enumerate(sources):
        y0 = Inches(2.58 + i * 0.96)
        add_rounded_box(s9_syn, Inches(6.58), y0, Inches(5.88), Inches(0.84), WHITE, border_color=sacc)
        add_text(s9_syn, Inches(6.74), y0 + Inches(0.06), Inches(5.55), Inches(0.28), st, size=12, bold=True, color=sacc)
        add_text(s9_syn, Inches(6.74), y0 + Inches(0.36), Inches(5.55), Inches(0.42), sb, size=11, color=SLATE)

    set_notes(s9_syn, """[5:25 – 6:10 | 45 giây]
Về cách huấn luyện, với mỗi khách hàng có từ 2 giỏ trở lên, M² lấy giỏ cuối làm nhãn và các giỏ trước đó làm đầu vào, tối ưu bằng hàm Cross-Entropy trên 27,332 sản phẩm với Adagrad và Early Stopping.
M² một mình đã phủ được tới 53.6% giỏ hàng khách cũ trong Top-80. Tuy nhiên để bao phủ thêm các sản phẩm mới và nhóm khách Cold-start, em kết hợp thêm 3 nguồn bổ trợ có vai trò không trùng lắp: ALS tìm món mới theo người giống gu, Item-CF bắt các cặp mua kèm trong 180 ngày gần nhất, và Local Pop phục vụ khách mới theo đúng khu vực.""")

    # =========================================================================
    # SLIDE 10: GIẢI THÍCH 3 YẾU TỐ M² KÈM VÍ DỤ DỄ HIỂU (CHỈ SỐ DƯỚI CHUẨN TOÁN)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(
        s8, 11, TOTAL, "06 • MINH HỌA M²",
        "Giải thích 3 Yếu tố của M² qua Ví dụ Thực tế",
        "Cách mô hình M² hiểu thói quen mua tã, sữa của từng bậc phụ huynh cho sản phẩm em bé.",
    )
    m2_examples = [
        (
            "1. Sở thích lặp lại (P_{UGP})",
            "Ghi nhớ món khách hay mua đi mua lại",
            "Ví dụ:\nChị Lan trong 6 tháng qua đã mua 8 lần đúng hộp Sữa Meiji số 0 (800g) và Tã Merries size M.\n\n→ P_{UGP} chấm điểm rất cao cho đúng 2 sản phẩm quen thuộc này.",
            PINK_LIGHT, ROSE,
        ),
        (
            "2. Chuyển đổi giỏ hàng (S_{TPI})",
            "Dự đoán món kế tiếp từ giỏ hàng gần nhất",
            "Ví dụ:\nTháng trước chị Lan mua Tã size S và Bình sữa sơ sinh. Dữ liệu từ hàng trăm nghìn mẹ khác cho thấy tháng sau hay mua tiếp Tã size M và Bột ăn dặm.\n\n→ S_{TPI} đẩy Tã size M & Bột ăn dặm lên cao.",
            BLUE_LIGHT, NAVY,
        ),
        (
            "3. Trọng số cá nhân (α_{u})",
            "Tự điều chỉnh tỷ lệ Cũ / Mới cho từng người",
            "Ví dụ:\n• Chị Lan chỉ trung thành hãng cũ → mô hình tự học α_{u} ≈ 0.85 (ưu tiên P_{UGP}).\n• Chị Mai hay thử đồ mới → mô hình học α_{u} ≈ 0.45 (ưu tiên S_{TPI} hơn).",
            WHITE, TEAL,
        ),
    ]
    for i, (et, esub, ebody, bgc, acc) in enumerate(m2_examples):
        left = Inches(0.65 + i * 4.1)
        add_rounded_box(s8, left, Inches(1.85), Inches(3.88), Inches(4.78), bgc, border_color=acc)
        add_rounded_box(s8, left + Inches(0.18), Inches(2.05), Inches(3.52), Inches(0.54), acc)
        add_math_text(s8, left + Inches(0.22), Inches(2.14), Inches(3.44), Inches(0.38), et, size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s8, left + Inches(0.20), Inches(2.74), Inches(3.48), Inches(0.55), esub, size=12, bold=True, color=NAVY)
        add_math_text(s8, left + Inches(0.20), Inches(3.38), Inches(3.48), Inches(3.05), ebody, size=12.2, color=SLATE)

    set_notes(s8, """[6:10 – 6:50 | 40 giây]
Để minh họa trực quan 3 thành phần vừa trình bày:
Nếu chị Lan đã mua 8 lần Sữa Meiji và Tã Merries thì P_UGP chấm điểm rất cao cho 2 món quen này.
Nếu tháng trước chị mua Tã size S, S_TPI học từ cộng đồng để đẩy Tã size M và Bột ăn dặm lên.
Và α_u tự điều chỉnh: chị Lan trung thành hãng cũ sẽ có α ≈ 0.85, còn chị Mai thích thử đồ mới có α ≈ 0.45.""")

    # =========================================================================
    # SLIDE 11: ĐẶC TRƯNG STAGE 2 — TỶ LỆ ĐÓNG GÓP & TOP-5 ĐẶC TRƯNG
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(
        s9, 12, TOTAL, "07 • TẦNG 2 — ĐẶC TRƯNG",
        "Tỷ lệ Đóng góp & Top-5 Đặc trưng Quan trọng",
        "LightGBM LambdaRank kết hợp 44 đặc trưng; 5 đặc trưng dẫn đầu chiếm ~69% sức mạnh mô hình.",
    )
    s9.shapes.add_picture(str(charts["fi"]), Inches(0.55), Inches(1.80), width=Inches(6.25))

    add_rounded_box(s9, Inches(6.95), Inches(1.80), Inches(5.75), Inches(4.85), WHITE, border_color=BORDER)
    add_text(s9, Inches(7.18), Inches(1.98), Inches(5.3), Inches(0.38), "Giải thích 5 đặc trưng đóng góp cao nhất", size=14.5, bold=True, color=ROSE)

    top5 = [
        ("1. m2_r_hat (33.5%)", "Điểm dự đoán tổng hợp của M² — tín hiệu mạnh nhất quyết định thứ hạng."),
        ("2. m2_p_ugp (14.5%)", "Mức độ mua lặp lại sản phẩm quen thuộc của riêng từng khách hàng."),
        ("3. ui_days_since_last (10.3%)", "Số ngày từ lần mua gần nhất — giúp bắt đúng thời điểm sắp hết tã, sữa."),
        ("4. m2_rank (6.2%)", "Thứ hạng sản phẩm do M² xếp hạng trong danh sách ứng viên của khách."),
        ("5. m2_s_tpi (4.6%)", "Điểm chuyển đổi giỏ hàng — phát hiện xu hướng mua món mới gần đây."),
    ]
    for i, (ft, fd) in enumerate(top5):
        y0 = Inches(2.48 + i * 0.80)
        bg_row = PINK_LIGHT if i % 2 == 0 else BLUE_LIGHT
        add_rounded_box(s9, Inches(7.15), y0, Inches(5.35), Inches(0.70), bg_row)
        add_text(s9, Inches(7.28), y0 + Inches(0.05), Inches(5.10), Inches(0.26), ft, size=11.5, bold=True, color=NAVY)
        add_text(s9, Inches(7.28), y0 + Inches(0.31), Inches(5.10), Inches(0.36), fd, size=10.5, color=SLATE)

    set_notes(s9, """[6:50 – 7:35 | 45 giây]
Ở Tầng 2, em huấn luyện LightGBM LambdaRank với 44 đặc trưng. Biểu đồ bên trái thể hiện tỷ lệ đóng góp Gain của Top-10 đặc trưng cao nhất.
5 đặc trưng dẫn đầu chiếm gần 70% sức mạnh mô hình: m2_r_hat (33.5%), m2_p_ugp (14.5%), số ngày từ lần mua cuối ui_days_since_last (10.3%), thứ hạng m2_rank (6.2%) và điểm chuyển đổi m2_s_tpi (4.6%).""")

    # =========================================================================
    # SLIDE 12: KẾT QUẢ 9 PHƯƠNG PHÁP TRÊN 100% TẬP TEST
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(
        s10, 13, TOTAL, "08 • KẾT QUẢ THỰC NGHIỆM",
        "So sánh 9 Phương pháp trên 100% Tập Test",
        "Đánh giá công bằng trên 644,970 khách hàng thật của tháng 02/2025 (final_groundtruth).",
    )
    s10.shapes.add_picture(str(charts["9methods"]), Inches(0.55), Inches(1.75), width=Inches(8.50))

    add_kpi_card(s10, Inches(9.30), Inches(1.85), Inches(3.38), Inches(1.42), "29.63%", "ALL Recall@10 (R@12: 31.0%)", "NDCG@10: 28.10% | MAP@10: 21.45%", ROSE)
    add_kpi_card(s10, Inches(9.30), Inches(3.48), Inches(3.38), Inches(1.42), "36.17%", "Khách cũ (WARM R@10)", "Đoán trúng > 1/3 giỏ hàng (~1.2 món)", NAVY)
    add_kpi_card(s10, Inches(9.30), Inches(5.11), Inches(3.38), Inches(1.42), "4.96%", "Khách mới (COLD R@10)", "Vượt xa gợi ý phổ biến Pop30d (3.22%)", TEAL)

    set_notes(s10, """[7:35 – 8:20 | 45 giây]
Đây là kết quả thực nghiệm đầy đủ của 9 phương pháp trên 100% tập Test gồm 644,970 khách hàng thật của tháng 2/2025.
Two-Stage v2 FULL đạt cao nhất ở mọi thước đo: Recall@10 = 29.63%, NDCG@10 = 28.10%. Riêng khách cũ đoán trúng 36.17% (> 1/3 giỏ hàng, ~1.2 món trúng trong Top-10), còn khách mới Cold-start đạt 4.96%.""")

    # =========================================================================
    # SLIDE 13: ABLATION STUDY
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(
        s11, 14, TOTAL, "09 • ĐÁNH GIÁ KẾT HỢP",
        "Hiệu quả Kết hợp M² và Hệ thống Hai tầng",
        "Đối chiếu trực tiếp giữa Chỉ M², Chỉ LightGBM (không M²), Two-Stage v1 và Two-Stage v2.",
    )
    s11.shapes.add_picture(str(charts["ablation"]), Inches(0.65), Inches(1.78), width=Inches(12.0))

    add_rounded_box(s11, Inches(0.65), Inches(6.15), Inches(12.0), Inches(0.68), PINK_LIGHT, border_color=PINK)
    add_text(
        s11, Inches(0.85), Inches(6.28), Inches(11.6), Inches(0.42),
        "Kết luận: Thiếu M² (chỉ dùng LightGBM) hay thiếu Tầng 2 (chỉ dùng M²) đều giảm mạnh độ chính xác — sự kết hợp dẫn đầu ở cả 3 phân khúc ALL, WARM và COLD.",
        size=11.8, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )
    set_notes(s11, """[8:20 – 8:55 | 35 giây]
Biểu đồ Ablation Study khẳng định rõ: bỏ M² (chỉ dùng LightGBM) làm khách cũ giảm từ 0.362 xuống 0.307; ngược lại chỉ dùng M² một tầng chỉ đạt 0.328 ở khách cũ và 0.032 ở khách mới. Kết hợp cả hai ở v2 FULL dẫn đầu đồng đều cả 3 nhóm.""")

    # =========================================================================
    # SLIDE 14: VÒNG ĐỜI TỰ CẢI TIẾN MLOPS
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(
        s12, 15, TOTAL, "10 • MLOPS",
        "Vòng đời Tự Cải Tiến Mô hình (MLOps)",
        "Cài đặt gọn nhẹ trong src/mlops_lifecycle.py giúp hệ thống tự giám sát và cập nhật an toàn.",
    )
    mlops_cards = [
        ("1. Giám sát Drift\ncheck_drift()", "Theo dõi tỷ lệ Cold-start và Recall@10 hàng tháng.\n\nTự động cảnh báo kích hoạt train lại nếu chất lượng giảm > 3%.", PINK_LIGHT, ROSE),
        ("2. Huấn luyện mới\nChallenger Model", "Nạp thêm dữ liệu tháng mới nhất, huấn luyện lại mô hình ứng viên (Challenger) trên tập dữ liệu cập nhật.", BLUE_LIGHT, NAVY),
        ("3. Cổng kiểm duyệt\nevaluate_gate()", "So sánh trực tiếp Challenger với mô hình đang chạy (Champion) trên chỉ số NDCG@10 và Recall@10.", PINK_LIGHT, ROSE),
        ("4. Cập nhật & Rollback\nregistry.json", "Chỉ tự động nâng cấp lên Champion khi tốt hơn; lưu lịch sử phiên bản cũ để khôi phục ngay bằng rollback_champion().", BLUE_LIGHT, TEAL),
    ]
    for i, (mt, mb, bgc, acc) in enumerate(mlops_cards):
        left = Inches(0.55 + i * 3.12)
        add_rounded_box(s12, left, Inches(2.00), Inches(2.82), Inches(4.45), bgc, border_color=acc)
        add_rounded_box(s12, left + Inches(0.14), Inches(2.18), Inches(2.54), Inches(0.76), acc)
        add_text(s12, left + Inches(0.18), Inches(2.24), Inches(2.46), Inches(0.64), mt, size=11.8, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s12, left + Inches(0.20), Inches(3.15), Inches(2.42), Inches(3.05), mb, size=12, color=NAVY)
        if i < 3:
            add_text(s12, left + Inches(2.82), Inches(3.95), Inches(0.32), Inches(0.5), "➜", size=20, bold=True, color=ROSE, align=PP_ALIGN.CENTER)

    set_notes(s12, """[8:55 – 9:30 | 35 giây]
Để hệ thống thích nghi liên tục theo mùa vụ và độ tuổi bé, em cài đặt vòng đời MLOps gọn nhẹ trong src/mlops_lifecycle.py: giám sát Drift, huấn luyện mô hình ứng viên, kiểm duyệt tự động Champion-vs-Challenger và lưu registry.json hỗ trợ Rollback tức thì.""")

    # =========================================================================
    # SLIDE 13: KẾT LUẬN & Q&A
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13)
    add_oval(s13, Inches(-1.0), Inches(-1.0), Inches(3.5), Inches(3.2), BLUE)
    add_oval(s13, Inches(10.8), Inches(-0.8), Inches(3.4), Inches(3.0), PINK)
    add_oval(s13, Inches(-0.8), Inches(5.0), Inches(3.4), Inches(3.0), PINK)
    add_oval(s13, Inches(10.5), Inches(4.8), Inches(3.6), Inches(3.2), BLUE)

    add_text(s13, Inches(1.2), Inches(1.05), Inches(10.9), Inches(0.6), "KẾT LUẬN & HƯỚNG PHÁT TRIỂN", size=26, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    concls = [
        ("1. Kiến trúc Hai tầng hiệu quả trên dữ liệu lớn", "Kết hợp M²-gp²t, đa nguồn ứng viên và LightGBM LambdaRank xử lý trọn vẹn 38.49M giao dịch sản phẩm em bé."),
        ("2. Kết quả kiểm chứng thuyết phục", "Đạt 29.63% Recall@10 (Khách cũ 36.17%, Khách mới 4.96%) trên 644,970 KH Test — vượt trội so với dùng đơn lẻ M² hoặc LightGBM."),
        ("3. Vòng đời tự cải tiến & Hướng mở rộng", "Đã tích hợp giám sát Drift, duyệt Champion/Challenger; tương lai mở rộng học chuỗi độ tuổi bé (SASRec) và sản phẩm mới (PhoBERT)."),
    ]
    for i, (ct, cb) in enumerate(concls):
        y0 = Inches(1.95 + i * 1.15)
        add_rounded_box(s13, Inches(1.75), y0, Inches(9.83), Inches(0.96), WHITE, border_color=PINK if i % 2 == 0 else BLUE)
        add_text(s13, Inches(2.0), y0 + Inches(0.10), Inches(9.3), Inches(0.32), ct, size=13.5, bold=True, color=ROSE if i % 2 == 0 else NAVY)
        add_text(s13, Inches(2.0), y0 + Inches(0.45), Inches(9.3), Inches(0.45), cb, size=11.8, color=SLATE)

    add_text(s13, Inches(2.0), Inches(5.65), Inches(9.33), Inches(0.58), "Cảm ơn Quý Thầy Cô đã lắng nghe!", size=24, bold=True, color=ROSE, align=PP_ALIGN.CENTER)
    add_text(s13, Inches(2.0), Inches(6.25), Inches(9.33), Inches(0.40), "Kính mời Hội đồng đặt câu hỏi & góp ý (Q&A)", size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    set_notes(s13, """[9:10 – 10:00 | 50 giây]
Tóm lại, đồ án đã xây dựng thành công hệ thống gợi ý giỏ hàng tiếp theo hai tầng cho sản phẩm em bé, chứng minh rõ hiệu quả kết hợp giữa M² và LightGBM trên 644,970 khách hàng thật, đồng thời bổ sung vòng đời MLOps tự cải tiến.
Trong tương lai, hệ thống có thể mở rộng thêm mô hình chuỗi thời gian để theo sát giai đoạn lớn lên của bé.
Em xin chân thành cảm ơn quý thầy cô đã lắng nghe và rất mong nhận được câu hỏi từ hội đồng!""")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Successfully generated {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
