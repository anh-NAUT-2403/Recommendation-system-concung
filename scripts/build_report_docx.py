"""Generate scientific paper-style DOCX report for DS300 (UIT — VNU-HCM).

Closely matches the exact Springer/LNCS single-column Vietnamese research paper
format of `Team10_Final_Report.pdf` (DS300 — Recommendation System):
  - Top UIT logo + centered paper title + clean single-line author & advisor block
  - Centered indented "Tóm tắt nội dung" + Keywords on Page 1
  - Continuous numbered sections: 1 Giới Thiệu -> 2 Công Trình Liên Quan ->
    3 Bộ Dữ Liệu -> 4 Hướng Tiếp Cận -> 5 Thực Nghiệm và Phân Tích Kết Quả ->
    6 Kết Luận -> Tài liệu (no awkward chapter page breaks)
  - Academic booktabs-style tables (caption "Bảng X" below) and crisp 250-300 DPI
    charts & LaTeX equations (caption "Hình X" below)
  - Zero brand-name mentions ("sản phẩm cho em bé" throughout)

Output: `docs/Bao_Cao_DS300_He_Thong_Goi_Y_San_Pham_Em_Be.docx`
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
CHARTS_DIR = ROOT / "docs" / "slide_charts"
LOGO_PATH = ASSETS_DIR / "uit_logo.png"
OUT_DOCX = ROOT / "docs" / "Bao_Cao_DS300_He_Thong_Goi_Y_San_Pham_Em_Be.docx"

INK = RGBColor(0x11, 0x18, 0x27)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
MUTED = RGBColor(0x4B, 0x55, 0x63)
LINK_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
FONT = "Times New Roman"


# ---------------------------------------------------------------------------
# 1. Generate Clean Academic Diagrams & Formula PNGs (No Brand Names)
# ---------------------------------------------------------------------------
def build_paper_figures() -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    out: dict[str, Path] = {}

    # --- Fig 1: Temporal Split Diagram ---
    fig, ax = plt.subplots(figsize=(9.2, 3.4), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    months = [f"T{m:02d}/24" for m in range(1, 13)] + ["T01/25", "T02/25"]
    for i, m in enumerate(months):
        ax.text(i + 0.5, 3.85, m, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1B365D")
        ax.plot([i, i], [0.45, 3.65], color="#E2E8F0", linewidth=0.8, linestyle="--", zorder=1)

    splits = [
        ("Tập Train (628,069 KH)", 0, 11, 11, 12, "#2563EB", "#F59E0B", 2.75),
        ("Tập Validation (650,348 KH)", 0, 12, 12, 13, "#2563EB", "#F59E0B", 1.75),
        ("Tập Test — Ground Truth (644,970 KH)", 0, 13, 13, 14, "#1B365D", "#DC2626", 0.75),
    ]
    for name, h0, h1, l0, l1, hc, lc, y in splits:
        ax.add_patch(mpatches.FancyBboxPatch((h0 + 0.08, y), h1 - h0 - 0.16, 0.58, boxstyle="round,pad=0.04", fc=hc, ec="none", alpha=0.9, zorder=2))
        ax.text((h0 + h1) / 2, y + 0.29, f"Lịch sử ({h1 - h0} tháng) — {name}", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold", zorder=3)
        ax.add_patch(mpatches.FancyBboxPatch((l0 + 0.08, y), l1 - l0 - 0.16, 0.58, boxstyle="round,pad=0.04", fc=lc, ec="none", zorder=2))
        ax.text((l0 + l1) / 2, y + 0.29, "Nhãn", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=3)

    ax.text(7.2, 0.16, "Mọi đặc trưng và mô hình đều chỉ sử dụng dữ liệu giao dịch ≤ mốc cắt (Zero Data Leakage).", ha="center", va="center", fontsize=8.2, style="italic", color="#475569")
    plt.tight_layout()
    p_split = ASSETS_DIR / "fig_temporal_split.png"
    fig.savefig(p_split, dpi=250, facecolor="white")
    plt.close(fig)
    out["split"] = p_split

    # --- Fig 2: Full Two-Stage + Batch Serving + MLOps Architecture ---
    fig, ax = plt.subplots(figsize=(10.0, 4.5), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#1B365D"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.35, zorder=2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + (h - 0.42) / 2, body, ha="center", va="center", fontsize=7.6, color="#1F2937", linespacing=1.35, zorder=3)

    box(0.2, 1.85, 1.85, 2.55, "DỮ LIỆU SẠCH", "38.49M giao dịch\n14.99M giỏ hàng\n2.57M khách hàng\n27,332 sản phẩm\n(6/6 Sanity PASS)", "#F8FAFC", "#1B365D")
    box(2.45, 1.85, 2.30, 2.55, "TẦNG 1 — 4 NGUỒN", "• M²-gp²t (Top-80)\n• Implicit ALS (Top-30)\n• Item-CF 180d (Top-30)\n• Global & Local Pop 30d\n→ ~107 ứng viên / KH\n(PoolRecall 48.32%)", "#FFF1F2", "#E11D48", "#C81E4A")
    box(5.15, 1.85, 2.35, 2.55, "TẦNG 2 — XẾP HẠNG", "44 Đặc trưng chuyên biệt:\n• 12 tín hiệu 4 nguồn\n• Chu kỳ mua lặp lại\n• Brand & Category\n• 5 cột nhân khẩu học\n→ LightGBM LambdaRank\n(675 cây, Final Retrain)", "#EFF6FF", "#2563EB", "#1D4ED8")
    box(7.90, 1.85, 1.90, 2.55, "BATCH SERVING", "Top-10 cá nhân hóa\nLưu sẵn SQLite/Redis\n(demo_bundle .db)\nTra cứu < 10 ms\n0% tải GPU client", "#ECFDF5", "#10B981", "#047857")

    for x0, x1 in [(2.12, 2.38), (4.82, 5.08), (7.57, 7.83)]:
        ax.annotate("", xy=(x1, 3.12), xytext=(x0, 3.12), arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.7))

    box(
        0.2, 0.22, 9.6, 1.15,
        "VÒNG ĐỜI TỰ CẢI TIẾN MLOPS (src/mlops_lifecycle.py)",
        "1. Giám sát Drift (check_drift: Recall tụt >3% / Cold-start >5%)   ➜   2. Huấn luyện Challenger trên dữ liệu mới\n"
        "3. Cổng kiểm duyệt tự động (Champion vs Challenger Gate)   ➜   4. Lưu phiên bản registry.json & Rollback tức thì",
        "#FEFCE8", "#D97706", "#B45309",
    )
    ax.annotate("", xy=(8.85, 1.44), xytext=(8.85, 1.78), arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.5, ls="--"))
    ax.annotate("", xy=(1.12, 1.78), xytext=(1.12, 1.44), arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.5, ls="--"))

    plt.tight_layout()
    p_arch = ASSETS_DIR / "fig_architecture.png"
    fig.savefig(p_arch, dpi=250, facecolor="white")
    plt.close(fig)
    out["arch"] = p_arch

    # --- Extra LaTeX metric equations (matching paper style Equations 5-8) ---
    metric_eqs = [
        ("eq_recall", r"$\mathrm{Recall}@K(u) = \frac{|\mathrm{Top}_K(u) \cap G_u|}{|G_u|}, \qquad \mathrm{Precision}@K(u) = \frac{|\mathrm{Top}_K(u) \cap G_u|}{K}$", (7.6, 0.72), 14.0),
        ("eq_ndcg", r"$\mathrm{NDCG}@K(u) = \frac{\mathrm{DCG}@K(u)}{\mathrm{IDCG}@K(u)}, \qquad \mathrm{DCG}@K(u) = \sum_{j=1}^{K} \frac{\mathbb{I}(i_j \in G_u)}{\log_2(j + 1)}$", (8.0, 0.80), 13.5),
        ("eq_map", r"$\mathrm{AP}@K(u) = \frac{1}{\min(|G_u|, K)} \sum_{j=1}^{K} \mathrm{Precision}@j(u) \cdot \mathbb{I}(i_j \in G_u)$", (7.4, 0.76), 13.5),
    ]
    with plt.rc_context({"mathtext.fontset": "cm"}):
        for key, tex, fsize, pts in metric_eqs:
            fig, ax = plt.subplots(figsize=fsize)
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")
            ax.axis("off")
            ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=pts, color="#111827")
            plt.tight_layout(pad=0.04)
            fp = ASSETS_DIR / f"{key}.png"
            fig.savefig(fp, dpi=300, transparent=True)
            plt.close(fig)
            out[key] = fp

    return out


# ---------------------------------------------------------------------------
# 2. Paper-Style Word XML Helpers (Matching Team10_Final_Report.pdf)
# ---------------------------------------------------------------------------
def set_cell_margins(cell, top=55, bottom=55, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_booktabs_borders(table) -> None:
    """Classic Springer/LaTeX academic table: clean top/bottom/mid horizontal rules."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="111827"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111827"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_header_bottom_rule(row) -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="111827"/>'
                f'</w:tcBorders>'
            )
        )


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_p(doc: Document, text: str, bold_prefix: str = "", indent: float = 0.6, space_after: float = 4.5, size: float = 11.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(space_after)
    if indent > 0:
        p.paragraph_format.first_line_indent = Cm(indent)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = INK
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = INK


def add_bullet(doc: Document, lead: str, text: str, size: float = 11.2) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.space_after = Pt(3)
    if lead:
        r0 = p.add_run(lead + " ")
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = INK
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = INK


def add_sec1(doc: Document, title: str) -> None:
    """Paper-style Level-1 numbered section (e.g., `1  Giới Thiệu`), continuous flow."""
    h = doc.add_heading(title, level=1)
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    for r in h.runs:
        r.font.name = FONT
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = INK


def add_sec2(doc: Document, title: str) -> None:
    h = doc.add_heading(title, level=2)
    h.paragraph_format.space_before = Pt(10)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True
    for r in h.runs:
        r.font.name = FONT
        r.font.size = Pt(12.2)
        r.font.bold = True
        r.font.color.rgb = INK


def add_sec3(doc: Document, title: str) -> None:
    h = doc.add_heading(title, level=3)
    h.paragraph_format.space_before = Pt(7)
    h.paragraph_format.space_after = Pt(3)
    h.paragraph_format.keep_with_next = True
    for r in h.runs:
        r.font.name = FONT
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.italic = True
        r.font.color.rgb = INK


def add_paper_figure(doc: Document, img_path: Path, fig_num: int, caption: str, width_cm: float = 14.5) -> None:
    """Centered figure with paper-style caption `Hình X  Caption` below."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.left_indent = Cm(0.4)
    p_cap.paragraph_format.right_indent = Cm(0.4)
    p_cap.paragraph_format.space_after = Pt(8)
    r1 = p_cap.add_run(f"Hình {fig_num}  ")
    r1.font.name = FONT
    r1.font.size = Pt(10)
    r1.font.bold = True
    r1.font.color.rgb = INK
    r2 = p_cap.add_run(caption)
    r2.font.name = FONT
    r2.font.size = Pt(10)
    r2.font.color.rgb = INK


def add_paper_equation(doc: Document, img_path: Path, eq_num: int, width_cm: float = 10.5) -> None:
    """Centered LaTeX formula with right-aligned equation number `(k)` using borderless 2-col table."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells
    c0.width = Cm(14.0)
    c1.width = Cm(1.5)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    p0.add_run().add_picture(str(img_path), width=Cm(width_cm))
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p1.add_run(f"({eq_num})")
    r.font.name = FONT
    r.font.size = Pt(11)
    r.font.color.rgb = INK
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_paper_table(
    doc: Document,
    tbl_num: int,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    highlight_last: bool = False,
    font_size: float = 9.5,
) -> None:
    """Academic booktabs table with paper-style `Bảng X  Caption` placed below (matching PDF sample)."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_booktabs_borders(table)

    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    set_header_bottom_rule(hdr)
    for j, htxt in enumerate(headers):
        cell = hdr.cells[j]
        set_cell_shading(cell, "F3F4F6")
        set_cell_margins(cell, top=65, bottom=65, left=70, right=70)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(htxt)
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = INK

    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = highlight_last and (i == len(rows) - 1)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if is_hl:
                set_cell_shading(cell, "EFF6FF")
            set_cell_margins(cell, top=50, bottom=50, left=70, right=70)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl
            r.font.color.rgb = INK

    if col_widths_cm:
        for row in table.rows:
            for j, w in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.left_indent = Cm(0.3)
    p_cap.paragraph_format.space_before = Pt(3)
    p_cap.paragraph_format.space_after = Pt(8)
    r1 = p_cap.add_run(f"Bảng {tbl_num}  ")
    r1.font.name = FONT
    r1.font.size = Pt(10)
    r1.font.bold = True
    r1.font.color.rgb = INK
    r2 = p_cap.add_run(caption)
    r2.font.name = FONT
    r2.font.size = Pt(10)
    r2.font.color.rgb = INK


# ---------------------------------------------------------------------------
# 3. Assemble Complete Scientific Paper DOCX (Matching Team10_Final_Report.pdf)
# ---------------------------------------------------------------------------
def build_paper_report() -> Path:
    figs = build_paper_figures()

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(11.5)
    normal.font.color.rgb = INK

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.7)
    sec.right_margin = Cm(2.7)
    sec.different_first_page_header_footer = True

    # Page 1 header (exact style of Team10_Final_Report.pdf: centered course title)
    p_fh = sec.first_page_header.paragraphs[0]
    p_fh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rfh = p_fh.add_run("DS300 - Recommendation System")
    rfh.font.name = FONT
    rfh.font.size = Pt(10.5)
    rfh.font.color.rgb = INK

    p_ff = sec.first_page_footer.paragraphs[0]
    p_ff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rff = p_ff.add_run("1")
    rff.font.name = FONT
    rff.font.size = Pt(10)
    rff.font.color.rgb = INK

    # Subsequent pages header (course title + italic running paper title + page number)
    p_hdr = sec.header.paragraphs[0]
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rh1 = p_hdr.add_run("DS300 - Recommendation System\n")
    rh1.font.name = FONT
    rh1.font.size = Pt(10)
    rh1.font.color.rgb = INK
    rh2 = p_hdr.add_run("Hệ Thống Khuyến Nghị Giỏ Hàng Tiếp Theo Cho Sản Phẩm Em Bé   |   Trang ")
    rh2.font.name = FONT
    rh2.font.size = Pt(9.5)
    rh2.font.italic = True
    rh2.font.color.rgb = MUTED
    rh_pg = p_hdr.add_run()
    rh_pg.font.name = FONT
    rh_pg.font.size = Pt(9.5)
    rh_pg.font.color.rgb = INK
    add_page_number_field(rh_pg)

    # =========================================================================
    # PAGE 1: PAPER HEADER BLOCK (UIT Logo + Title + Authors + Abstract + Keywords)
    # =========================================================================
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_before = Pt(4)
    p_logo.paragraph_format.space_after = Pt(10)
    p_logo.add_run().add_picture(str(LOGO_PATH), width=Cm(2.6))

    # Main Paper Title (centered, clean, ZERO "Con Cưng")
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    rt = p_title.add_run("Hệ Thống Khuyến Nghị Giỏ Hàng Tiếp Theo\nCho Sản Phẩm Em Bé")
    rt.font.name = FONT
    rt.font.size = Pt(18)
    rt.font.bold = True
    rt.font.color.rgb = INK

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(14)
    rs = p_sub.add_run("Kiến trúc Hai tầng kết hợp Mô hình M²-gp²t, Đa nguồn Ứng viên và LightGBM LambdaRank")
    rs.font.name = FONT
    rs.font.size = Pt(11.5)
    rs.font.italic = True
    rs.font.color.rgb = MUTED

    # Advisor & Student block — cleanly formatted on single lines (NEVER wraps!)
    p_adv = doc.add_paragraph()
    p_adv.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_adv.paragraph_format.space_after = Pt(2)
    r_adv1 = p_adv.add_run("Giảng viên hướng dẫn: ")
    r_adv1.font.name = FONT
    r_adv1.font.size = Pt(12.5)
    r_adv1.font.bold = True
    r_adv2 = p_adv.add_run("Huỳnh Văn Tín")
    r_adv2.font.name = FONT
    r_adv2.font.size = Pt(12.5)
    r_adv2.font.bold = True
    r_adv2.font.color.rgb = NAVY
    r_sup1 = p_adv.add_run("1,2")
    r_sup1.font.name = FONT
    r_sup1.font.size = Pt(8.5)
    r_sup1.font.superscript = True

    p_stu = doc.add_paragraph()
    p_stu.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_stu.paragraph_format.space_after = Pt(8)
    r_stu1 = p_stu.add_run("Sinh viên thực hiện: ")
    r_stu1.font.name = FONT
    r_stu1.font.size = Pt(11.5)
    r_stu2 = p_stu.add_run("Phan Vũ Anh Tuấn")
    r_stu2.font.name = FONT
    r_stu2.font.size = Pt(11.5)
    r_stu2.font.bold = True
    r_sup2 = p_stu.add_run("1,2*")
    r_sup2.font.name = FONT
    r_sup2.font.size = Pt(8.5)
    r_sup2.font.superscript = True
    r_mssv = p_stu.add_run(" (MSSV: 23521727)")
    r_mssv.font.name = FONT
    r_mssv.font.size = Pt(11.5)

    # Affiliations & Emails (exact Springer style of Team10_Final_Report.pdf)
    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.line_spacing = 1.2
    p_aff.paragraph_format.space_after = Pt(6)
    for num, line in [
        ("1", "Khoa Khoa Học & Kỹ Thuật Thông Tin, Trường Đại Học Công Nghệ Thông Tin, TP.HCM, Việt Nam.\n"),
        ("2", "Đại Học Quốc Gia TP.HCM, Việt Nam."),
    ]:
        rsup = p_aff.add_run(num)
        rsup.font.name = FONT
        rsup.font.size = Pt(8)
        rsup.font.superscript = True
        rline = p_aff.add_run(line)
        rline.font.name = FONT
        rline.font.size = Pt(10.5)
        rline.font.color.rgb = INK

    p_em = doc.add_paragraph()
    p_em.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_em.paragraph_format.space_after = Pt(16)
    for txt, col in [
        ("*Corresponding author. E-mail: ", INK),
        ("23521727@gm.uit.edu.vn", LINK_BLUE),
        (";\nContributing author: ", INK),
        ("tinhv@uit.edu.vn", LINK_BLUE),
        (";", INK),
    ]:
        re = p_em.add_run(txt)
        re.font.name = FONT
        re.font.size = Pt(10)
        re.font.color.rgb = col

    # Abstract block (centered bold heading + indented justified body matching PDF sample)
    p_abs_h = doc.add_paragraph()
    p_abs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_h.paragraph_format.space_after = Pt(6)
    r_ah = p_abs_h.add_run("Tóm tắt nội dung")
    r_ah.font.name = FONT
    r_ah.font.size = Pt(11.5)
    r_ah.font.bold = True

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.left_indent = Cm(0.9)
    p_abs.paragraph_format.right_indent = Cm(0.9)
    p_abs.paragraph_format.line_spacing = 1.22
    p_abs.paragraph_format.space_after = Pt(8)
    r_ab = p_abs.add_run(
        "Trong lĩnh vực bán lẻ sản phẩm cho em bé, hành vi mua sắm của phụ huynh mang tính đặc thù cao: "
        "vừa diễn ra theo chu kỳ mua lặp lại đều đặn đối với các mặt hàng thiết yếu (tã bỉm, sữa bột, khăn ướt), "
        "vừa liên tục dịch chuyển sang các sản phẩm mới khi trẻ lớn lên theo từng tháng tuổi (lên kích cỡ tã, đổi số sữa, "
        "bắt đầu ăn dặm). Để hỗ trợ người dùng nhanh chóng tìm thấy những sản phẩm phù hợp nhất cho lần mua kế tiếp "
        "giữa hàng chục nghìn mặt hàng, trong báo cáo này chúng tôi xây dựng một Hệ thống Khuyến nghị Giỏ hàng Tiếp theo "
        "(Next-Basket Recommendation) theo kiến trúc Hai tầng trên bộ dữ liệu giao dịch bán lẻ sản phẩm cho em bé quy mô lớn "
        "(38,492,976 giao dịch sạch trong 13 tháng, 2,569,978 khách hàng và 27,332 sản phẩm). Ở Tầng 1, chúng tôi cài đặt "
        "mô hình M²-gp²t tối ưu trên ma trận thưa GPU (tăng tốc 7.5 lần) kết hợp với 3 nguồn bổ trợ gồm Implicit ALS, "
        "Item-CF 180 ngày và Popularity Toàn quốc/Địa phương nhằm mở rộng độ bao phủ lên 48.32% trên tập kiểm tra. "
        "Ở Tầng 2, hệ thống trích xuất 44 đặc trưng chuyên biệt (tín hiệu đa nguồn, chu kỳ mua lại, sở thích thương hiệu/danh mục, "
        "nhân khẩu học cho khách hàng mới và xu hướng gần đây) để huấn luyện mô hình học xếp hạng LightGBM LambdaRank. "
        "Kết quả đánh giá trên 100% tập kiểm tra độc lập tháng 02/2025 (644,970 khách hàng) với 9 phương pháp đối chiếu và "
        "nghiên cứu cắt bỏ (Ablation Study) cho thấy hệ thống đề xuất đạt Recall@10 = 29.63% (Recall@12 = 30.99%), "
        "NDCG@10 = 28.10% và MAP@10 = 21.45%; riêng nhóm khách hàng cũ đạt 36.17% Recall@10 (trúng hơn 1/3 giỏ hàng) "
        "và khách hàng mới Cold-start đạt 4.96% (vượt +66.7% so với Baseline v1 và +54.2% so với Popularity 30 ngày). "
        "Hệ thống đề xuất vượt +11.56% Recall@10 so với chỉ dùng bài báo gốc M² và +16.95% so với chỉ dùng LightGBM không có M². "
        "Ngoài ra, báo cáo hoàn thiện ứng dụng Demo Offline Batch Serving (< 10ms) và vòng đời MLOps tự cải tiến."
    )
    r_ab.font.name = FONT
    r_ab.font.size = Pt(10.5)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.left_indent = Cm(0.9)
    p_kw.paragraph_format.right_indent = Cm(0.9)
    p_kw.paragraph_format.space_after = Pt(12)
    rk1 = p_kw.add_run("Keywords: ")
    rk1.font.name = FONT
    rk1.font.size = Pt(10.5)
    rk1.font.bold = True
    rk2 = p_kw.add_run(
        "Next-Basket Recommendation, Baby Products Dataset, Two-Stage Recommender System, "
        "M²-gp²t, LightGBM LambdaRank, Implicit ALS, Item-CF, Cold-start, Ablation Study, MLOps."
    )
    rk2.font.name = FONT
    rk2.font.size = Pt(10.5)

    # Start Section 1 cleanly on Page 2 (just like Team10_Final_Report.pdf!)
    doc.add_page_break()

    # =========================================================================
    # SECTION 1: GIỚI THIỆU
    # =========================================================================
    add_sec1(doc, "1  Giới Thiệu")
    add_p(
        doc,
        "Hệ thống Khuyến nghị (Recommender System) là một lĩnh vực trọng tâm của Học máy (Machine Learning), đóng vai trò cầu nối giúp người dùng khám phá nhanh các sản phẩm phù hợp giữa kho dữ liệu ngày càng lớn của thương mại điện tử và bán lẻ hiện đại. Trong đó, bài toán Khuyến nghị Giỏ hàng Tiếp theo (Next-Basket Recommendation — NBR) đặt ra yêu cầu dự đoán tập hợp nhiều sản phẩm mà khách hàng sẽ mua trong kỳ giao dịch kế tiếp dựa trên chuỗi giỏ hàng lịch sử theo thời gian.",
    )
    add_p(
        doc,
        "Đối với ngành hàng bán lẻ sản phẩm cho em bé (sữa bột, sữa nước, tã bỉm, khăn ướt, thực phẩm ăn dặm, bình sữa và đồ dùng chăm sóc trẻ nhỏ), bài toán NBR mang hai đặc trưng hành vi song hành rõ rệt. Thứ nhất là tính mua lặp lại theo chu kỳ tiêu hao (Periodic Repurchase): phụ huynh thường mua lặp lại đúng một thương hiệu sữa hoặc dòng tã quen thuộc theo nhịp định kỳ 15–30 ngày/lần (chiếm khoảng 27.5%–28.5% tổng lượt mua hàng tháng). Thứ hai là tính chuyển đổi theo vòng đời phát triển của trẻ (Exploration & Life-stage Transition): trẻ sơ sinh lớn lên rất nhanh nên giỏ hàng liên tục chuyển dịch sang sản phẩm mới (tăng kích cỡ tã từ S lên M/L, đổi số sữa công thức, chuyển sang giai đoạn ăn dặm).",
    )
    add_p(
        doc,
        "Tuy nhiên, việc xây dựng một hệ thống khuyến nghị thực tế trên tập dữ liệu giao dịch sản phẩm cho em bé quy mô lớn phải đối mặt đồng thời với ba thách thức kỹ thuật nghiêm trọng: (1) Quy mô dữ liệu lớn (38.49 triệu dòng giao dịch, 2.57 triệu khách hàng, 27,332 sản phẩm) khiến các phép toán ma trận dày dễ gây tràn bộ nhớ (~270 GB RAM); (2) Mất cân bằng nhãn cực nặng do mỗi khách hàng chỉ mua trung bình ~4.1 sản phẩm mỗi tháng trong 27,332 mã hàng (>98% nhãn âm ngay cả trong tập ứng viên); và (3) Tỷ lệ khách hàng mới hoàn toàn (User Cold-start) chiếm tới ~21% mỗi tháng khiến các thuật toán lọc cộng tác thuần túy không có lịch sử giao dịch để suy luận.",
    )
    add_p(
        doc,
        "Trong báo cáo này, chúng tôi trình bày thiết kế và đánh giá một Hệ thống Khuyến nghị Hai tầng (Two-Stage) kết hợp sức mạnh dự đoán giỏ hàng của mô hình M²-gp²t với đa nguồn ứng viên bổ trợ và bộ tái xếp hạng LightGBM LambdaRank. Trước tiên, Phần 2 tóm lược các công trình liên quan. Tiếp theo, Phần 3 trình bày chi tiết bộ dữ liệu sản phẩm cho em bé, quy trình tiền xử lý kiểm chứng 6 tiêu chí toàn vẹn và chiến lược phân chia theo thời gian. Hướng tiếp cận Hai tầng, công thức toán học và 44 đặc trưng được mô tả sâu ở Phần 4. Trong Phần 5, chúng tôi báo cáo kết quả thực nghiệm toàn diện 9 phương pháp, Ablation Study, phân tích đặc trưng, trường hợp thực tế, ứng dụng Demo Batch Serving và vòng đời MLOps. Cuối cùng, Phần 6 nêu kết luận và hướng phát triển tương lai.",
    )

    # =========================================================================
    # SECTION 2: CÔNG TRÌNH LIÊN QUAN
    # =========================================================================
    add_sec1(doc, "2  Công Trình Liên Quan")
    add_p(
        doc,
        "Các nghiên cứu về hệ thống khuyến nghị hiện đại cho bán lẻ được phân chia theo nhiều trường phái bổ trợ lẫn nhau:",
    )
    add_bullet(
        doc,
        "Lọc cộng tác (Collaborative Filtering — CF) [4, 6]:",
        "Khai thác tín hiệu tương tác lịch sử giữa người dùng và sản phẩm. Nhóm dựa trên bộ nhớ (Item-based CF) tính độ tương đồng Cosine giữa các sản phẩm thường xuất hiện chung trong giỏ hàng; nhóm dựa trên mô hình (Implicit ALS [4]) phân rã ma trận phản hồi ẩn với trọng số tin cậy c_{ui} = 1 + α·r_{ui} để học không gian đặc trưng ẩn của người dùng và sản phẩm, mạnh trong việc khám phá sản phẩm mới.",
    )
    add_bullet(
        doc,
        "Khuyến nghị Giỏ hàng Tiếp theo (Next-Basket Recommendation — NBR) [1, 7]:",
        "Khác với bài toán gợi ý đơn lẻ, NBR dự đoán đồng thời một tập hợp sản phẩm. Nghiên cứu nổi bật của Peng và cộng sự [1] đề xuất mô hình M²-gp²t (IEEE TKDE), chứng minh rằng trong bán lẻ thực tế, việc kết hợp trực tiếp tần suất mua lặp lại cá nhân (General Preference) với mạng mã hóa–giải mã học chuyển đổi giỏ hàng theo suy giảm thời gian (Transition Pattern) thông qua trọng số cá nhân hóa α_u vừa vượt trội về độ chính xác vừa nhẹ và dễ hội tụ hơn nhiều so với các mạng hồi quy RNN phức tạp.",
    )
    add_bullet(
        doc,
        "Kiến trúc Hai tầng (Two-Stage Architecture) & Học xếp hạng (Learning-to-Rank) [2, 3, 5]:",
        "Được phổ biến rộng rãi bởi Covington và cộng sự [5] (YouTube DNN), kiến trúc Hai tầng tách bài toán thành Tầng 1 lọc nhanh tập ứng viên giàu Recall từ nhiều nguồn độc lập, và Tầng 2 sử dụng mô hình cây tăng cường độ dốc LightGBM [2] với mục tiêu học xếp hạng LambdaRank [3] tối ưu trực tiếp thước đo NDCG@K trên từng nhóm người dùng. Cách tiếp cận này cho phép tích hợp linh hoạt cả tín hiệu lọc cộng tác lẫn đặc trưng chu kỳ, nhân khẩu học và ngữ cảnh bán lẻ.",
    )
    add_bullet(
        doc,
        "Vận hành học máy (MLOps) cho hệ khuyến nghị [8]:",
        "Sculley và cộng sự [8] chỉ ra rằng mô hình học máy trong thực tế sẽ suy giảm hiệu năng do trôi dữ liệu (Data Drift) theo mùa vụ và vòng đời khách hàng nếu thiếu cơ chế giám sát tự động, kiểm duyệt phiên bản (Champion vs Challenger) và khả năng khôi phục (Rollback).",
    )

    # =========================================================================
    # SECTION 3: BỘ DỮ LIỆU
    # =========================================================================
    add_sec1(doc, "3  Bộ Dữ Liệu")

    add_sec2(doc, "3.1  Mô Tả Bộ Dữ Liệu")
    add_p(
        doc,
        "Bộ dữ liệu thực nghiệm ghi nhận toàn bộ lịch sử mua sắm thực tế tại một hệ thống bán lẻ sản phẩm cho em bé tại Việt Nam trong giai đoạn 13 tháng (từ 01/01/2024 đến 30/01/2025), kèm tập nhãn kiểm tra độc lập của tháng 02/2025 (final_groundtruth.pkl). Nguồn dữ liệu gốc gồm 72 tệp Parquet giao dịch năm 2024, tệp giao dịch tháng 01/2025 (3,298,252 dòng), bảng danh mục 27,332 sản phẩm và bảng hồ sơ 4,573,964 tài khoản khách hàng (trong đó có 2,569,978 khách hàng phát sinh giao dịch trong giai đoạn 13 tháng và 644,970 khách hàng phát sinh giao dịch ở tháng kiểm tra 02/2025). Chi tiết các thuộc tính cốt lõi được tổng hợp trong Bảng 1.",
    )
    add_paper_table(
        doc,
        1,
        "Thông tin chi tiết các bảng và thuộc tính cốt lõi sau khi làm sạch.",
        ["Bảng dữ liệu", "Quy mô", "Thuộc tính chính", "Kiểu dữ liệu & Ý nghĩa"],
        [
            ["purchases_clean", "38,492,976 dòng\n(14.99M giỏ)", "customer_id, item_idx, date_key, timestamp, quantity, price, discount, channel, location", "Lịch sử giao dịch đã gom theo (khách, ngày, sản phẩm); price/discount dạng float32."],
            ["items_clean", "27,332 SP", "item_id, item_idx, price, category_l1/2/3_id, brand, age_group, gender_target, sale_status", "item_id giữ nguyên dạng chuỗi (bảo toàn số 0 đầu); đầy đủ phân cấp danh mục và độ tuổi bé."],
            ["users_clean", "4,573,964 KH", "customer_id, gender, province, region, membership, install_app, location", "Hồ sơ nhân khẩu học sạch 100% (0% giá trị thiếu), chuẩn hóa Unicode NFC."],
            ["final_groundtruth", "644,970 KH", "customer_id, item_id (danh sách SP mua thật)", "Tập đáp án độc lập tháng 02/2025 (509,735 khách Warm; 135,235 khách Cold)."],
        ],
        col_widths_cm=[2.8, 2.5, 4.9, 5.4],
        font_size=9.2,
    )

    add_sec2(doc, "3.2  Tiền Xử Lý Dữ Liệu")
    add_p(
        doc,
        "Quá trình khám phá dữ liệu (EDA) đã phát hiện nhiều đặc thù quan trọng của dữ liệu bán lẻ thực tế. Chúng tôi xây dựng pipeline tiền xử lý 5 bước tự động trong src/data_cleaning.py nhằm khắc phục triệt để các rủi ro sai lệch dữ liệu:",
    )
    add_bullet(doc, "Xác minh mốc thời gian tập Ground Truth:", "Đối chiếu trực tiếp giao dịch tháng 01/2025 với final_groundtruth.pkl cho thấy tỷ lệ trùng khách hàng chỉ đạt 52.64% và trùng cặp (khách, sản phẩm) chỉ đạt 13.92%, chứng minh final_groundtruth.pkl là dữ liệu tháng 02/2025. Việc nối bổ sung tháng 01/2025 vào lịch sử đầu vào giúp giảm tỷ lệ Cold-start của tập Test từ 24.76% xuống 20.97% và tăng tỷ lệ mua lặp lại từ 22.57% lên 27.54%.")
    add_bullet(doc, "Bảo toàn số '0' ở đầu mã sản phẩm (item_id):", "Phát hiện 9,846 / 27,332 sản phẩm (~36%) có mã bắt đầu bằng chữ số '0'. Hệ thống lưu item_id dạng chuỗi và tạo ánh xạ liên tiếp sang item_idx ∈ [0, 27331] (int32) trong id_mappings.pkl giúp tra mảng O(1) mà không mất thông tin gốc.")
    add_bullet(doc, "Quyết định giữ lại sản phẩm có sale_status = 0:", "Kiểm tra trên tập nhãn thật cho thấy ~16.5% lượt mua thực tế rơi vào các mã sản phẩm có sale_status = 0. Việc loại bỏ chúng sẽ làm mất đáng kể nhãn dương nên hệ thống giữ nguyên cột này như một đặc trưng đầu vào.")
    add_bullet(doc, "Gom giỏ hàng theo ngày & Chuẩn hóa kiểu dữ liệu:", "Đọc tuần tự từng chunk để tránh tràn RAM, loại bỏ cột user_id (chuỗi hash 64 ký tự dư thừa ánh xạ 1–1 với customer_id), chuyển toàn bộ cột decimal.Decimal sang float32, chuẩn hóa dấu tiếng Việt Unicode NFC ở cột region và gom các giao dịch cùng (customer_id, date_key, item_idx) tạo thành 14,994,643 giỏ hàng sạch.")
    add_p(
        doc,
        "Toàn bộ dữ liệu sau làm sạch đều vượt qua 6/6 bài kiểm tra toàn vẹn tự động (Sanity Checks) được tóm tắt tại Bảng 2.",
    )
    add_paper_table(
        doc,
        2,
        "Kết quả 6 bài kiểm tra toàn vẹn dữ liệu (Sanity Checks) sau bước tiền xử lý.",
        ["STT", "Tiêu chí kiểm tra", "Trạng thái", "Kết quả ghi nhận"],
        [
            ["1", "no_decimal_columns", "PASS", "0 cột Decimal còn tồn tại ở cả 3 bảng dữ liệu."],
            ["2", "no_duplicate_daily_purchase", "PASS", "0 dòng trùng lặp khóa (customer_id, item_idx, date_key)."],
            ["3", "item_id_string_roundtrip_ok", "PASS", "Khớp 100% vòng lặp ánh xạ cho 9,846 mã SP có số '0' ở đầu."],
            ["4", "valid_quantity_and_date_key", "PASS", "100% quantity > 0 và date_key thuộc [20240101, 20250130]."],
            ["5", "unique_master_primary_keys", "PASS", "100% khóa chính duy nhất; 100% giao dịch khớp bảng sản phẩm."],
            ["6", "groundtruth_checked", "PASS", "644,970 KH kiểm tra (79.03% Warm; 20.97% Cold-start)."],
        ],
        col_widths_cm=[1.1, 4.9, 1.9, 7.7],
        font_size=9.2,
    )

    add_sec2(doc, "3.3  Phân Chia Tập Dữ Liệu Theo Thời Gian")
    add_p(
        doc,
        "Khác với cách chia ngẫu nhiên (random split) dễ gây rò rỉ thông tin tương lai trong dữ liệu bán lẻ, chúng tôi áp dụng chiến lược phân chia nghiêm ngặt theo trục thời gian (Temporal Split) gồm 3 tập Train, Validation và Test (Hình 1 và Bảng 3). Mọi mô hình Tầng 1 và toàn bộ 44 đặc trưng Tầng 2 cho mỗi tập chỉ được phép tính toán trên dữ liệu có date_key ≤ ngày cắt.",
    )
    add_paper_figure(doc, figs["split"], 1, "Sơ đồ phân chia 3 tập dữ liệu Train, Validation và Test theo trình tự thời gian.", width_cm=15.0)
    add_paper_table(
        doc,
        3,
        "Thống kê chi tiết 3 tập dữ liệu thực nghiệm theo thời gian.",
        ["Tập dữ liệu", "Lịch sử đầu vào", "Tháng nhãn", "Dòng lịch sử", "KH mục tiêu", "Cold-start", "Repeat Rate", "TB món/KH"],
        [
            ["Train", "01/2024 – 11/2024", "T12/2024", "32,241,214", "628,069", "20.45%", "28.19%", "4.275"],
            ["Validation", "01/2024 – 12/2024", "T01/2025", "35,246,125", "650,348", "19.63%", "28.49%", "4.493"],
            ["Test (Final)", "01/2024 – 01/2025", "T02/2025", "38,492,976", "644,970", "20.97%", "27.54%", "4.133"],
        ],
        col_widths_cm=[2.1, 2.7, 1.8, 2.2, 1.9, 1.7, 1.7, 1.5],
        highlight_last=True,
        font_size=9.0,
    )

    # =========================================================================
    # SECTION 4: HƯỚNG TIẾP CẬN
    # =========================================================================
    add_sec1(doc, "4  Hướng Tiếp Cận")

    add_sec2(doc, "4.1  Kiến Trúc Tổng Thể Hệ Thống Hai Tầng")
    add_p(
        doc,
        "Với 644,970 khách hàng và 27,332 sản phẩm, không gian cặp (user, item) lên tới ~17.6 tỷ cặp. Để vừa đảm bảo khả năng mở rộng vừa đạt độ chính xác cao, chúng tôi xây dựng kiến trúc Hai tầng (Two-Stage Architecture) theo hai phiên bản độc lập: Baseline v1 (2 nguồn Stage 1 + 19 đặc trưng + LightGBM Binary, giữ nguyên để đối chiếu) và phiên bản nâng cấp v2 FULL (4 nguồn Stage 1 + 44 đặc trưng + LightGBM LambdaRank, kết hợp Offline Batch Serving và vòng đời MLOps) như minh họa ở Hình 2.",
    )
    add_paper_figure(doc, figs["arch"], 2, "Kiến trúc tổng thể hệ thống khuyến nghị Hai tầng v2 kết hợp Batch Serving và vòng đời MLOps.", width_cm=15.4)

    add_sec2(doc, "4.2  Tầng 1: Mô Hình M²-gp²t và Đa Nguồn Ứng Viên")
    add_sec3(doc, "4.2.1  Cơ chế toán học của mô hình trụ cột M²-gp²t")
    add_p(
        doc,
        "Trụ cột của Tầng 1 là mô hình M²-gp²t [1], tính điểm dự đoán r̂_{u,i} cho cặp (khách hàng u, sản phẩm i) bằng tổ hợp tuyến tính có trọng số cá nhân hóa α_u giữa sở thích mua lặp lại dài hạn P_UGP và xu hướng chuyển đổi giỏ hàng S_TPI:",
    )
    add_paper_equation(doc, CHARTS_DIR / "formula_m2.png", 1, width_cm=10.8)
    add_p(
        doc,
        "Trong đó thành phần sở thích lặp lại P_UGP(u, i) đo tần suất xuất hiện của sản phẩm i trong T_u − 1 giỏ hàng lịch sử của khách hàng u (Công thức 2), không cần tham số học và đặc biệt nhạy với các mặt hàng tiêu hao định kỳ như sữa và tã quen thuộc:",
    )
    add_paper_equation(doc, CHARTS_DIR / "formula_ugp.png", 2, width_cm=6.8)
    add_p(
        doc,
        "Thành phần chuyển đổi giỏ hàng S_TPI(u, i) sử dụng mạng mã hóa–giải mã ed-Trans (Công thức 3): tổng hợp các giỏ hàng nhị phân b_{u,t} với hệ số suy giảm thời gian γ = 0.7 (ưu tiên giỏ hàng gần hiện tại), chiếu qua lớp ẩn kích thước d = 64 với hàm kích hoạt ReLU và giải mã bằng Softmax trên 27,332 sản phẩm:",
    )
    add_paper_equation(doc, CHARTS_DIR / "formula_tpi.png", 3, width_cm=11.4)
    add_p(
        doc,
        "Trọng số cá nhân α_u ∈ (0, 1) (Công thức 4) được học riêng từ vector đặc trưng lịch sử f_u (số lượng giỏ hàng và độ đa dạng sản phẩm đã mua), giúp tự động điều chỉnh tỷ lệ giữa mua lặp lại (α_u lớn, ~0.85) và khám phá sản phẩm mới (α_u nhỏ, ~0.45):",
    )
    add_paper_equation(doc, CHARTS_DIR / "formula_alpha.png", 4, width_cm=7.8)
    add_p(
        doc,
        "Khi huấn luyện, với mỗi khách hàng có từ 2 giỏ hàng trở lên, giỏ cuối cùng được dùng làm nhãn mục tiêu và toàn bộ các giỏ trước đó làm đầu vào, tối ưu hàm mất mát Cross-Entropy kèm điều chuẩn L2 (λ = 10⁻⁴) bằng thuật toán Adagrad (lr = 0.05) với Early Stopping. Để khắc phục nút thắt truyền ~388 GB số 0 mỗi epoch khi bung ma trận dày (.toarray()), chúng tôi tối ưu cài đặt bằng phép toán thưa trực tiếp trên GPU (F.embedding_bag và index_put_ trên định dạng CSR), giúp giảm thời gian huấn luyện từ 162.7s xuống chỉ còn 21.6s/epoch trên GPU T4 (tăng tốc 7.5 lần) với sai số số học nhỏ hơn 10⁻⁸.",
    )

    add_sec3(doc, "4.2.2  Mở rộng phễu lọc 4 nguồn bổ trợ")
    add_p(
        doc,
        "M²-gp²t đạt hiệu quả rất cao đối với khách hàng cũ nhưng bị giới hạn với sản phẩm mới ít chuyển đổi và khách hàng Cold-start. Do đó, Stage 1 v2 hợp nhất 4 nguồn ứng viên có nhiệm vụ không trùng lặp (trung bình ~107 ứng viên/khách):",
    )
    add_bullet(doc, "M²-gp²t (Top-80 cho Warm):", "Trụ cột nắm bắt đồng thời mua lặp lại và chuyển đổi giỏ hàng theo thời gian.")
    add_bullet(doc, "Implicit ALS (Top-30 cho Warm, d=64, α=20, 15 iters):", "Phân rã ma trận phản hồi ẩn giúp phát hiện các sản phẩm mới dựa trên nhóm phụ huynh có hành vi tương đồng.")
    add_bullet(doc, "Item-CF 180 ngày (Top-30 cho Warm, Top-50 láng giềng):", "Tương đồng Cosine đồng xuất hiện trong giỏ hàng 6 tháng gần nhất (trích Top-K trực tiếp trên ma trận thưa CSR), bắt các cặp mua kèm như tã + khăn ướt, sữa + bình sữa.")
    add_bullet(doc, "Global & Local Popularity 30 ngày:", "Với khách Warm bổ sung Top-30 toàn quốc; với khách Cold-start kết hợp Top-50 toàn quốc và Top-50 bán chạy tại đúng cửa hàng (location) hoặc tỉnh thành (province) của khách nhằm phản ánh sự khác biệt thị hiếu vùng miền.")

    add_sec2(doc, "4.3  Tầng 2: Kỹ Thuật 44 Đặc Trưng và Học Xếp Hạng LightGBM")
    add_p(
        doc,
        "Từ tập ứng viên ~107 sản phẩm/khách của Tầng 1, chúng tôi xây dựng bộ 44 đặc trưng chuyên biệt (nâng từ 19 đặc trưng ở Baseline v1) thuộc 5 nhóm (Bảng 4). Toàn bộ 11 biến phân loại (brand, category_l1/2/3, province, region, gender, membership, install_app, age_group, gender_target) được mã hóa nhất quán sang int16 và truyền trực tiếp vào tham số categorical_feature của LightGBM giúp gom nhóm tối ưu mà không cần One-Hot Encoding.",
    )
    add_paper_table(
        doc,
        4,
        "Chi tiết 5 nhóm với 44 đặc trưng đầu vào cho Tầng 2 (tính chặt chẽ với date_key ≤ cutoff_date).",
        ["Nhóm đặc trưng", "SL", "Các đặc trưng thành phần", "Ý nghĩa đối với bài toán sản phẩm em bé"],
        [
            ["1. Tín hiệu Stage 1", "12", "m2_r_hat, m2_p_ugp, m2_s_tpi, m2_alpha, m2_rank, als_score/rank, itemcf_score/rank, pop_rank_30d, loc_pop_rank_30d, num_sources", "Tổng hợp điểm/hạng từ 4 nguồn và mức đồng thuận đa nguồn (num_sources)."],
            ["2. User×Item & Chu kỳ", "5", "ui_buy_count, ui_days_since_last, ui_in_last_basket, ui_avg_interval, ui_recency_over_interval", "Nắm bắt nhịp tiêu thụ tã, sữa định kỳ và phát hiện sản phẩm sắp đến hạn mua lại."],
            ["3. Brand & Category", "6", "ub_buy_count/days, uc2_buy_count/days, uc3_buy_count/days", "Gợi ý chính xác sản phẩm MỚI (ui_buy_count = 0) nhưng cùng hãng/nhóm hàng quen."],
            ["4. Hồ sơ & Nhân khẩu", "10", "user_total_baskets/items, user_recency_days, user_avg_price, price_ratio + 5 cột (gender, province, region, membership, install_app)", "Đo sức chi tiêu, độ vừa túi tiền và giải quyết Cold-start bằng 5 cột 0% thiếu dữ liệu."],
            ["5. Sản phẩm & Xu hướng", "11", "item_price, category_l1/2/3, brand, age_group, gender_target, sale_status, item_pop_7d/30d, item_trend_7d_vs_30d", "Phân khúc độ tuổi bé, tình trạng bán và tốc độ tăng trưởng độ hot 7 ngày gần nhất."],
        ],
        col_widths_cm=[3.0, 0.9, 6.2, 5.5],
        font_size=8.8,
    )
    add_p(
        doc,
        "Để xử lý mất cân bằng nhãn (>98% âm) và giới hạn RAM trên 70 triệu dòng ứng viên, chúng tôi áp dụng: (1) Negative Downsampling tỷ lệ 10:1 chỉ trên tập Train (giữ 100% nhãn dương, giữ 100% toàn tập Validation và Test khi đánh giá); (2) Ép kiểu tối thiểu float32 / int16 / int8 kết hợp loại bỏ hoàn toàn pd.merge() trên bảng 70 triệu dòng bằng tra mảng trực tiếp theo item_idx và tìm kiếm nhị phân np.searchsorted trên khóa int64, giúp toàn bộ bảng 70.17 triệu dòng × 44 cột chỉ tiêu tốn 9.37 GB RAM; (3) So sánh trực tiếp hai thuật toán LightGBM Binary (tối ưu Log-Loss từng dòng) và LightGBM LambdaRank (gom nhóm theo từng user, tối ưu trực tiếp NDCG@10); và (4) Final Retrain trên dữ liệu gộp Train + Validation (22.82 triệu dòng, 933,587 truy vấn user-tháng tách biệt) với số cây tối ưu đã chọn trên Validation (n_estimators = 675) trước khi chấm điểm 1 lần cuối trên tập Test.",
    )

    add_sec2(doc, "4.4  Độ Đo Đánh Giá")
    add_p(
        doc,
        "Do tính thưa thớt và mất cân bằng nặng (chỉ ~4.1 món mua thật trên 27,332 sản phẩm), thước đo Accuracy không phản ánh đúng chất lượng khuyến nghị. Chúng tôi đánh giá offline quan tâm thứ tự xếp hạng trên 100% người dùng ở cả ba phân khúc ALL, WARM và COLD thông qua Recall@K, Precision@K, NDCG@K và MAP@K (với K ∈ {10, 12}, G_u là tập sản phẩm mua thật của khách hàng u và Top_K(u) = (i_1, ..., i_K) là danh sách gợi ý):",
    )
    add_paper_equation(doc, figs["eq_recall"], 5, width_cm=11.6)
    add_paper_equation(doc, figs["eq_ndcg"], 6, width_cm=12.0)
    add_paper_equation(doc, figs["eq_map"], 7, width_cm=11.2)
    add_p(
        doc,
        "Lưu ý rằng với số lượng món mua trung bình ~4.1 món/tháng, Recall@10 và NDCG@10 có trần lý thuyết là 1.0 (100%), trong khi Precision@10 bị chặn tự nhiên ở khoảng ~0.41 ngay cả với một mô hình dự đoán hoàn hảo.",
    )

    # =========================================================================
    # SECTION 5: THỰC NGHIỆM VÀ PHÂN TÍCH KẾT QUẢ
    # =========================================================================
    add_sec1(doc, "5  Thực Nghiệm và Phân Tích Kết Quả")

    add_sec2(doc, "5.1  Môi Trường Thực Nghiệm và Cấu Hình")
    add_p(
        doc,
        "Thực nghiệm được thực hiện trên Google Colab High-RAM (GPU Tesla T4 15 GB cho PyTorch M²-gp²t và CPU High-RAM 51 GB cho ALS, Item-CF, tạo đặc trưng và LightGBM). Siêu tham số chính: M² (d=64, γ=0.7, lr=0.05, 15 epochs); ALS (64 chiều, 15 vòng lặp, α=20); Item-CF (180 ngày, 50 láng giềng); LightGBM LambdaRank (learning_rate=0.06, num_leaves=63, min_child_samples=100, subsample=0.8, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, n_estimators=675).",
    )

    add_sec2(doc, "5.2  Hiệu Quả Phễu Lọc Tầng 1 (Stage 1 v1 vs v2)")
    add_p(
        doc,
        "Bảng 5 và Hình 3 cho thấy việc mở rộng Tầng 1 từ 2 nguồn (v1) lên 4 nguồn (v2) nâng trần Pool Recall rõ rệt ở cả tập Validation (+5.63%) lẫn tập Test (+5.97%, từ 42.35% lên 48.32%). Phân tích đóng góp độc quyền (Exclusive Hits) trên tập Validation xác nhận cả 4 nguồn đều mang lại giá trị riêng biệt: M² Top-80 (395,216 lượt trúng độc quyền), Item-CF Top-30 (40,624), Global Pop (39,188), ALS Top-30 (32,747) và Local Pop (10,001), đạt độ phủ danh mục 69.3%.",
    )
    add_paper_table(
        doc,
        5,
        "So sánh hiệu quả phễu lọc ứng viên Stage 1 v1 (2 nguồn) và Stage 1 v2 (4 nguồn).",
        ["Tập dữ liệu", "Phiên bản", "Pool Recall (ALL)", "Pool Recall (WARM)", "Pool Recall (COLD)", "Avg Cands"],
        [
            ["VAL (650,348 KH)", "Stage 1 v1 (2 nguồn)", "0.4361", "0.5140", "0.1170", "76.9"],
            ["VAL (650,348 KH)", "Stage 1 v2 (4 nguồn)", "0.4924 (+0.0563)", "0.5765 (+0.0625)", "0.1480 (+0.0310)", "107.9"],
            ["TEST (644,970 KH)", "Stage 1 v1 (2 nguồn)", "0.4235", "0.5114", "0.0923", "76.6"],
            ["TEST (644,970 KH)", "Stage 1 v2 (4 nguồn)", "0.4832 (+0.0597)", "0.5767 (+0.0653)", "0.1309 (+0.0386)", "107.1"],
        ],
        col_widths_cm=[3.2, 3.4, 2.5, 2.5, 2.5, 1.5],
        highlight_last=True,
        font_size=9.2,
    )
    add_paper_figure(doc, CHARTS_DIR / "chart_stage1.png", 3, "So sánh trần Pool Recall giữa Stage 1 v1 và Stage 1 v2 trên tập Test (T02/2025).", width_cm=11.5)

    add_sec2(doc, "5.3  So Sánh Tầng 2 Trên Tập Validation (Binary vs LambdaRank)")
    add_p(
        doc,
        "Trên 100% tập Validation (650,348 khách hàng, 70.17 triệu dòng ứng viên — Bảng 6), cả hai mô hình LightGBM v2 (44 đặc trưng) đều vượt mốc 30% Recall@10 và vượt xa Baseline v1 (0.2924). Trong đó, LambdaRank đạt Recall@10 cao nhất (0.3049), Recall@12 cao nhất (0.3189), mạnh nhất ở phân khúc Cold-start (0.0534, +15.5% so với v1) và huấn luyện nhanh gấp 3.4 lần so với Binary (15.3 phút với 675 cây so với 52.4 phút với 1,083 cây). Vì vậy LambdaRank được lựa chọn cho bước Final Retrain trên tập Test.",
    )
    add_paper_table(
        doc,
        6,
        "Kết quả đối chiếu trên 100% tập Validation (650,348 khách hàng — T01/2025).",
        ["Mô hình (Validation)", "ALL R@10", "ALL NDCG@10", "ALL MAP@10", "WARM R@10", "COLD R@10", "Thời gian fit"],
        [
            ["Pop 30d (Baseline 0)", "0.0519", "0.0437", "0.0222", "0.0576", "0.0287", "—"],
            ["POEP (Baseline 0.5)", "0.2384", "0.2193", "0.1593", "0.2903", "0.0287", "—"],
            ["M²-gp²t (Bài báo gốc)", "0.2739", "0.2564", "0.1899", "0.3324", "0.0287", "5.5 phút (T4)"],
            ["LightGBM v1 (19 feat, Binary)", "0.2924", "0.2859", "0.2179", "0.3526", "0.0462", "36.1 phút"],
            ["LightGBM v2 — Binary (44 feat)", "0.3046", "0.2954", "0.2257", "0.3661", "0.0526", "52.4 phút"],
            ["LightGBM v2 — LambdaRank (44 feat)", "0.3049", "0.2949", "0.2250", "0.3664", "0.0534", "15.3 phút"],
        ],
        col_widths_cm=[4.9, 1.7, 1.9, 1.8, 1.7, 1.7, 1.9],
        highlight_last=True,
        font_size=9.0,
    )

    add_sec2(doc, "5.4  Kết Quả Đối Chiếu 9 Phương Pháp Trên 100% Tập Test")
    add_p(
        doc,
        "Bảng 7 và Hình 4 báo cáo kết quả chấm điểm độc lập duy nhất 1 lần của 9 phương pháp trên toàn bộ 644,970 khách hàng thật tháng 02/2025. Hệ thống đề xuất Two-Stage v2 FULL đứng đầu tuyệt đối ở mọi chỉ số: Recall@10 = 29.63% (Recall@12 = 30.99%), Precision@10 = 9.82%, NDCG@10 = 28.10% và MAP@10 = 21.45%. Trên nhóm khách hàng cũ (Warm, 509,735 người), mô hình đoán trúng 36.17% giỏ hàng (Recall@12 = 37.73%) — tương đương hơn 1/3 giỏ hàng thật với trung bình ~1.20 món mua thật trong Top-10 giữa 27,332 sản phẩm. Trên nhóm khách hàng mới (Cold-start, 135,235 người), mô hình đạt 4.96%, tăng +66.7% so với Baseline v1 (2.98%) và +54.2% so với Popularity 30 ngày (3.22%).",
    )
    add_paper_table(
        doc,
        7,
        "Bảng đối chiếu toàn diện 9 phương pháp trên 100% tập Test (644,970 khách hàng — T02/2025).",
        ["Phương pháp", "ALL R@10", "ALL P@10", "ALL NDCG@10", "ALL MAP@10", "WARM R@10", "COLD R@10"],
        [
            ["1. Pop 30d (Baseline 0 — 1 tầng)", "0.0508", "0.0231", "0.0468", "0.0250", "0.0557", "0.0322"],
            ["2. Item-CF 180d (1 tầng)", "0.0734", "0.0334", "0.0618", "0.0360", "0.0843", "0.0322"],
            ["3. ALS (1 tầng)", "0.1718", "0.0481", "0.1236", "0.0805", "0.2088", "0.0322"],
            ["4. POEP (Baseline 0.5 — 1 tầng)", "0.2285", "0.0735", "0.2046", "0.1485", "0.2805", "0.0322"],
            ["5. Chỉ LightGBM — Không có M²", "0.2533", "0.0827", "0.2429", "0.1842", "0.3075", "0.0490"],
            ["6. M²-gp²t (Bài báo gốc — Chỉ M²)", "0.2656", "0.0861", "0.2439", "0.1812", "0.3275", "0.0322"],
            ["7. Two-Stage v1 (Baseline 19 feat)", "0.2829", "0.0949", "0.2715", "0.2073", "0.3501", "0.0298"],
            ["8. Two-Stage v2 — Bỏ 5 đặc trưng M²", "0.2938", "0.0972", "0.2790", "0.2131", "0.3588", "0.0490"],
            ["9. Two-Stage v2 FULL (44 feat, LambdaRank)", "0.2963", "0.0982", "0.2810", "0.2145", "0.3617", "0.0496"],
        ],
        col_widths_cm=[5.5, 1.65, 1.65, 1.85, 1.65, 1.65, 1.65],
        highlight_last=True,
        font_size=8.8,
    )
    add_paper_figure(doc, CHARTS_DIR / "chart_9methods.png", 4, "So sánh Recall@10 và NDCG@10 của 9 phương pháp trên 100% tập Test (644,970 khách hàng).", width_cm=14.4)

    add_sec2(doc, "5.5  Nghiên Cứu Cắt Bỏ (Ablation Study) và Độ Quan Trọng Đặc Trưng")
    add_p(
        doc,
        "Để định lượng đóng góp thực sự của sự kết hợp M² và kiến trúc Hai tầng, Bảng 8 và Hình 5 đối chiếu mức cải thiện của mô hình đầy đủ so với các cấu hình cắt bỏ từng thành phần:",
    )
    add_paper_table(
        doc,
        8,
        "Mức cải thiện (+Δ và +%) của Two-Stage v2 FULL so với các cấu hình đối chứng trên tập Test (nhóm ALL).",
        ["Phép so sánh Ablation", "Δ Recall@10", "Δ Precision@10", "Δ NDCG@10", "Δ MAP@10"],
        [
            ["Full v2 vs Chỉ M²-gp²t (Bài báo gốc)", "+0.0307 (+11.56%)", "+0.0121 (+14.12%)", "+0.0371 (+15.21%)", "+0.0333 (+18.35%)"],
            ["Full v2 vs Chỉ LightGBM (Không có M²)", "+0.0429 (+16.95%)", "+0.0155 (+18.73%)", "+0.0380 (+15.66%)", "+0.0303 (+16.48%)"],
            ["Full v2 vs LGBM bỏ 5 đặc trưng M²", "+0.0024 (+0.82%)", "+0.0010 (+0.99%)", "+0.0020 (+0.70%)", "+0.0014 (+0.66%)"],
            ["Full v2 vs Baseline v1 Two-Stage", "+0.0133 (+4.72%)", "+0.0033 (+3.50%)", "+0.0095 (+3.48%)", "+0.0072 (+3.47%)"],
        ],
        col_widths_cm=[5.4, 2.55, 2.55, 2.55, 2.55],
        font_size=9.0,
    )
    add_paper_figure(doc, CHARTS_DIR / "chart_ablation.png", 5, "Kết quả Ablation Study theo 3 phân khúc ALL, WARM và COLD trên 100% tập Test.", width_cm=15.0)
    add_p(
        doc,
        "Kết quả khẳng định hai thành phần cộng hưởng chặt chẽ: thiếu M² khiến LightGBM tụt mạnh (-16.95% R@10), trong khi chỉ dùng M² một tầng lại thua hệ thống Hai tầng -11.56% R@10 và -15.21% NDCG@10. Đồng thời, phân tích độ quan trọng đặc trưng (Hình 6 và Bảng 9) cho thấy 5 đặc trưng từ M² đóng góp trực tiếp 59.36% tổng Gain của LightGBM LambdaRank cuối cùng, kết hợp với đặc trưng chu kỳ mua lặp lại (ui_days_since_last: 10.30%), thương hiệu/danh mục (brand_code: 3.82%, category_l3_id: 3.40%) và xu hướng 7 ngày (item_pop_7d: 2.06%).",
    )
    add_paper_figure(doc, CHARTS_DIR / "chart_fi.png", 6, "Top-10 đặc trưng có tỷ lệ đóng góp Gain (%) cao nhất trong mô hình Final LambdaRank.", width_cm=11.8)
    add_paper_table(
        doc,
        9,
        "Giải thích chi tiết 5 đặc trưng đóng góp cao nhất (~69.1% tổng Gain).",
        ["Hạng", "Đặc trưng", "Gain (%)", "Vai trò quyết định thứ hạng"],
        [
            ["1", "m2_r_hat", "33.48%", "Điểm dự đoán tổng hợp của M²-gp²t — tín hiệu định hướng mạnh nhất."],
            ["2", "m2_p_ugp", "14.48%", "Tần suất mua lặp lại cá nhân — nắm bắt nhóm sản phẩm tã, sữa quen thuộc."],
            ["3", "ui_days_since_last", "10.30%", "Số ngày từ lần mua cuối — nhận diện chính xác thời điểm sắp hết hàng theo chu kỳ."],
            ["4", "m2_rank", "6.23%", "Thứ hạng sản phẩm do M² xếp trong danh sách ứng viên của từng khách hàng."],
            ["5", "m2_s_tpi", "4.61%", "Điểm chuyển đổi giỏ hàng — nắm bắt nhu cầu chuyển dịch sang sản phẩm mới."],
        ],
        col_widths_cm=[1.2, 3.5, 1.9, 9.0],
        font_size=9.2,
    )

    add_sec2(doc, "5.6  Phân Tích Trường Hợp Thực Tế (Case Studies)")
    add_bullet(doc, "Khách hàng #847735 (Đoán trúng 4/10 món MỚI chưa từng mua):", "Cả 4 sản phẩm trúng trong Top-10 đều có ui_buy_count = 0. Riêng sản phẩm item_idx=25982 bị mô hình LightGBM không có M² đẩy xuống hạng #17 (rớt khỏi Top-10), nhưng nhờ M² chấm hạng #1 nên hệ thống Full v2 đã kéo lên hạng #3 và đoán trúng chính xác.")
    add_bullet(doc, "Khách hàng #368770 (Cứu các sản phẩm định kỳ bị tụt hạng):", "Đoán trúng 3/10 món thật; trong đó món item_idx=10074 (mua 11 lần) bị bản không M² xếp tận #9 còn món item_idx=25992 rớt ra #11. Hệ thống Full v2 kéo lên #2 và #8 giúp trúng cả hai.")
    add_bullet(doc, "Khách hàng #497987 (Xếp hạng đầu bảng sắc bén):", "Trúng 3/10 món ngay ở các vị trí #1, #3 và #4, minh chứng hiệu quả tối ưu NDCG@10 của LambdaRank.")

    add_sec2(doc, "5.7  Ứng Dụng Demo Offline Batch Serving và Vòng Đời MLOps")
    add_p(
        doc,
        "Nhằm chứng minh tính khả thi khi vận hành trên máy trạm cấu hình thấp, chúng tôi hiện thực hóa kiến trúc Offline Batch Pre-computation (src/export_demo_bundle.py & demo/app.py): đóng gói 5,050 khách hàng thật (3,705 Warm; 1,345 Cold) cùng Top-10 gợi ý chấm sẵn, nhãn giải thích tiếng Việt và đáp án thật T02/2025 vào duy nhất 1 tệp SQLite đánh chỉ mục (14.5 MB). Ứng dụng Streamlit chỉ thực hiện truy vấn chỉ mục (< 10ms, 0% tải GPU/PyTorch trên máy khách), hiển thị 2 bảng đối chiếu trực quan (tô Xanh lá dòng khớp, Đỏ dòng không khớp) kèm nút chọn ngẫu nhiên.",
    )
    add_p(
        doc,
        "Đồng thời, chúng tôi cài đặt vòng đời tự cải tiến MLOps gọn nhẹ trong src/mlops_lifecycle.py (quản lý trạng thái bằng registry.json và tích hợp kiểm chứng tương tác ngay tại Tab 3 của ứng dụng Demo), gồm 4 cơ chế cốt lõi tại Bảng 10.",
    )
    add_paper_table(
        doc,
        10,
        "Các thành phần vòng đời MLOps đã cài đặt và kiểm chứng trong src/mlops_lifecycle.py.",
        ["Thành phần / Hàm", "Cơ chế hoạt động", "Kết quả kiểm chứng"],
        [
            ["check_drift()", "Giám sát độ lệch Cold-start (> +5%) và mức tụt Recall@10 (> 3%).", "Tự kích hoạt cờ retrain_triggered = True kèm cảnh báo."],
            ["evaluate_gate()", "Cổng duyệt Champion vs Challenger trên NDCG@10 & Recall@10.", "Tự PROMOTE v2.0 thay v1.0; tự REJECT bản lỗi v2.1-bad."],
            ["register_candidate_model()", "Lưu lịch sử phiên bản, metrics và trạng thái vào registry.json.", "Đảm bảo truy vết đầy đủ và bảo vệ chất lượng Production."],
            ["rollback_champion()", "Khôi phục tức thì phiên bản Champion đã lưu kho (ARCHIVED).", "Chuyển về v1.0-lgbm-binary chỉ trong 1 lệnh duy nhất."],
        ],
        col_widths_cm=[4.2, 6.1, 5.3],
        font_size=9.2,
    )

    # =========================================================================
    # SECTION 6: KẾT LUẬN
    # =========================================================================
    add_sec1(doc, "6  Kết Luận")
    add_p(
        doc,
        "Trong báo cáo này, chúng tôi đã xây dựng và đánh giá trọn vẹn một Hệ thống Khuyến nghị Giỏ hàng Tiếp theo theo kiến trúc Hai tầng cho dữ liệu bán lẻ sản phẩm cho em bé quy mô lớn (38.49 triệu giao dịch sạch, 2.57 triệu khách hàng, 27,332 sản phẩm). Bằng việc kết hợp mô hình M²-gp²t (tối ưu Sparse GPU nhanh 7.5 lần), 3 nguồn ứng viên bổ trợ (ALS, Item-CF 180 ngày, Popularity Toàn quốc/Địa phương) cùng 44 đặc trưng chuyên biệt và mô hình học xếp hạng LightGBM LambdaRank, hệ thống đạt kết quả vượt trội trên 100% tập kiểm tra độc lập tháng 02/2025 (644,970 khách hàng): Recall@10 = 29.63%, NDCG@10 = 28.10% (khách hàng cũ đạt 36.17% — đoán trúng hơn 1/3 giỏ hàng; khách hàng mới đạt 4.96%). Nghiên cứu cắt bỏ (Ablation Study) trên 9 phương pháp khẳng định sự kết hợp Hai tầng vượt +11.56% so với chỉ dùng bài báo gốc M² và vượt +16.95% so với chỉ dùng LightGBM không có M². Hệ thống cũng đã được đóng gói thành ứng dụng Demo Offline Batch Serving (< 10ms) và tích hợp vòng đời tự cải tiến MLOps (Drift Monitoring, Champion-vs-Challenger Gate và Rollback).",
    )
    add_p(doc, "Hướng phát triển trong tương lai:", bold_prefix="", indent=0.0, space_after=3)
    add_bullet(doc, "Mô hình hóa vòng đời độ tuổi em bé:", "Bổ sung các mô hình chuỗi tuần tự (SASRec / BERT4Rec) vào Tầng 1 nhằm dự đoán chính xác thời điểm chuyển đổi theo tháng tuổi (tã size S → M → L, sữa số 1 → số 2 → ăn dặm).")
    add_bullet(doc, "Xử lý sản phẩm mới nhập kho (Item Cold-start):", "Sử dụng mô hình ngôn ngữ tiếng Việt (PhoBERT) trích xuất vector ngữ nghĩa từ tên và mô tả sản phẩm để gợi ý ngay các sản phẩm mới chưa có lượt mua.")
    add_bullet(doc, "Tổ hợp xếp hạng & Đánh giá trực tuyến:", "Kết hợp Ensemble giữa LightGBM Binary, LambdaRank và CatBoost, đồng thời triển khai Apache Airflow, Redis và A/B Testing trực tuyến để khép kín vòng phản hồi người dùng.")

    # =========================================================================
    # TÀI LIỆU THAM KHẢO (Exact style of Team10_Final_Report.pdf)
    # =========================================================================
    add_sec1(doc, "Tài liệu")
    refs = [
        "[1] Peng, B., Ren, Z., Parthasarathy, S., & Ning, X. (2023). M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation. IEEE Transactions on Knowledge and Data Engineering (TKDE), 35(4), 4033–4045.",
        "[2] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30, 3146–3154.",
        "[3] Burges, C. J. C. (2010). From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research Technical Report MSR-TR-2010-82.",
        "[4] Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative Filtering for Implicit Feedback Datasets. Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), 263–272.",
        "[5] Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for YouTube Recommendations. Proceedings of the 10th ACM Conference on Recommender Systems (RecSys), 191–198.",
        "[6] Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-Based Collaborative Filtering Recommendation Algorithms. Proceedings of the 10th International Conference on World Wide Web (WWW), 285–295.",
        "[7] Kang, W.-C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation (SASRec). IEEE International Conference on Data Mining (ICDM), 197–206.",
        "[8] Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden Technical Debt in Machine Learning Systems. Advances in Neural Information Processing Systems (NeurIPS), 28.",
    ]
    for rtxt in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.line_spacing = 1.22
        p.paragraph_format.space_after = Pt(4.5)
        r = p.add_run(rtxt)
        r.font.name = FONT
        r.font.size = Pt(10.5)
        r.font.color.rgb = INK

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Successfully generated paper-style report: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")
    return OUT_DOCX


if __name__ == "__main__":
    build_paper_report()
