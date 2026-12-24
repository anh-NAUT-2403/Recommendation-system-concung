"""Generate comprehensive Vietnamese academic DOCX report for DS300 (UIT — VNU-HCM).

Cover page starts with the official UIT logo (`docs/assets/uit_logo.png`),
followed by 7 in-depth chapters, verified tables, 250-300 DPI charts, LaTeX
equations, Case Studies, Offline Batch Serving Demo, MLOps Lifecycle, and
IEEE References.

Output: `docs/Bao_Cao_DS300_He_Thong_Goi_Y_ConCung_TwoStage_M2_LightGBM.docx`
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
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
CHARTS_DIR = ROOT / "docs" / "slide_charts"
LOGO_PATH = ASSETS_DIR / "uit_logo.png"
OUT_DOCX = ROOT / "docs" / "Bao_Cao_DS300_He_Thong_Goi_Y_ConCung_TwoStage_M2_LightGBM.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
ACCENT = RGBColor(0xC8, 0x1E, 0x4A)
TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
TEXT_MUTED = RGBColor(0x4B, 0x55, 0x63)


# ---------------------------------------------------------------------------
# 1. Generate 2 Extra Academic Diagrams for the Report
# ---------------------------------------------------------------------------
def build_report_diagrams() -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    out: dict[str, Path] = {}

    # --- Diagram 1: Temporal Split Diagram ---
    fig, ax = plt.subplots(figsize=(9.2, 3.6), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    months = [f"T{m:02d}/24" for m in range(1, 13)] + ["T01/25", "T02/25"]
    for i, m in enumerate(months):
        ax.text(i + 0.5, 3.85, m, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1B365D")
        ax.plot([i, i], [0.45, 3.65], color="#E2E8F0", linewidth=0.8, linestyle="--", zorder=1)

    splits = [
        ("Tập TRAIN\n(628,069 KH)", 0, 11, 11, 12, "#2563EB", "#F59E0B", 2.75),
        ("Tập VALIDATION\n(650,348 KH)", 0, 12, 12, 13, "#2563EB", "#F59E0B", 1.75),
        ("Tập TEST (Ground Truth)\n(644,970 KH)", 0, 13, 13, 14, "#1B365D", "#E11D48", 0.75),
    ]
    for name, h0, h1, l0, l1, hc, lc, y in splits:
        ax.add_patch(mpatches.FancyBboxPatch((h0 + 0.08, y), h1 - h0 - 0.16, 0.58, boxstyle="round,pad=0.04", fc=hc, ec="none", alpha=0.88, zorder=2))
        ax.text((h0 + h1) / 2, y + 0.29, f"Lịch sử đầu vào ({h1 - h0} tháng) — {name.splitlines()[0]}", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=3)
        ax.add_patch(mpatches.FancyBboxPatch((l0 + 0.08, y), l1 - l0 - 0.16, 0.58, boxstyle="round,pad=0.04", fc=lc, ec="none", zorder=2))
        ax.text((l0 + l1) / 2, y + 0.29, "Nhãn", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=3)

    ax.text(7.2, 0.18, "Ghi chú: Mọi đặc trưng & mô hình đều chỉ sử dụng dữ liệu giao dịch ≤ mốc cắt (Zero Data Leakage).", ha="center", va="center", fontsize=8.2, style="italic", color="#475569")
    plt.tight_layout()
    p_split = ASSETS_DIR / "fig_temporal_split.png"
    fig.savefig(p_split, dpi=250, facecolor="white")
    plt.close(fig)
    out["split"] = p_split

    # --- Diagram 2: Full Two-Stage + Offline Batch Serving + MLOps Architecture ---
    fig, ax = plt.subplots(figsize=(10.0, 4.6), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#1B365D"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.4, zorder=2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + (h - 0.42) / 2, body, ha="center", va="center", fontsize=7.6, color="#1F2937", linespacing=1.35, zorder=3)

    box(0.2, 1.85, 1.85, 2.55, "DỮ LIỆU SẠCH", "38.49M giao dịch\n14.99M giỏ hàng\n2.57M khách hàng\n27,332 sản phẩm\n(6/6 Sanity PASS)", "#F8FAFC", "#1B365D")
    box(2.45, 1.85, 2.30, 2.55, "STAGE 1 v2 (4 NGUỒN)", "• M²-gp²t (Top-80)\n• Implicit ALS (Top-30)\n• Item-CF 180d (Top-30)\n• Global & Local Pop 30d\n→ ~107 ứng viên / KH\n(PoolRecall 48.32%)", "#FFF1F2", "#E11D48", "#C81E4A")
    box(5.15, 1.85, 2.35, 2.55, "STAGE 2 v2 (RANKING)", "44 Đặc trưng chuyên biệt:\n• 12 tín hiệu 4 nguồn\n• Chu kỳ mua lặp lại\n• Brand & Category\n• 5 cột nhân khẩu học\n→ LightGBM LambdaRank\n(675 cây, Final Retrain)", "#EFF6FF", "#2563EB", "#1D4ED8")
    box(7.90, 1.85, 1.90, 2.55, "BATCH SERVING", "Top-10 cá nhân hóa\nLưu sẵn SQLite/Redis\n(concung_demo.db)\nTra cứu < 10 ms\n0% tải GPU client", "#ECFDF5", "#10B981", "#047857")

    for x0, x1 in [(2.12, 2.38), (4.82, 5.08), (7.57, 7.83)]:
        ax.annotate("", xy=(x1, 3.12), xytext=(x0, 3.12), arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.8))

    # MLOps bottom feedback loop bar (full width, 2-line clean text)
    box(
        0.2, 0.22, 9.6, 1.15,
        "VÒNG ĐỜI TỰ CẢI TIẾN MLOPS (src/mlops_lifecycle.py)",
        "1. Giám sát Drift (check_drift: Recall tụt >3% / Cold-start >5%)   ➜   2. Huấn luyện Challenger trên dữ liệu mới\n"
        "3. Cổng kiểm duyệt tự động (Champion vs Challenger Gate)   ➜   4. Lưu phiên bản registry.json & Rollback tức thì",
        "#FEFCE8", "#D97706", "#B45309",
    )
    ax.annotate("", xy=(8.85, 1.44), xytext=(8.85, 1.78), arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.6, ls="--"))
    ax.annotate("", xy=(1.12, 1.78), xytext=(1.12, 1.44), arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.6, ls="--"))

    plt.tight_layout()
    p_arch = ASSETS_DIR / "fig_architecture.png"
    fig.savefig(p_arch, dpi=250, facecolor="white")
    plt.close(fig)
    out["arch"] = p_arch

    return out


# ---------------------------------------------------------------------------
# 2. Word XML & Styling Helpers (Vietnamese Academic Format)
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1", sz="4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_border_to_first_section(section) -> None:
    """Add crisp academic double border ONLY on the cover page section."""
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'<w:top w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:left w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:bottom w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:right w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'</w:pgBorders>'
    )
    section._sectPr.append(pgBorders)


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_toc_field(doc: Document) -> None:
    p = doc.add_paragraph()
    run = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_body_p(doc: Document, text: str, bold_prefix: str = "", space_after: float = 6, indent: float = 0.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(space_after)
    if indent > 0:
        p.paragraph_format.first_line_indent = Cm(indent)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(13)
        r0.font.bold = True
        r0.font.color.rgb = TEXT_DARK
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = TEXT_DARK


def add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(4)
    if lead:
        r0 = p.add_run(lead + " ")
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(12.5)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.font.color.rgb = TEXT_DARK


def add_chapter(doc: Document, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    h = doc.add_heading(title, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h.paragraph_format.space_before = Pt(4)
    h.paragraph_format.space_after = Pt(10)
    for run in h.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = NAVY
    # Bottom accent border under chapter heading
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1B365D"/></w:pBdr>')
    h._p.get_or_add_pPr().append(pBdr)


def add_h2(doc: Document, title: str) -> None:
    h = doc.add_heading(title, level=2)
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    for run in h.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = NAVY


def add_h3(doc: Document, title: str) -> None:
    h = doc.add_heading(title, level=3)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True
    for run in h.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = ACCENT


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.0) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.italic = True
    r.font.color.rgb = TEXT_MUTED


def add_formula_img(doc: Document, img_path: Path, label: str, width_cm: float = 11.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(str(img_path), width=Cm(width_cm))
    if label:
        r = p.add_run(f"   {label}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.color.rgb = TEXT_MUTED


def add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    highlight_last_row: bool = False,
    font_size: float = 10.5,
) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(11.5)
    rc.font.bold = True
    rc.font.italic = True
    rc.font.color.rgb = NAVY

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=90, bottom=90, left=90, right=90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for i, row_data in enumerate(rows):
        row = table.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = highlight_last_row and (i == len(rows) - 1)
        bg = "FCE7F0" if is_hl else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.bold = is_hl
            r.font.color.rgb = ACCENT if is_hl else TEXT_DARK

    if col_widths_cm:
        for row in table.rows:
            for j, w in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)


def add_callout(doc: Document, title: str, body: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.0)
    set_cell_shading(cell, "F1F5F9")
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="C81E4A"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f'</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run(title + ": ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(12)
    r1.font.bold = True
    r1.font.color.rgb = ACCENT
    r2 = p.add_run(body)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(12)
    r2.font.color.rgb = TEXT_DARK
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


# ---------------------------------------------------------------------------
# 3. Assemble Full Academic Report (7 Chapters + References)
# ---------------------------------------------------------------------------
def build_report() -> Path:
    diagrams = build_report_diagrams()

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = TEXT_DARK

    # Section 1: Cover Page (A4 with double border)
    sec_cover = doc.sections[0]
    sec_cover.page_width = Cm(21.0)
    sec_cover.page_height = Cm(29.7)
    sec_cover.top_margin = Cm(2.2)
    sec_cover.bottom_margin = Cm(2.2)
    sec_cover.left_margin = Cm(2.5)
    sec_cover.right_margin = Cm(2.5)
    add_page_border_to_first_section(sec_cover)

    def cover_line(text: str, size: float, bold: bool = False, color: RGBColor = NAVY, space_after: float = 4):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        return p

    # Header university lines + UIT Logo right at the top
    cover_line("ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", 13.5, bold=True, color=NAVY, space_after=2)
    cover_line("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", 14, bold=True, color=NAVY, space_after=2)
    cover_line("KHOA KHOA HỌC VÀ KỸ THUẬT THÔNG TIN", 12.5, bold=True, color=TEXT_MUTED, space_after=16)

    # UIT Logo (User's attached image)
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_after = Pt(22)
    p_logo.add_run().add_picture(str(LOGO_PATH), width=Cm(4.2))

    cover_line("BÁO CÁO ĐỒ ÁN MÔN HỌC", 18, bold=True, color=NAVY, space_after=4)
    cover_line("MÔN HỌC: HỆ KHUYẾN NGHỊ (DS300)", 14, bold=True, color=ACCENT, space_after=24)

    # Title box on cover
    t_box = doc.add_table(rows=1, cols=1)
    t_box.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_box = t_box.cell(0, 0)
    c_box.width = Cm(15.2)
    set_cell_shading(c_box, "F8FAFC")
    set_cell_margins(c_box, top=180, bottom=180, left=180, right=180)
    set_table_borders(t_box, color="1B365D", sz="8")
    p_t = c_box.paragraphs[0]
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.line_spacing = 1.3
    rt1 = p_t.add_run("XÂY DỰNG HỆ THỐNG GỢI Ý GIỎ HÀNG TIẾP THEO\nCHO CHUỖI BÁN LẺ MẸ & BÉ CON CƯNG\n")
    rt1.font.name = "Times New Roman"
    rt1.font.size = Pt(17)
    rt1.font.bold = True
    rt1.font.color.rgb = NAVY
    rt2 = p_t.add_run("Kiến trúc Hai tầng kết hợp Mô hình M²-gp²t, Đa nguồn Ứng viên,\nLightGBM LambdaRank và Vòng đời MLOps Tự cải tiến")
    rt2.font.name = "Times New Roman"
    rt2.font.size = Pt(12.5)
    rt2.font.italic = True
    rt2.font.color.rgb = ACCENT

    doc.add_paragraph().paragraph_format.space_after = Pt(28)

    # Info block (Advisor above and larger than Student, cleanly aligned)
    info_tbl = doc.add_table(rows=3, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_rows = [
        ("GIẢNG VIÊN HƯỚNG DẪN:", "Huỳnh Văn Tín", 14, True),
        ("SINH VIÊN THỰC HIỆN:", "Phan Vũ Anh Tuấn", 13, False),
        ("MÃ SỐ SINH VIÊN:", "23521727", 13, False),
    ]
    for i, (k, v, sz, is_b) in enumerate(info_rows):
        c0, c1 = info_tbl.rows[i].cells
        c0.width = Cm(6.5)
        c1.width = Cm(6.5)
        set_cell_margins(c0, top=70, bottom=70, left=80, right=80)
        set_cell_margins(c1, top=70, bottom=70, left=80, right=80)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(k)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(sz)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r1 = p1.add_run(v)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(sz)
        r1.font.bold = is_b
        r1.font.color.rgb = ACCENT if is_b else TEXT_DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(46)
    cover_line("Thành phố Hồ Chí Minh, năm 2026", 12.5, bold=True, color=NAVY, space_after=0)

    # Section 2: Main Body (Standard UIT Margins: Left 3.0cm, Right 2.0cm, Top/Bottom 2.5cm, NO page border)
    sec_body = doc.add_section()
    sec_body.page_width = Cm(21.0)
    sec_body.page_height = Cm(29.7)
    sec_body.left_margin = Cm(3.0)
    sec_body.right_margin = Cm(2.0)
    sec_body.top_margin = Cm(2.5)
    sec_body.bottom_margin = Cm(2.5)
    sec_body.header.is_linked_to_previous = False
    sec_body.footer.is_linked_to_previous = False

    # Running Header & Page Number Footer
    p_hdr = sec_body.header.paragraphs[0]
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = p_hdr.add_run("DS300 — Hệ thống Gợi ý Giỏ hàng Tiếp theo Con Cưng (Two-Stage M² + LightGBM)")
    rh.font.name = "Times New Roman"
    rh.font.size = Pt(10)
    rh.font.italic = True
    rh.font.color.rgb = TEXT_MUTED

    p_ftr = sec_body.footer.paragraphs[0]
    p_ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rf1 = p_ftr.add_run("Trang ")
    rf1.font.name = "Times New Roman"
    rf1.font.size = Pt(10.5)
    rf1.font.color.rgb = TEXT_MUTED
    rf_num = p_ftr.add_run()
    rf_num.font.name = "Times New Roman"
    rf_num.font.size = Pt(10.5)
    rf_num.font.color.rgb = NAVY
    add_page_number_field(rf_num)

    # =========================================================================
    # TÓM TẮT (ABSTRACT) & MỤC LỤC
    # =========================================================================
    add_chapter(doc, "TÓM TẮT ĐỒ ÁN", page_break=False)
    add_body_p(
        doc,
        "Trong ngành bán lẻ sản phẩm Mẹ & Bé, hành vi tiêu dùng có tính đặc thù cao: khách hàng vừa mua lặp lại theo chu kỳ ổn định (tã, sữa bột, khăn ướt) vừa liên tục chuyển đổi sang sản phẩm mới theo từng giai đoạn phát triển của trẻ nhỏ (lên kích cỡ tã, đổi số sữa, chuyển sang đồ ăn dặm). Đồ án này xây dựng và đánh giá một Hệ thống Gợi ý Giỏ hàng Tiếp theo (Next-Basket Recommendation — NBR) hoàn chỉnh trên tập dữ liệu giao dịch thực tế quy mô lớn của chuỗi bán lẻ Con Cưng gồm 38,492,976 dòng giao dịch sạch (13 tháng, từ 01/2024 đến 01/2025), 2,569,978 khách hàng phát sinh giao dịch (trong 4,573,964 hồ sơ khách hàng) và 27,332 sản phẩm.",
        indent=0.8,
    )
    add_body_p(
        doc,
        "Hệ thống được thiết kế theo kiến trúc Hai tầng (Two-Stage Recommendation Architecture) nhằm giải quyết đồng thời ba bài toán thách thức: (1) quy mô dữ liệu lớn gây nghẽn bộ nhớ và thời gian huấn luyện, (2) sự mất cân bằng nhãn nghiêm trọng (>98% nhãn âm), và (3) tỷ lệ khách hàng mới (Cold-start) chiếm tới ~21%. Ở Tầng 1 (Candidate Generation), đồ án cài đặt tối ưu mô hình M²-gp²t (Peng et al., IEEE TKDE) bằng phép toán ma trận thưa trên GPU (tăng tốc 7.5 lần so với cài đặt dày), đồng thời mở rộng phễu lọc sang 4 nguồn bổ trợ gồm M² Top-80, Implicit ALS Top-30, Item-CF 180 ngày Top-30 và Popularity Toàn quốc/Địa phương 30 ngày — giúp nâng trần bao phủ (Pool Recall) trên tập Test lên 48.32% (Warm 57.67%, Cold 13.09%). Ở Tầng 2 (Re-ranking), hệ thống trích xuất 44 đặc trưng chuyên biệt thuộc 5 nhóm (tín hiệu 4 nguồn Stage 1, chu kỳ mua lặp lại User×Item, sở thích Brand/Category cho món mới, hồ sơ chi tiêu cùng 5 trường nhân khẩu học sạch 100% cho Cold-start, và xu hướng sản phẩm 7 ngày/30 ngày), kết hợp mô hình học xếp hạng LightGBM LambdaRank được huấn luyện lại (Final Retrain) trên dữ liệu gộp Train + Validation.",
        indent=0.8,
    )
    add_body_p(
        doc,
        "Đánh giá nghiêm ngặt không rò rỉ tương lai trên 100% tập Ground Truth độc lập tháng 02/2025 (644,970 khách hàng) với 9 phương pháp đối chiếu và nghiên cứu cắt bỏ (Ablation Study) cho thấy hệ thống đề xuất Two-Stage v2 FULL đạt kết quả cao nhất ở toàn bộ thước đo: Recall@10 = 29.63% (Recall@12 = 30.99%), NDCG@10 = 28.10% và MAP@10 = 21.45%. Trên nhóm khách hàng cũ (Warm), hệ thống đoán trúng 36.17% giỏ hàng (trung bình ~1.20 sản phẩm mua thật trong Top-10 giữa 27,332 sản phẩm); trên nhóm khách hàng mới (Cold-start), Recall@10 đạt 4.96% (tăng +66.7% so với Baseline v1 và +54.2% so với Popularity 30 ngày). Kết quả Ablation Study chứng minh rõ giá trị cộng hưởng của sự kết hợp: vượt +11.56% Recall@10 so với chỉ dùng bài báo gốc M² và vượt +16.95% so với chỉ dùng LightGBM không có M². Bên cạnh mô hình lõi, đồ án hoàn thiện ứng dụng Demo Offline Batch Serving trên SQLite (14.5 MB, phản hồi < 10ms, 0% tải GPU) và module vòng đời MLOps tự cải tiến (src/mlops_lifecycle.py) gồm giám sát Drift, cổng duyệt Champion-vs-Challenger, quản lý phiên bản registry.json và Rollback.",
        indent=0.8,
    )
    add_body_p(
        doc,
        "Next-Basket Recommendation, Hệ khuyến nghị Hai tầng, M²-gp²t, LightGBM LambdaRank, Implicit ALS, Item-CF, Cold-start, Ablation Study, Batch Serving, MLOps.",
        bold_prefix="Từ khóa: ",
        space_after=12,
    )

    add_h2(doc, "MỤC LỤC")
    add_body_p(doc, "(Trong Microsoft Word: nhấn chuột phải vào dòng dưới → chọn 'Update Field' để cập nhật số trang tự động.)", space_after=4)
    add_toc_field(doc)

    # =========================================================================
    # CHƯƠNG 1: TỔNG QUAN VÀ ĐẶT VẤN ĐỀ
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 1. TỔNG QUAN VÀ ĐẶT VẤN ĐỀ")

    add_h2(doc, "1.1. Bối cảnh thực tiễn tại chuỗi bán lẻ Mẹ & Bé Con Cưng")
    add_body_p(
        doc,
        "Con Cưng là hệ thống chuỗi bán lẻ sản phẩm Mẹ & Bé hàng đầu tại Việt Nam với hàng trăm cửa hàng vật lý kết hợp kênh thương mại điện tử (ứng dụng di động và website), phục vụ hàng triệu phụ huynh trên cả 63 tỉnh thành với danh mục hơn 27,000 mã sản phẩm (SKU) thuộc các ngành hàng thiết yếu như sữa bột, sữa nước, tã bỉm, khăn ướt, thực phẩm ăn dặm, bình sữa, đồ dùng chăm sóc và thời trang trẻ em.",
        indent=0.8,
    )
    add_body_p(
        doc,
        "So với các sàn thương mại điện tử tổng hợp (như Shopee hay Tiki) hay dịch vụ giải trí (như Netflix, Spotify), bài toán khuyến nghị tại Con Cưng sở hữu hai đặc trưng hành vi rất riêng biệt diễn ra song song:",
        indent=0.8,
    )
    add_bullet(doc, "Hành vi mua lặp lại theo chu kỳ tiêu hao (Periodic Repurchase):", "Các sản phẩm thiết yếu như tã, sữa, khăn ướt được phụ huynh mua lặp lại đều đặn theo chu kỳ (thường 15–30 ngày/lần). Thống kê trên tập dữ liệu thực tế cho thấy tỷ lệ sản phẩm mua lặp lại chiếm khoảng 27.5% – 28.5% tổng số lượt mua mỗi tháng. Nếu hệ thống nắm bắt được nhịp tiêu thụ và thời điểm sắp hết hàng của từng khách hàng, độ chính xác gợi ý sẽ tăng rất mạnh.")
    add_bullet(doc, "Hành vi khám phá và chuyển đổi vòng đời (Exploration & Life-stage Transition):", "Hơn 70% sản phẩm trong giỏ hàng mỗi tháng là những mã sản phẩm khách chưa mua trong kỳ gần nhất, xuất phát từ việc trẻ nhỏ lớn lên rất nhanh (chuyển từ tã size S sang M/L, đổi sữa số 1 sang số 2, bắt đầu giai đoạn ăn dặm) hoặc nhu cầu mua kèm sản phẩm phụ trợ. Một hệ thống chỉ lặp lại lịch sử cũ sẽ bỏ lỡ hoàn toàn phân khúc sản phẩm mới này.")

    add_h2(doc, "1.2. Phát biểu bài toán Next-Basket Recommendation (NBR)")
    add_body_p(
        doc,
        "Gọi U là tập hợp khách hàng và I là tập hợp sản phẩm (|I| = 27,332). Với mỗi khách hàng u ∈ U, lịch sử mua sắm trước thời điểm cắt T được biểu diễn dưới dạng một chuỗi các giỏ hàng sắp xếp theo trình tự thời gian: S_u = (B_{u,1}, B_{u,2}, ..., B_{u,T_u}), trong đó mỗi giỏ hàng B_{u,t} ⊆ I là tập hợp các sản phẩm khách hàng u đã mua trong cùng một ngày giao dịch t.",
        indent=0.8,
    )
    add_body_p(
        doc,
        "Bài toán Gợi ý Giỏ hàng Tiếp theo (Next-Basket Recommendation) yêu cầu học một hàm chấm điểm f(u, i | S_u, X_u, X_i) nhằm dự đoán tập hợp Top-K sản phẩm (trong đồ án tập trung vào K = 10 và K = 12) có xác suất xuất hiện cao nhất trong giỏ hàng thực tế của khách hàng u ở tháng kế tiếp B_{u, T+1}, dựa trên chuỗi giỏ hàng quá khứ S_u, thông tin hồ sơ khách hàng X_u và siêu dữ liệu sản phẩm X_i.",
        indent=0.8,
    )

    add_h2(doc, "1.3. Ba thách thức kỹ thuật cốt lõi")
    add_bullet(doc, "Thách thức 1 — Quy mô dữ liệu lớn và giới hạn bộ nhớ (Scalability & Memory Bottleneck):", "Dữ liệu sạch gồm 38.49 triệu dòng giao dịch và 2.57 triệu khách hàng. Nếu biểu diễn ma trận tương tác User × Item dạng dày (2.57M × 27,332 × 4 byte), dung lượng bộ nhớ sẽ lên tới ~270 GB RAM — vượt xa khả năng của các máy chủ phổ thông và Google Colab. Ngay cả sau khi lọc ứng viên Stage 1 (~107 ứng viên/khách), tập dữ liệu đánh giá vẫn lên tới ~70 triệu dòng × 44 cột đặc trưng.")
    add_bullet(doc, "Thách thức 2 — Mất cân bằng nhãn cực nặng (Extreme Class Imbalance):", "Trung bình mỗi khách hàng chỉ mua ~4.1 sản phẩm mỗi tháng trong tổng số 27,332 sản phẩm (mật độ tương tác < 0.015%). Ngay cả trong phễu ứng viên ~107 món của Tầng 1, tỷ lệ nhãn dương (mua thật) chỉ đạt ~1.8% – 2.0%, còn >98% là nhãn âm. Điều này đòi hỏi chiến lược giảm mẫu âm có kiểm soát và lựa chọn thước đo/hàm mất mát phù hợp thay vì Accuracy truyền thống.")
    add_bullet(doc, "Thách thức 3 — Bài toán khởi động lạnh (User Cold-start ~21%):", "Trên tập Test thực tế tháng 02/2025 (644,970 khách hàng), có tới 135,235 khách hàng (20.97%) hoàn toàn chưa xuất hiện bất kỳ giao dịch nào trong suốt 13 tháng lịch sử trước đó. Mọi mô hình lọc cộng tác thuần túy (M², ALS, Item-CF) đều không có tín hiệu lịch sử cho nhóm này và bắt buộc phải kết hợp nguồn địa phương cùng đặc trưng nhân khẩu học.")

    add_h2(doc, "1.4. Mục tiêu và các đóng góp chính của đồ án")
    add_bullet(doc, "Xây dựng quy trình Data Engineering chuẩn mực:", "Làm sạch 13 tháng dữ liệu Con Cưng (38.49M dòng), phát hiện và xử lý các đặc điểm dữ liệu thực tế (số 0 đầu mã sản phẩm, sale_status = 0, chuẩn hóa Unicode NFC, xác minh mốc thời gian Ground Truth) với 6/6 kiểm tra toàn vẹn đạt chuẩn.")
    add_bullet(doc, "Triển khai và tối ưu mô hình bài báo M²-gp²t:", "Hiện thực hóa đầy đủ mô hình M² (Peng et al., IEEE TKDE) bằng PyTorch với cơ chế Sparse GPU giúp tăng tốc 7.5 lần (162.7s → 21.6s/epoch) mà giữ nguyên độ chính xác số học (sai số < 10⁻⁸).")
    add_bullet(doc, "Thiết kế hệ thống Hai tầng v2 nâng cấp có đối chứng Baseline v1:", "Mở rộng Stage 1 từ 2 nguồn lên 4 nguồn đa dạng; thiết kế 44 đặc trưng chuyên biệt cho ngành Mẹ & Bé; so sánh công bằng Binary vs LambdaRank và thực hiện Ablation Study 9 phương pháp trên 100% tập Test 644,970 khách hàng.")
    add_bullet(doc, "Hoàn thiện Demo Offline Batch Serving & Vòng đời MLOps:", "Đóng gói kho tra cứu SQLite 14.5 MB phản hồi < 10ms chạy mượt trên máy cấu hình yếu và cài đặt module vòng đời tự cải tiến MLOps (src/mlops_lifecycle.py) có thể kiểm chứng trực tiếp trên giao diện.")

    # =========================================================================
    # CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN")

    add_h2(doc, "2.1. Kiến trúc Hệ thống Khuyến nghị Hai tầng (Two-Stage Architecture)")
    add_body_p(
        doc,
        "Trong các hệ thống khuyến nghị công nghiệp quy mô hàng triệu người dùng (như YouTube DNN của Covington et al., 2016), việc tính toán mô hình xếp hạng phức tạp trên toàn bộ tích Đề-các |U| × |I| (644,970 × 27,332 ≈ 17.6 tỷ cặp) là bất khả thi về mặt độ trễ và tài nguyên. Kiến trúc Hai tầng giải quyết bài toán này bằng cách tách rời hai mục tiêu:",
        indent=0.8,
    )
    add_bullet(doc, "Tầng 1 — Sinh ứng viên (Candidate Generation / Retrieval):", "Ưu tiên độ bao phủ (Recall cao) và tốc độ xử lý nhanh. Sử dụng nhiều mô hình nhẹ chạy song song để sàng lọc từ 27,332 sản phẩm xuống còn tập ứng viên gọn (~80–120 sản phẩm/khách hàng) sao cho đa số món khách thực sự mua đều nằm trong phễu lọc.")
    add_bullet(doc, "Tầng 2 — Tái xếp hạng (Re-ranking / Scoring):", "Ưu tiên độ chính xác thứ tự đầu bảng (Precision@10, NDCG@10, MAP@10). Vì số lượng ứng viên mỗi khách đã giảm ~250 lần, Tầng 2 có thể khai thác hàng chục đặc trưng tương tác phức tạp (chu kỳ mua, thương hiệu, nhân khẩu học, độ đồng thuận đa nguồn) bằng mô hình Gradient Boosted Decision Trees (LightGBM) để sắp xếp ra Top-10 tối ưu.")

    add_h2(doc, "2.2. Nghiên cứu chuyên sâu mô hình M²-gp²t (Peng et al., IEEE TKDE)")
    add_body_p(
        doc,
        "Mô hình M² (Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation) của nhóm tác giả Bo Peng, Zhiyun Ren, Srinivasan Parthasarathy và Xia Ning (đăng trên IEEE Transactions on Knowledge and Data Engineering) được thiết kế đặc biệt cho bài toán dự đoán giỏ hàng bán lẻ. Khác với các mạng RNN/Transformer nặng chỉ tập trung vào chuỗi tuần tự, M² chỉ ra rằng trong bán lẻ thực tế, xác suất mua một sản phẩm trong giỏ tiếp theo là tổ hợp tuyến tính giữa sở thích mua lặp lại dài hạn (General Preferences) và xu hướng chuyển đổi giỏ hàng gần đây (Transition Patterns):",
        indent=0.8,
    )
    add_formula_img(doc, CHARTS_DIR / "formula_m2.png", "(2.1)", width_cm=11.8)

    add_h3(doc, "2.2.1. Thành phần Sở thích mua lặp lại P_UGP (User General Preference)")
    add_body_p(
        doc,
        "Thành phần P_UGP(u, i) đo trực tiếp tần suất xuất hiện của sản phẩm i trong toàn bộ T_u − 1 giỏ hàng lịch sử của khách hàng u (không cần tham số huấn luyện):",
        indent=0.8,
    )
    add_formula_img(doc, CHARTS_DIR / "formula_ugp.png", "(2.2)", width_cm=7.5)
    add_body_p(
        doc,
        "Trong đó count(u, i) là số giỏ hàng quá khứ có chứa sản phẩm i và T_u − 1 là tổng số giỏ lịch sử. Thành phần này cực kỳ hiệu quả đối với các mặt hàng tiêu hao định kỳ như sữa công thức hoặc tã bỉm quen dùng của bé.",
        indent=0.8,
    )

    add_h3(doc, "2.2.2. Thành phần Chuyển đổi giỏ hàng S_TPI (mạng ed-Trans)")
    add_body_p(
        doc,
        "Để nắm bắt sự dịch chuyển nhu cầu theo thời gian (ví dụ: mua tã size S tháng trước → chuyển sang size M tháng này, hoặc mua bình sữa → mua bột ăn dặm), M² xây dựng vector biểu diễn lịch sử có suy giảm thời gian g_u với hệ số suy giảm γ ∈ (0, 1) (trong đồ án γ = 0.7), sau đó đưa qua mạng nơ-ron mã hóa – giải mã (encoder-decoder transition network, ed-Trans) với không gian ẩn d = 64:",
        indent=0.8,
    )
    add_formula_img(doc, CHARTS_DIR / "formula_tpi.png", "(2.3)", width_cm=12.2)
    add_body_p(
        doc,
        "Trong đó b_{u,t} ∈ {0,1}^{|I|} là vector nhị phân của giỏ hàng thứ t, W_e ∈ R^{d × |I|} là ma trận mã hóa và điểm chuyển đổi S_TPI(u, i) được giải mã thông qua lớp tuyến tính chuẩn hóa Softmax W_d h_u + b_d trên toàn bộ 27,332 sản phẩm. Việc sử dụng trọng số suy giảm theo lũy thừa γ^{T_u−1−t} đảm bảo các giỏ hàng gần thời điểm hiện tại có tác động mạnh hơn các giỏ hàng từ nhiều tháng trước.",
        indent=0.8,
    )

    add_h3(doc, "2.2.3. Trọng số pha trộn cá nhân hóa α_u và Hàm mất mát")
    add_body_p(
        doc,
        "Điểm đột phá của biến thể M²-gp²t là trọng số α_u ∈ (0, 1) không phải hằng số cố định mà được học riêng cho từng khách hàng u từ vector đặc trưng hành vi f_u (gồm số giỏ hàng lịch sử và độ đa dạng sản phẩm đã mua):",
        indent=0.8,
    )
    add_formula_img(doc, CHARTS_DIR / "formula_alpha.png", "(2.4)", width_cm=8.5)
    add_body_p(
        doc,
        "Khách hàng trung thành mua lặp lại một nhóm sản phẩm cố định sẽ tự động được mô hình học giá trị α_u cao (~0.80–0.90, ưu tiên P_UGP); ngược lại khách hàng thường xuyên khám phá sản phẩm mới sẽ có α_u thấp hơn (~0.40–0.60, tăng trọng số cho S_TPI). Quá trình huấn luyện sử dụng giỏ hàng cuối cùng B_{u,T_u} của mỗi khách hàng có từ 2 giỏ trở lên làm nhãn mục tiêu, tối ưu hàm mất mát Cross-Entropy đa nhãn kết hợp điều chuẩn L2 (λ = 10⁻⁴) bằng thuật toán Adagrad (lr = 0.05) với cơ chế Early Stopping.",
        indent=0.8,
    )
    add_callout(
        doc,
        "Minh họa thực tế tại Con Cưng",
        "Chị Lan trong 6 tháng qua mua 8 lần đúng Sữa Meiji số 0 (800g) và Tã Merries size M → P_UGP chấm điểm rất cao cho 2 món quen này. Tháng trước chị mua thêm Tã size S và Bình sữa sơ sinh → S_TPI học từ hàng trăm nghìn phụ huynh khác để đẩy Tã size M và Bột ăn dặm lên cao. Cuối cùng α_u tự cân bằng tỷ lệ Cũ/Mới phù hợp nhất với cá tính mua sắm của chị Lan.",
    )

    add_h2(doc, "2.3. Các mô hình bổ trợ Tầng 1 (ALS, Item-CF và Local Popularity)")
    add_bullet(doc, "Implicit ALS (Weighted Alternating Least Squares — Hu et al., 2008):", "Phân rã ma trận tương tác ẩn (implicit feedback) thành hai ma trận đặc trưng ẩn User (U × 64) và Item (I × 64) với hàm trọng số tin cậy c_{ui} = 1 + α·r_{ui} (α = 20, regularization = 0.05, 15 vòng lặp). ALS rất mạnh trong việc phát hiện các sản phẩm MỚI khách chưa từng mua thông qua cấu trúc tương đồng cộng đồng.")
    add_bullet(doc, "Item-based Collaborative Filtering (Basket Co-occurrence Cosine, 180 ngày):", "Tính độ tương đồng Cosine giữa các cặp sản phẩm thường xuyên xuất hiện chung trong cùng giỏ hàng (cửa sổ 180 ngày gần nhất để phản ánh đúng xu hướng danh mục hiện hành, giữ Top-50 láng giềng gần nhất cho mỗi sản phẩm). Điểm mạnh là bắt chính xác hành vi mua kèm (tã + khăn ướt, sữa + bình sữa, quần áo theo mùa).")
    add_bullet(doc, "Global & Local Popularity 30 ngày:", "Xếp hạng các sản phẩm bán chạy nhất trong 30 ngày gần nhất ở hai cấp độ: toàn hệ thống (Global Pop) và riêng từng cửa hàng/tỉnh thành của khách (Local Pop). Nguồn Local Pop đóng vai trò then chốt phá băng bài toán Cold-start vì thói quen tiêu dùng và phân khúc giá tại TP.HCM, Hà Nội khác biệt đáng kể so với các tỉnh.")

    add_h2(doc, "2.4. Học xếp hạng Tầng 2 với LightGBM: Binary vs LambdaRank")
    add_body_p(
        doc,
        "LightGBM (Ke et al., NeurIPS 2017) là thuật toán Gradient Boosted Decision Trees (GBDT) tốc độ cao nhờ kỹ thuật gom nhóm histogram (255 bins), tăng trưởng cây theo lá (leaf-wise) và hỗ trợ trực tiếp biến phân loại (native categorical splitting) giúp phân nhóm tối ưu các đặc trưng có độ phân giải cao như brand, province hay category_l3 mà không cần One-Hot Encoding. Trong đồ án, hai mục tiêu huấn luyện được triển khai và so sánh trực tiếp:",
        indent=0.8,
    )
    add_bullet(doc, "Pointwise — Binary Classification (LGBMClassifier):", "Tối ưu hàm mất mát Binary Log-Loss độc lập trên từng dòng (customer_id, item_idx), trả về xác suất mua p ∈ [0, 1]. Ưu điểm là điểm đầu ra dễ diễn giải thành xác suất thực và tận dụng được cả những khách không có nhãn dương trong tập train; nhược điểm là không phân biệt trọng số lỗi giữa vị trí Top-1 và vị trí #80, đồng thời hội tụ chậm hơn (~1,083 cây).")
    add_bullet(doc, "Listwise/Pairwise — LambdaRank (LGBMRanker — Burges, 2010):", "Gom các ứng viên theo từng truy vấn người dùng (group = customer_id) và tối ưu trực tiếp thước đo NDCG@10. Gradient cặp (i, j) (với i là món mua thật, j là món không mua) được nhân trực tiếp với mức thay đổi |ΔNDCG@10| nếu hoán đổi hai vị trí đó. Nhờ vậy mô hình dồn toàn bộ năng lực cây vào việc đẩy đúng sản phẩm mua thật vào Top-10, hội tụ nhanh hơn 3.4 lần (~675 cây) và đạt Recall@10 cùng Cold-start vượt trội.")

    add_h2(doc, "2.5. Các thước đo đánh giá Top-K")
    add_body_p(
        doc,
        "Do bài toán mất cân bằng cực nặng (chỉ ~4.1 món mua thật trên 27,332 sản phẩm), thước đo Accuracy trở nên vô nghĩa (đoán toàn bộ là 0 vẫn đạt 99.985% Accuracy). Đồ án sử dụng hệ thống thước đo chuẩn của bài toán Top-K Recommendation đánh giá đồng thời trên 3 phân khúc ALL (toàn bộ), WARM (khách cũ) và COLD (khách mới):",
        indent=0.8,
    )
    add_styled_table(
        doc,
        "Bảng 2.1. Tổng hợp các thước đo đánh giá sử dụng trong đồ án",
        ["Thước đo", "Công thức / Định nghĩa", "Ý nghĩa thực tiễn"],
        [
            ["Recall@K", "|TopK(u) ∩ GT(u)| / |GT(u)|", "Tỷ lệ % giỏ hàng thực tế của khách được đoán trúng trong Top-K (trần 100%)."],
            ["Precision@K", "|TopK(u) ∩ GT(u)| / K", "Tỷ lệ món mua thật trong K món hiển thị (trần lý thuyết ~41% do giỏ TB ~4.1 món)."],
            ["NDCG@K", "DCG@K / IDCG@K (trọng số 1/log₂(rank+1))", "Đánh giá chất lượng thứ tự xếp hạng: món trúng ở hạng #1, #2 điểm cao hơn #9, #10."],
            ["MAP@K", "Trung bình Precision tại các vị trí trúng", "Đánh giá tổng hợp cả độ bao phủ lẫn độ chính xác vị trí trên toàn bộ Top-K."],
            ["Pool Recall", "|Pool(u) ∩ GT(u)| / |GT(u)|", "Trần lý thuyết tối đa của Tầng 1 trước khi đưa sang Tầng 2 xếp hạng."],
        ],
        col_widths_cm=[3.0, 5.8, 7.2],
        font_size=10.0,
    )

    # =========================================================================
    # CHƯƠNG 3: KHÁM PHÁ, LÀM SẠCH DỮ LIỆU VÀ PHÂN CHIA TẬP THỰC NGHIỆM
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 3. KHÁM PHÁ, LÀM SẠCH DỮ LIỆU VÀ PHÂN CHIA TẬP THỰC NGHIỆM")

    add_h2(doc, "3.1. Mô tả tập dữ liệu gốc")
    add_body_p(
        doc,
        "Nguồn dữ liệu gốc đặt trên Google Drive (thư mục doan/) gồm 4 thành phần chính: (1) 72 tệp Parquet giao dịch năm 2024 (giaodich2024/sales_pers.purchase_history_daily_chunk_0..71.parquet), (2) tệp giao dịch tháng 01/2025 (01-2025.pkl, kích thước 3,298,252 dòng × 25 cột từ 20250101 đến 20250130), (3) bảng danh mục sản phẩm (item_chunk_0.parquet: 27,332 sản phẩm) và 10 tệp hồ sơ người dùng (user_chunk_0..9.parquet: 4,573,964 tài khoản), và (4) tệp nhãn đánh giá độc lập cuối cùng final_groundtruth.pkl (644,970 khách hàng).",
        indent=0.8,
    )

    add_h2(doc, "3.2. Các phát hiện quan trọng từ EDA và Quy trình làm sạch 5 bước")
    add_body_p(
        doc,
        "Quá trình khám phá dữ liệu chuyên sâu đã phát hiện 5 điểm đặc thù quan trọng ảnh hưởng trực tiếp tới độ chính xác hệ thống và được mã hóa thành quy trình làm sạch chuẩn trong src/data_cleaning.py:",
        indent=0.8,
    )
    add_bullet(doc, "Phát hiện 1 — Xác minh chính xác mốc thời gian của final_groundtruth.pkl:", "So sánh trực tiếp 01-2025.pkl với final_groundtruth.pkl cho thấy chỉ 52.64% khách hàng và 13.92% cặp (customer_id, item_id) trùng nhau. Điều này chứng minh 01-2025.pkl là tháng lịch sử mới nhất còn final_groundtruth.pkl là tập giao dịch Tháng 02/2025. Việc bổ sung 01-2025.pkl vào lịch sử đầu vào giúp giảm tỷ lệ Cold-start trên tập Test từ 24.76% xuống 20.97% và tăng tỷ lệ mua lặp lại từ 22.57% lên 27.54%.")
    add_bullet(doc, "Phát hiện 2 — Bảo toàn số '0' ở đầu mã sản phẩm (item_id):", "Có tới 9,846 / 27,332 sản phẩm (~36%) có mã bắt đầu bằng chữ số '0' (ví dụ '0007170000041'). Nếu ép kiểu số nguyên sẽ làm hỏng toàn bộ quá trình khớp nhãn. Hệ thống giữ item_id dạng chuỗi và tạo bảng ánh xạ hai chiều sang chỉ số liên tiếp item_idx ∈ [0, 27331] (int32) lưu trong id_mappings.pkl.")
    add_bullet(doc, "Phát hiện 3 — Không loại bỏ sản phẩm có sale_status = 0:", "Kiểm tra thực tế trên final_groundtruth.pkl cho thấy ~16.5% lượt mua thật rơi vào các mã có sale_status = 0 (sản phẩm ngừng bán tại thời điểm xuất bảng nhưng vẫn phát sinh giao dịch trong kỳ). Do đó cột sale_status được giữ nguyên làm đặc trưng thay vì lọc bỏ.")
    add_bullet(doc, "Phát hiện 4 — Chuẩn hóa kiểu dữ liệu & Unicode tiếng Việt:", "Các cột price, discount trong dữ liệu gốc ở dạng decimal.Decimal (gây lỗi/chậm khi tính toán) được ép về float32; cột region trộn lẫn hai chuẩn dấu tiếng Việt NFC/NFD được chuẩn hóa về NFC; cột user_id (chuỗi hash 64 ký tự ánh xạ 1–1 với customer_id) được loại bỏ để tiết kiệm RAM. Toàn bộ 6 cột hồ sơ khách hàng (gender, province, region, membership, install_app, location) có 0% giá trị thiếu.")
    add_bullet(doc, "Phát hiện 5 — Gom giỏ hàng theo (customer_id, date_key):", "Đọc tuần tự từng chunk để tránh tràn RAM, loại bỏ dòng không hợp lệ và gom các dòng cùng khách hàng – cùng ngày – cùng sản phẩm (cộng dồn quantity, lấy giá/timestamp đại diện). Kết quả thu được 38,492,976 dòng sạch tạo thành 14,994,643 giỏ hàng duy nhất.")

    add_styled_table(
        doc,
        "Bảng 3.1. Kết quả 6 bài kiểm tra toàn vẹn dữ liệu (Sanity Checks — Bước 1)",
        ["STT", "Tên kiểm tra (Sanity Check)", "Kết quả", "Giá trị ghi nhận thực tế"],
        [
            ["1", "no_decimal_columns", "PASS", "0 cột Decimal còn sót ở cả 3 bảng purchase / item / user"],
            ["2", "no_duplicate_daily_purchase", "PASS", "0 dòng trùng lặp (customer_id, item_idx, date_key)"],
            ["3", "item_id_string_roundtrip_ok", "PASS", "Bảo toàn 100% 9,846 mã SP có số '0' ở đầu"],
            ["4", "valid_quantity_and_date_key", "PASS", "100% quantity > 0, date_key trong [20240101, 20250130]"],
            ["5", "unique_master_primary_keys", "PASS", "100% khóa chính duy nhất; 100% giao dịch khớp bảng items"],
            ["6", "groundtruth_checked", "PASS", "644,970 KH Test (79.03% Warm / 20.97% Cold-start)"],
        ],
        col_widths_cm=[1.2, 5.2, 2.0, 7.6],
        font_size=10.0,
    )

    add_h2(doc, "3.3. Chiến lược phân chia tập theo thời gian (Temporal Split)")
    add_body_p(
        doc,
        "Để mô phỏng chính xác điều kiện vận hành thực tế và ngăn chặn tuyệt đối rò rỉ dữ liệu tương lai (Zero Data Leakage), toàn bộ 13 tháng dữ liệu sạch được chia thành 3 tập tuần tự theo thời gian trong src/split.py (minh họa ở Hình 3.1 và thống kê chi tiết tại Bảng 3.2):",
        indent=0.8,
    )
    add_figure(doc, diagrams["split"], "Hình 3.1. Sơ đồ phân chia 3 tập dữ liệu Train, Validation và Test theo trình tự thời gian.", width_cm=15.5)

    add_styled_table(
        doc,
        "Bảng 3.2. Thống kê chi tiết 3 tập dữ liệu Train / Validation / Test",
        ["Tập dữ liệu", "Lịch sử đầu vào", "Tháng nhãn", "Số dòng lịch sử", "KH mục tiêu", "Cold-start", "Repeat Rate", "TB món/KH"],
        [
            ["Train", "01/2024 – 11/2024", "T12/2024", "32,241,214", "628,069", "20.45%", "28.19%", "4.275"],
            ["Validation", "01/2024 – 12/2024", "T01/2025", "35,246,125", "650,348", "19.63%", "28.49%", "4.493"],
            ["Test (Final)", "01/2024 – 01/2025", "T02/2025", "38,492,976", "644,970", "20.97%", "27.54%", "4.133"],
        ],
        col_widths_cm=[2.0, 2.7, 1.8, 2.2, 2.0, 1.8, 1.8, 1.7],
        highlight_last_row=True,
        font_size=9.5,
    )
    add_body_p(
        doc,
        "Nhận xét: Phân phối giữa 3 tập Train, Validation và Test cực kỳ ổn định — tỷ lệ khách hàng mới dao động quanh 19.6% – 21.0%, tỷ lệ mua lặp lại quanh 27.5% – 28.5%, và số sản phẩm trung bình mỗi giỏ tháng dao động 4.13 – 4.49 món. Điều này đảm bảo các quyết định chọn mô hình và siêu tham số trên Validation có tính tổng quát hóa cao khi đánh giá trên Test.",
        indent=0.8,
    )

    # =========================================================================
    # CHƯƠNG 4: THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG HAI TẦNG (v1 → v2)
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 4. THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG HAI TẦNG")

    add_h2(doc, "4.1. Kiến trúc tổng thể và Tổ chức mã nguồn")
    add_body_p(
        doc,
        "Hệ thống được thiết kế theo mô-đun hóa chặt chẽ, tách biệt hoàn toàn thư mục lưu trữ giữa phiên bản Baseline v1 (stage1/, stage2/), phiên bản nâng cấp v2 (stage1_v2/, stage2_v2/) và đánh giá cuối cùng (final_test/) nhằm bảo đảm khả năng tái lập và đối chiếu công bằng bất cứ lúc nào. Hình 4.1 trình bày kiến trúc tổng thể khép kín từ dữ liệu sạch, hai tầng khuyến nghị, tầng Batch Serving đến vòng đời MLOps.",
        indent=0.8,
    )
    add_figure(doc, diagrams["arch"], "Hình 4.1. Kiến trúc tổng thể hệ thống Hai tầng v2 kết hợp Batch Serving và vòng đời MLOps.", width_cm=15.8)

    add_styled_table(
        doc,
        "Bảng 4.1. Cấu trúc các module mã nguồn chính trong repository",
        ["Module / Thư mục", "Chức năng chính"],
        [
            ["src/config.py", "Cấu hình tập trung đường dẫn Drive và tham số cho v1, v2 và Final Test."],
            ["src/data_cleaning.py & src/split.py", "Làm sạch 13 tháng dữ liệu (6 Sanity Checks) và chia 3 tập Train/Val/Test."],
            ["src/m2_model.py", "Cài đặt M²-gp²t bằng PyTorch tối ưu Sparse GPU (F.embedding_bag + index_put)."],
            ["src/candidates.py, features.py, ranker.py", "Toàn bộ pipeline Baseline v1 (2 nguồn Stage 1, 19 đặc trưng, LightGBM Binary)."],
            ["src/stage1_v2.py", "Stage 1 v2 kết hợp 4 nguồn ứng viên (M² Top-80, ALS Top-30, Item-CF 180d, Pop)."],
            ["src/features_v2.py & src/ranker_v2.py", "44 đặc trưng nâng cao và huấn luyện so sánh Binary vs LambdaRank trên VAL."],
            ["src/final_test.py", "Final Retrain (gộp train + val) và Ablation Study 9 phương pháp trên 100% Test."],
            ["src/export_demo_bundle.py & demo/app.py", "Đóng gói SQLite 14.5 MB và ứng dụng Streamlit 3 tab tra cứu < 10ms."],
            ["src/mlops_lifecycle.py", "Vòng đời tự cải tiến MLOps: Drift Check, Champion/Challenger Gate, Registry & Rollback."],
        ],
        col_widths_cm=[5.6, 10.4],
        font_size=10.0,
    )

    add_h2(doc, "4.2. Tầng 1 — Sinh ứng viên và Tối ưu Sparse GPU cho M²-gp²t")
    add_body_p(
        doc,
        "Ở phiên bản Baseline v1, Tầng 1 chỉ kết hợp 2 nguồn (M² Top-50 hợp với Pop 30d Top-50), đạt trung bình ~77 ứng viên/khách. Ở phiên bản v2, phễu lọc được mở rộng lên 4 nguồn bổ trợ chặt chẽ (trung bình ~107 ứng viên/khách):",
        indent=0.8,
    )
    add_bullet(doc, "Nguồn 1 — M²-gp²t (Top-80 cho Warm users):", "Trụ cột chính nắm bắt mua lặp lại và chuyển đổi giỏ hàng. Phiên bản cài đặt ban đầu bung ma trận dày (.toarray()) chuyển ~388 GB số 0 mỗi epoch từ CPU sang GPU khiến thời gian huấn luyện lên tới 162.7 giây/epoch. Đồ án đã tối ưu bằng cơ chế truyền trực tiếp chỉ số ma trận thưa CSR sang GPU kết hợp hàm F.embedding_bag (tính phép nhân W_e g_u mà không tạo ma trận dày) và index_put_(accumulate=True), giúp giảm thời gian xuống chỉ còn 21.6 giây/epoch trên GPU T4 (nhanh gấp 7.5 lần) với sai số số học < 10⁻⁸.")
    add_bullet(doc, "Nguồn 2 — Implicit ALS (Top-30 cho Warm users):", "Huấn luyện với 64 chiều ẩn, 15 vòng lặp, α = 20, λ = 0.05 bằng thư viện implicit (Cython/OpenMP), chuyên tìm các sản phẩm mới dựa trên sự tương đồng ẩn giữa các khách hàng.")
    add_bullet(doc, "Nguồn 3 — Item-CF Co-occurrence 180 ngày (Top-30 cho Warm users):", "Xây dựng ma trận đồng xuất hiện theo giỏ hàng trong 180 ngày gần nhất, chuẩn hóa Cosine và trích Top-K trực tiếp trên ma trận thưa CSR (không bung dày), hoàn tất cho >500,000 khách chỉ trong ~30 giây.")
    add_bullet(doc, "Nguồn 4 — Global & Local Popularity 30 ngày:", "Với khách hàng cũ lấy Top-30 bán chạy toàn quốc; với khách hàng mới Cold-start kết hợp Top-50 toàn quốc với Top-50 bán chạy tại đúng cửa hàng (location) hoặc tỉnh thành (province) của khách (khi cửa hàng có ít hơn 20 sản phẩm sẽ tự động fallback về cấp tỉnh).")

    add_h2(doc, "4.3. Tầng 2 — Kỹ thuật 44 Đặc trưng và Tối ưu Bộ nhớ")
    add_body_p(
        doc,
        "Tất cả 44 đặc trưng trong src/features_v2.py (tăng từ 19 đặc trưng của Baseline v1) đều được tính nghiêm ngặt trên dữ liệu có date_key ≤ cutoff_date. Bảng 4.2 tổng hợp chi tiết 5 nhóm đặc trưng và vai trò của từng nhóm đối với ngành Mẹ & Bé.",
        indent=0.8,
    )
    add_styled_table(
        doc,
        "Bảng 4.2. Chi tiết 5 nhóm với tổng cộng 44 đặc trưng của Stage 2 v2",
        ["Nhóm đặc trưng", "SL", "Danh sách các đặc trưng chính", "Vai trò trong hệ gợi ý Con Cưng"],
        [
            ["1. Tín hiệu Stage 1 v2", "12", "m2_r_hat, m2_p_ugp, m2_s_tpi, m2_alpha, m2_rank, als_score/rank, itemcf_score/rank, pop_rank_30d, loc_pop_rank_30d, num_sources", "Tổng hợp điểm, thứ hạng từ 4 nguồn và mức độ đồng thuận (num_sources) giữa các thuật toán."],
            ["2. User×Item & Chu kỳ", "5", "ui_buy_count, ui_days_since_last, ui_in_last_basket, ui_avg_interval, ui_recency_over_interval", "Nắm bắt nhịp tiêu thụ định kỳ của tã, sữa; phát hiện sản phẩm sắp đến hạn mua lại."],
            ["3. Sở thích Brand/Cat", "6", "ub_buy_count/days, uc2_buy_count/days, uc3_buy_count/days", "Hỗ trợ gợi ý món MỚI (ui_buy_count = 0) nhưng đúng thương hiệu hoặc danh mục quen."],
            ["4. Hồ sơ & Nhân khẩu", "10", "user_total_baskets/items, user_recency_days, user_avg_price, price_ratio_to_user_avg + 5 cột (gender, province, region, membership, install_app)", "Đo sức mua, độ vừa túi tiền và giải quyết Cold-start bằng 5 trường nhân khẩu học 0% thiếu."],
            ["5. Sản phẩm & Xu hướng", "11", "item_price, category_l1/2/3, brand_code, age_group_code, gender_target_code, sale_status, item_pop_7d/30d, item_trend_7d_vs_30d", "Phân biệt phân khúc độ tuổi bé, tình trạng kinh doanh và tốc độ tăng trưởng 7 ngày gần nhất."],
        ],
        col_widths_cm=[3.2, 0.9, 6.2, 5.7],
        font_size=9.5,
    )

    add_h3(doc, "Xử lý biến phân loại, Mất cân bằng nhãn và Kỹ thuật tối ưu RAM")
    add_bullet(doc, "Mã hóa 11 biến phân loại native:", "Các cột chuỗi (brand, province, region, gender, membership, install_app, age_group, gender_target) được ánh xạ nhất quán sang int16 theo bảng mã sắp xếp cố định và truyền trực tiếp vào tham số categorical_feature của LightGBM (không dùng One-Hot Encoding tránh bùng nổ chiều dữ liệu).")
    add_bullet(doc, "Xử lý mất cân bằng nhãn (Negative Downsampling 10:1):", "Trên tập Train, giữ 100% các mẫu dương (mua thật) và lấy mẫu ngẫu nhiên có kiểm soát tỷ lệ 10 mẫu âm : 1 mẫu dương (nén 67.46M → 13.96M dòng). Riêng các tập Validation (~70.17M dòng) và Test (~69.05M dòng) luôn giữ nguyên 100% để đánh giá trung thực tuyệt đối. Đối với Early Stopping của Binary, sử dụng eval_metric = ['auc', 'binary_logloss'] với first_metric_only = True vì AUC bất biến trước sự chênh lệch tỷ lệ nhãn nền (9.1% train vs 1.95% val).")
    add_bullet(doc, "Kỹ thuật ép cân RAM (70.17M dòng chỉ tốn 9.37 GB RAM):", "Áp dụng đồng thời 4 kỹ thuật: (i) Downcasting toàn bộ cột sang float32 / int16 / int8 (không giảm độ chính xác vì LightGBM lượng tử hóa histogram 255 mức); (ii) Loại bỏ hoàn toàn pd.merge() trên bảng 70 triệu dòng — thay bằng tra mảng trực tiếp theo item_idx và tìm kiếm nhị phân np.searchsorted trên khóa ghép int64; (iii) Chỉ truyền val_es vào eval_set khi huấn luyện; (iv) Dự đoán theo khúc 5 triệu dòng/lần (Chunked Prediction).")

    add_h2(doc, "4.4. Chiến lược Final Retrain (Huấn luyện lần 2 trước khi chấm Test)")
    add_body_p(
        doc,
        "Sau khi hoàn tất lựa chọn mô hình chiến thắng (LightGBM LambdaRank) và xác định số cây tối ưu (best_iteration = 675) trên tập Validation (T01/2025), đồ án thực hiện bước Final Retrain trong src/final_test.py: gộp dữ liệu huấn luyện của cả tập Train (nhãn T12/2024) và tập Validation đã giảm mẫu âm 10:1 (nhãn T01/2025) tạo thành 22,820,811 dòng tương ứng 933,587 truy vấn (user, tháng) tách biệt (sử dụng khóa nhóm customer_id × 2 + split_id để không trộn giỏ hai tháng khác nhau). Mô hình được huấn luyện lại với số cây khóa cứng n_estimators = 675 mà hoàn toàn không nhìn vào tập Test, giúp tận dụng thêm dữ liệu hành vi mới nhất sát tháng 02/2025.",
        indent=0.8,
    )

    # =========================================================================
    # CHƯƠNG 5: KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH CHUYÊN SÂU
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH CHUYÊN SÂU")

    add_h2(doc, "5.1. Môi trường thực nghiệm và Siêu tham số")
    add_body_p(
        doc,
        "Toàn bộ thực nghiệm được triển khai trên Google Colab High-RAM (GPU Tesla T4 15 GB VRAM cho huấn luyện PyTorch M²-gp²t và CPU High-RAM 51 GB cho ALS, Item-CF, tạo đặc trưng 70 triệu dòng và huấn luyện LightGBM). Các siêu tham số chính của mô hình cuối cùng: M² (d = 64, γ = 0.7, lr = 0.05, 15 epochs); ALS (64 factors, 15 iters, α = 20); Item-CF (cửa sổ 180 ngày, Top-50 neighbors); LightGBM LambdaRank (learning_rate = 0.06, num_leaves = 63, min_child_samples = 100, subsample = 0.8, colsample_bytree = 0.75, reg_alpha = 0.5, reg_lambda = 2.0, n_estimators = 675).",
        indent=0.8,
    )

    add_h2(doc, "5.2. Đánh giá hiệu quả mở rộng phễu lọc Tầng 1 (Stage 1 v1 vs v2)")
    add_styled_table(
        doc,
        "Bảng 5.1. So sánh hiệu quả phễu lọc ứng viên Stage 1 v1 (2 nguồn) và Stage 1 v2 (4 nguồn)",
        ["Tập đánh giá", "Phiên bản", "Pool Recall (ALL)", "Pool Recall (WARM)", "Pool Recall (COLD)", "Avg Cands", "Hit Rate"],
        [
            ["VAL (650,348 KH)", "Stage 1 v1 (2 nguồn)", "0.4361", "0.5140", "0.1170", "76.9", "0.6937"],
            ["VAL (650,348 KH)", "Stage 1 v2 (4 nguồn)", "0.4924 (+0.0563)", "0.5765 (+0.0625)", "0.1480 (+0.0310)", "107.9", "0.7307"],
            ["TEST (644,970 KH)", "Stage 1 v1 (2 nguồn)", "0.4235", "0.5114", "0.0923", "76.6", "—"],
            ["TEST (644,970 KH)", "Stage 1 v2 (4 nguồn)", "0.4832 (+0.0597)", "0.5767 (+0.0653)", "0.1309 (+0.0386)", "107.1", "—"],
        ],
        col_widths_cm=[3.0, 3.3, 2.5, 2.5, 2.5, 1.1, 1.1],
        highlight_last_row=True,
        font_size=9.5,
    )
    add_body_p(
        doc,
        "Phân tích đóng góp độc quyền (Exclusive Hits — những món mua thật chỉ duy nhất 1 nguồn tìm thấy) trên tập VAL cho thấy cả 4 nguồn đều bổ trợ thực chất chứ không dư thừa: M² Top-80 (395,216 lượt trúng độc quyền), Item-CF Top-30 (40,624), Global Pop (39,188), ALS Top-30 (32,747) và Local Pop (10,001), nâng độ phủ danh mục sản phẩm (Catalog Coverage) đạt 69.3%.",
        indent=0.8,
    )
    add_figure(doc, CHARTS_DIR / "chart_stage1.png", "Hình 5.1. So sánh trần Pool Recall giữa Stage 1 v1 (2 nguồn) và Stage 1 v2 (4 nguồn) trên tập Test.", width_cm=12.0)

    add_h2(doc, "5.3. So sánh Stage 2 trên tập Validation: v1 vs v2 Binary vs v2 LambdaRank")
    add_styled_table(
        doc,
        "Bảng 5.2. Kết quả đối chiếu Stage 2 trên 100% tập Validation (650,348 khách hàng — T01/2025)",
        ["Mô hình (tập Validation)", "ALL R@10", "ALL NDCG@10", "ALL MAP@10", "WARM R@10", "COLD R@10", "Thời gian train"],
        [
            ["Pop 30d (Baseline 0)", "0.0519", "0.0437", "0.0222", "0.0576", "0.0287", "—"],
            ["POEP (Baseline 0.5)", "0.2384", "0.2193", "0.1593", "0.2903", "0.0287", "—"],
            ["M²-gp²t (Bài báo gốc)", "0.2739", "0.2564", "0.1899", "0.3324", "0.0287", "5.5 phút (T4)"],
            ["LightGBM v1 (19 feat, Binary)", "0.2924", "0.2859", "0.2179", "0.3526", "0.0462", "36.1 phút"],
            ["LightGBM v2 — Binary (44 feat)", "0.3046", "0.2954", "0.2257", "0.3661", "0.0526", "52.4 phút (1,083 cây)"],
            ["LightGBM v2 — LambdaRank (44 feat)", "0.3049", "0.2949", "0.2250", "0.3664", "0.0534", "15.3 phút (675 cây)"],
        ],
        col_widths_cm=[4.8, 1.7, 2.0, 1.9, 1.8, 1.8, 2.0],
        highlight_last_row=True,
        font_size=9.2,
    )
    add_body_p(
        doc,
        "Cả hai phiên bản LightGBM v2 đều phá mốc 30% Recall@10 trên tập Validation và vượt xa Baseline v1 ở mọi nhóm khách hàng. Đặc biệt, LightGBM LambdaRank đạt Recall@10 cao nhất (0.3049), Recall@12 cao nhất (0.3189), giải quyết Cold-start tốt nhất (0.0534, +15.5% so với v1) trong khi tốc độ huấn luyện nhanh gấp 3.4 lần so với Binary (15.3 phút so với 52.4 phút). Vì vậy, LambdaRank (khóa 675 cây) được lựa chọn làm mô hình chính thức cho giai đoạn Final Retrain và đánh giá cuối trên tập Test.",
        indent=0.8,
    )

    add_h2(doc, "5.4. Kết quả cuối cùng trên 100% Tập Test (644,970 KH) — Đối chiếu 9 Phương pháp")
    add_body_p(
        doc,
        "Bảng 5.3 trình bày kết quả đánh giá 1 lần duy nhất của 9 phương pháp trên 100% tập Ground Truth độc lập Tháng 02/2025 (644,970 khách hàng: 509,735 Warm và 135,235 Cold).",
        indent=0.8,
    )
    add_styled_table(
        doc,
        "Bảng 5.3. Bảng tổng hợp 9 phương pháp trên 100% tập Test (644,970 khách hàng — T02/2025)",
        ["STT & Phương pháp", "ALL R@10", "ALL P@10", "ALL NDCG@10", "ALL MAP@10", "WARM R@10", "COLD R@10"],
        [
            ["1. Pop 30d (Baseline 0 — 1 tầng)", "0.0508", "0.0231", "0.0468", "0.0250", "0.0557", "0.0322"],
            ["2. Item-CF 180d (1 tầng)", "0.0734", "0.0334", "0.0618", "0.0360", "0.0843", "0.0322"],
            ["3. ALS Matrix Factorization (1 tầng)", "0.1718", "0.0481", "0.1236", "0.0805", "0.2088", "0.0322"],
            ["4. POEP (Baseline 0.5 — 1 tầng)", "0.2285", "0.0735", "0.2046", "0.1485", "0.2805", "0.0322"],
            ["5. Chỉ LightGBM — KHÔNG có M² (Stage 1&2)", "0.2533", "0.0827", "0.2429", "0.1842", "0.3075", "0.0490"],
            ["6. M²-gp²t (Bài báo gốc — Chỉ M², 1 tầng)", "0.2656", "0.0861", "0.2439", "0.1812", "0.3275", "0.0322"],
            ["7. Two-Stage v1 (M²+Pop + LGBM 19 feat)", "0.2829", "0.0949", "0.2715", "0.2073", "0.3501", "0.0298"],
            ["8. Two-Stage v2 — LGBM bỏ 5 đặc trưng M²", "0.2938", "0.0972", "0.2790", "0.2131", "0.3588", "0.0490"],
            ["9. Two-Stage v2 FULL (44 feat, LambdaRank)", "0.2963", "0.0982", "0.2810", "0.2145", "0.3617", "0.0496"],
        ],
        col_widths_cm=[5.6, 1.7, 1.7, 1.9, 1.7, 1.7, 1.7],
        highlight_last_row=True,
        font_size=9.0,
    )
    add_figure(doc, CHARTS_DIR / "chart_9methods.png", "Hình 5.2. So sánh trực quan Recall@10 và NDCG@10 của 9 phương pháp trên 100% tập Test.", width_cm=14.8)

    add_body_p(
        doc,
        "Về ý nghĩa thực tế: Trên toàn bộ 644,970 khách hàng, hệ thống Two-Stage v2 FULL đoán trúng 29.63% giỏ hàng trong Top-10 (30.99% trong Top-12). Riêng trên 509,735 khách hàng cũ (Warm), hệ thống đạt Recall@10 = 36.17% (Recall@12 = 37.73%) — tức đoán trúng hơn 1/3 giỏ hàng thực tế của khách, tương ứng trung bình 1.20 sản phẩm mua thật trong 10 món gợi ý (Precision@10 = 11.98%) giữa kho 27,332 sản phẩm. Trên 135,235 khách hàng mới tinh (Cold-start), Recall@10 đạt 4.96% (cứ khoảng 6 khách mới hoàn toàn chưa có lịch sử giao dịch vẫn đoán trúng ~1 sản phẩm mua thật trong Top-10).",
        indent=0.8,
    )

    add_h2(doc, "5.5. Nghiên cứu cắt bỏ (Ablation Study): Chứng minh hiệu quả kết hợp M² + Two-Stage")
    add_styled_table(
        doc,
        "Bảng 5.4. Mức cải thiện (+Δ và +%) của Two-Stage v2 FULL so với các cấu hình đối chứng (nhóm ALL — Test)",
        ["Phép đối chứng (Ablation Comparison)", "Δ Recall@10", "Δ Precision@10", "Δ NDCG@10", "Δ MAP@10"],
        [
            ["Full Two-Stage v2 vs Chỉ M²-gp²t (Bài báo gốc)", "+0.0307 (+11.56%)", "+0.0121 (+14.12%)", "+0.0371 (+15.21%)", "+0.0333 (+18.35%)"],
            ["Full Two-Stage v2 vs Chỉ LightGBM (Không có M²)", "+0.0429 (+16.95%)", "+0.0155 (+18.73%)", "+0.0380 (+15.66%)", "+0.0303 (+16.48%)"],
            ["Full Two-Stage v2 vs LGBM bỏ 5 đặc trưng M²", "+0.0024 (+0.82%)", "+0.0010 (+0.99%)", "+0.0020 (+0.70%)", "+0.0014 (+0.66%)"],
            ["Full Two-Stage v2 vs Baseline v1 Two-Stage", "+0.0133 (+4.72%)", "+0.0033 (+3.50%)", "+0.0095 (+3.48%)", "+0.0072 (+3.47%)"],
        ],
        col_widths_cm=[5.6, 2.6, 2.6, 2.6, 2.6],
        font_size=9.2,
    )
    add_figure(doc, CHARTS_DIR / "chart_ablation.png", "Hình 5.3. Biểu đồ Ablation Study theo 3 phân khúc ALL, WARM và COLD trên 100% tập Test.", width_cm=15.5)

    add_body_p(
        doc,
        "Kết quả Ablation Study mang lại 3 bằng chứng khoa học vững chắc: (1) Nếu bỏ M² khỏi cả hai tầng và chỉ dùng LightGBM với ALS/Item-CF/Pop, Recall@10 rơi mạnh từ 0.2963 xuống 0.2533 (Warm tụt từ 36.17% xuống 30.75%); (2) Ngược lại, nếu chỉ dùng bài báo gốc M² một tầng mà bỏ Tầng 2 LightGBM, Recall@10 chỉ đạt 0.2656 và hoàn toàn yếu ở Cold-start (0.0322); (3) Riêng trên phân khúc Cold-start, bản Baseline v1 từng bị tụt xuống 0.0298 (thấp hơn cả Pop30d) do thiếu đặc trưng địa phương và nhân khẩu học, trong khi bản v2 FULL nhảy vọt lên 0.0496 (+66.7% so với v1 và +54.2% so với Pop30d).",
        indent=0.8,
    )

    add_h2(doc, "5.6. Phân tích Độ quan trọng Đặc trưng (Feature Importance)")
    add_figure(doc, CHARTS_DIR / "chart_fi.png", "Hình 5.4. Top-10 đặc trưng đóng góp Gain cao nhất trong mô hình Final LightGBM LambdaRank.", width_cm=12.2)

    add_styled_table(
        doc,
        "Bảng 5.5. Phân tích chi tiết 5 đặc trưng đóng góp cao nhất (~69.1% tổng Gain của mô hình)",
        ["Hạng", "Tên đặc trưng", "Gain (%)", "Ý nghĩa và vai trò quyết định thứ hạng"],
        [
            ["1", "m2_r_hat", "33.48%", "Điểm dự đoán tổng hợp của M²-gp²t — đóng vai trò xương sống định hướng xếp hạng."],
            ["2", "m2_p_ugp", "14.48%", "Tần suất mua lặp lại cá nhân — nắm bắt nhóm sản phẩm tã/sữa trung thành."],
            ["3", "ui_days_since_last", "10.30%", "Số ngày kể từ lần mua cuối — giúp nhận diện thời điểm sắp hết hàng theo chu kỳ."],
            ["4", "m2_rank", "6.23%", "Thứ hạng tương đối do M² xếp hạng trong danh sách ứng viên của từng khách."],
            ["5", "m2_s_tpi", "4.61%", "Điểm chuyển đổi giỏ hàng — phát hiện xu hướng dịch chuyển sang sản phẩm mới."],
        ],
        col_widths_cm=[1.2, 3.6, 2.0, 9.2],
        font_size=10.0,
    )
    add_body_p(
        doc,
        "Tổng cộng 5 đặc trưng lấy từ mô hình M² (gồm thêm m2_alpha ở ngoài Top-5) đóng góp trực tiếp 59.36% tổng Gain của mô hình LightGBM cuối cùng. 40.64% còn lại đến từ các đặc trưng hành vi chu kỳ (ui_days_since_last, ui_recency_over_interval, user_recency_days), sở thích thương hiệu/danh mục (brand_code: 3.82%, category_l3_id: 3.40%, category_l2_id: 2.42%), xu hướng 7 ngày gần nhất (item_pop_7d: 2.06%) và nhân khẩu học (province_code, membership_code).",
        indent=0.8,
    )

    add_h2(doc, "5.7. Phân tích trường hợp thực tế (Case Studies trên tập Test)")
    add_body_p(
        doc,
        "Kiểm tra định tính trực tiếp trên danh sách gợi ý Top-10 của các khách hàng thật trong tháng 02/2025 minh họa rõ cơ chế cộng hưởng giữa M² và LightGBM:",
        indent=0.8,
    )
    add_bullet(doc, "Trường hợp 1 — Khách hàng #847735 (Khám phá 4/10 món MỚI hoàn toàn):", "Hệ thống đoán trúng 4/10 sản phẩm khách mua thật trong T02/2025 và cả 4 sản phẩm đó đều có ui_buy_count = 0 (khách chưa từng mua trước đó). Đáng chú ý, sản phẩm item_idx=25982 nếu bỏ M² sẽ bị LightGBM xếp tận hạng #17 (rớt khỏi Top-10), nhưng nhờ M² chấm hạng #1 nên hệ thống Full v2 đã kéo lên hạng #3 và đoán trúng chính xác.")
    add_bullet(doc, "Trường hợp 2 — Khách hàng #368770 (Cứu các món định kỳ bị tụt hạng):", "Trúng 3/10 món thật; trong đó món item_idx=10074 (đã mua 11 lần) bị mô hình không M² đẩy xuống #9 còn món item_idx=25992 bị đẩy rớt ra #11. Nhờ tín hiệu đồng thuận đa nguồn + M², Full v2 kéo lên #2 và #8 giúp trúng cả hai.")
    add_bullet(doc, "Trường hợp 3 — Khách hàng #497987 (Tái xếp hạng chuẩn vị trí đầu bảng):", "Trúng 3/10 món ngay ở các vị trí đầu bảng (#1, #3, #4), phản ánh đúng khả năng tối ưu trực tiếp NDCG@10 của LambdaRank.")

    # =========================================================================
    # CHƯƠNG 6: DEMO OFFLINE BATCH SERVING VÀ VÒNG ĐỜI MLOPS
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 6. TRIỂN KHAI DEMO OFFLINE BATCH SERVING VÀ VÒNG ĐỜI MLOPS")

    add_h2(doc, "6.1. Kiến trúc Offline Batch Serving cho máy cấu hình thấp")
    add_body_p(
        doc,
        "Vì quá trình chấm điểm toàn bộ 69 triệu dòng ứng viên bằng LightGBM tốn hàng chục phút trên CPU, các hệ thống khuyến nghị thực tế không bao giờ chạy suy luận trực tiếp mô hình AI nặng mỗi khi khách hàng mở ứng dụng. Đồ án hiện thực hóa mô hình Offline Batch Pre-computation gồm 2 bước tách biệt:",
        indent=0.8,
    )
    add_bullet(doc, "Pha Offline (src/export_demo_bundle.py & Notebook 07):", "Chạy 1 lần sau khi chấm điểm tập Test, trích xuất 5,050 khách hàng thật phân tầng (3,705 khách Warm và 1,345 khách Cold) kèm hồ sơ, 10 sản phẩm mua gần nhất, Top-10 gợi ý chấm sẵn, nhãn giải thích lý do bằng tiếng Việt (Explainability Tags) và đáp án Ground Truth T02/2025 vào duy nhất 1 tệp SQLite đánh chỉ mục (concung_demo.db, dung lượng 14.5 MB).")
    add_bullet(doc, "Pha Online (demo/app.py — Streamlit):", "Giao diện chỉ thực hiện truy vấn chỉ mục (SQLite Index Lookup), không cần cài PyTorch, LightGBM hay GPU trên laptop demo. Thời gian phản hồi thực tế đo được dưới 10 mili-giây (< 10ms) với 3 tab chức năng: (1) Tra cứu 2 bảng song song Gợi ý Top-10 vs Thực tế Ground Truth (tô màu Xanh lá cho dòng khớp, Đỏ cho dòng không khớp) kèm nút chọn ngẫu nhiên minh bạch; (2) Biểu đồ tương tác 9 phương pháp & Feature Importance; (3) Kiểm chứng tương tác vòng đời MLOps.")

    add_h2(doc, "6.2. Hiện thực hóa Vòng đời Tự cải tiến MLOps (src/mlops_lifecycle.py)")
    add_body_p(
        doc,
        "Trong bán lẻ Mẹ & Bé, phân phối dữ liệu liên tục thay đổi theo mùa vụ, chương trình khuyến mãi, sản phẩm mới và quá trình lớn lên của trẻ. Để hệ thống không bị suy giảm hiệu năng theo thời gian, đồ án cài đặt vòng đời MLOps gọn nhẹ, minh bạch trong src/mlops_lifecycle.py (quản lý trạng thái bằng tệp registry.json) gồm 4 cơ chế đã kiểm thử thành công:",
        indent=0.8,
    )
    add_styled_table(
        doc,
        "Bảng 6.1. Các thành phần MLOps đã cài đặt và kiểm chứng trong src/mlops_lifecycle.py",
        ["Hàm / Thành phần", "Cơ chế hoạt động", "Kết quả kiểm chứng thực tế"],
        [
            ["check_drift()", "So sánh tỷ lệ Cold-start và Recall@10 kỳ mới so với mốc chuẩn (ngưỡng cảnh báo: Cold-start > +5% hoặc Recall giảm > 3%).", "Tự bật cờ retrain_triggered = True kèm lý do cụ thể khi tụt chất lượng."],
            ["evaluate_gate()", "Cổng kiểm duyệt Champion vs Challenger dựa trên thước đo chính NDCG@10 (≥ Champion) và ngưỡng bảo vệ Recall@10.", "Tự PROMOTE v2.0 (NDCG +0.00946) thay v1.0; tự REJECT bản lỗi v2.1-bad (-0.03808)."],
            ["register_candidate_model()", "Ghi nhận đầy đủ phiên bản, mốc dữ liệu, metrics, quyết định Gate vào registry.json và lưu kho bản Champion cũ (ARCHIVED).", "Đảm bảo 100% truy vết lịch sử và không bao giờ đưa mô hình kém lên Production."],
            ["rollback_champion()", "Khôi phục ngay lập tức phiên bản Champion gần nhất đã lưu kho trong 1 lệnh duy nhất.", "Chuyển đổi tức thì về v1.0-lgbm-binary và cập nhật trạng thái trong registry.json."],
        ],
        col_widths_cm=[4.2, 6.4, 5.4],
        font_size=9.5,
    )
    add_body_p(
        doc,
        "Các thành phần MLOps này được tích hợp trực tiếp vào Tab 3 của ứng dụng demo/app.py cho phép người dùng kéo thanh trượt giả lập trôi dữ liệu (Drift), bấm thử nạp mô hình ứng viên tốt/xấu và thực hiện Rollback trực quan ngay trên trình duyệt. Khi triển khai ở quy mô doanh nghiệp thực tế, khung lõi này có thể kết nối trực tiếp với Apache Airflow (lên lịch huấn luyện lại định kỳ hàng tháng), MLflow Tracking Server, Redis Cluster (lưu Cache Top-20 cho toàn bộ 4.57 triệu tài khoản) và hệ thống A/B Testing trực tuyến.",
        indent=0.8,
    )

    # =========================================================================
    # CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")

    add_h2(doc, "7.1. Tổng kết các kết quả đạt được")
    add_body_p(
        doc,
        "Đồ án đã hoàn thành toàn bộ mục tiêu đề ra từ khâu kỹ thuật dữ liệu lớn, nghiên cứu và cài đặt bài báo khoa học, xây dựng kiến trúc khuyến nghị Hai tầng nâng cấp, đánh giá thực nghiệm quy mô lớn cho tới đóng gói sản phẩm Demo và vòng đời MLOps:",
        indent=0.8,
    )
    add_bullet(doc, "Xử lý thành công dữ liệu thực tế quy mô lớn:", "Làm sạch 38.49 triệu giao dịch Con Cưng (6/6 Sanity Checks PASS), tối ưu huấn luyện M²-gp²t trên Sparse GPU nhanh gấp 7.5 lần và xử lý 70 triệu dòng × 44 đặc trưng chỉ trong 9.37 GB RAM.")
    add_bullet(doc, "Đạt kết quả vượt trội và được kiểm chứng chặt chẽ:", "Trên 100% tập Test độc lập 644,970 khách hàng (T02/2025), mô hình Two-Stage v2 FULL đạt Recall@10 = 29.63%, NDCG@10 = 28.10% (Warm Recall@10 = 36.17% — đoán trúng hơn 1/3 giỏ hàng; Cold Recall@10 = 4.96%). Ablation Study trên 9 phương pháp khẳng định sự kết hợp M² + Two-Stage LightGBM vượt +11.56% so với chỉ dùng bài báo gốc M² và vượt +16.95% so với chỉ dùng LightGBM không có M².")
    add_bullet(doc, "Sẵn sàng triển khai thực tiễn:", "Đóng gói ứng dụng Demo Offline Batch Serving (< 10ms, 14.5 MB) chạy mượt trên laptop cấu hình yếu cùng module vòng đời tự cải tiến MLOps (src/mlops_lifecycle.py).")

    add_h2(doc, "7.2. Hạn chế còn tồn tại")
    add_bullet(doc, "Chưa khai thác thông tin văn bản tên/mô tả sản phẩm:", "Các sản phẩm mới nhập kho chưa từng phát sinh lượt mua (Item Cold-start) hiện chưa có vector biểu diễn ngữ nghĩa để kết nối với lịch sử khách hàng.")
    add_bullet(doc, "Hành vi chuyển đổi độ tuổi bé mới được học ở mức giỏ hàng tổng hợp:", "M² và Item-CF đã nắm bắt tốt chuyển đổi giữa các sản phẩm phổ biến, nhưng chưa mô hình hóa rõ ràng chuỗi tuổi thực tế theo tháng của trẻ sơ sinh (0–3M → 3–6M → 6–12M).")
    add_bullet(doc, "Chưa có đánh giá trực tuyến (Online A/B Testing):", "Mọi đánh giá hiện thực hiện ngoại tuyến (Offline Evaluation) trên lịch sử tháng 02/2025, chưa đo trực tiếp tỷ lệ nhấp chuột (CTR) và chuyển đổi doanh thu (CVR) trên ứng dụng thật.")

    add_h2(doc, "7.3. Hướng phát triển tương lai")
    add_bullet(doc, "Mô hình hóa vòng đời độ tuổi bé bằng Transformer tuần tự:", "Bổ sung mô hình SASRec hoặc BERT4Rec vào Tầng 1 để học chính xác chuỗi chuyển đổi giai đoạn phát triển của bé (tã size S → M → L, sữa số 1 → số 2 → ăn dặm).")
    add_bullet(doc, "Giải quyết Item Cold-start bằng mô hình ngôn ngữ tiếng Việt (PhoBERT):", "Trích xuất embedding ngữ nghĩa từ tên, thành phần và mô tả sản phẩm giúp gợi ý ngay lập tức các mã hàng mới lên kệ.")
    add_bullet(doc, "Tổ hợp đa mô hình xếp hạng (Ranking Ensemble):", "Kết hợp điểm chuẩn hóa giữa LightGBM Binary (mạnh thứ hạng đầu bảng Warm), LightGBM LambdaRank (mạnh Recall & Cold-start) và CatBoost để nâng cao hơn nữa hiệu năng Tầng 2.")
    add_bullet(doc, "Hoàn thiện hạ tầng MLOps doanh nghiệp:", "Tích hợp Apache Airflow, MLflow Tracking, Redis Serving và chạy A/B Testing trực tuyến để khép kín vòng phản hồi người dùng thực tế.")

    # =========================================================================
    # TÀI LIỆU THAM KHẢO
    # =========================================================================
    add_chapter(doc, "TÀI LIỆU THAM KHẢO")
    refs = [
        "[1] B. Peng, Z. Ren, S. Parthasarathy, and X. Ning, \"M²: Mixed Models with Preferences, Popularities and Transitions for Next-Basket Recommendation,\" IEEE Transactions on Knowledge and Data Engineering (TKDE), vol. 35, no. 4, pp. 4033–4045, 2023.",
        "[2] G. Ke et al., \"LightGBM: A Highly Efficient Gradient Boosting Decision Tree,\" Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 3146–3154, 2017.",
        "[3] C. J. C. Burges, \"From RankNet to LambdaRank to LambdaMART: An Overview,\" Microsoft Research Technical Report MSR-TR-2010-82, 2010.",
        "[4] Y. Hu, Y. Koren, and C. Volinsky, \"Collaborative Filtering for Implicit Feedback Datasets,\" Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), pp. 263–272, 2008.",
        "[5] P. Covington, J. Adams, and E. Sargin, \"Deep Neural Networks for YouTube Recommendations,\" Proceedings of the 10th ACM Conference on Recommender Systems (RecSys), pp. 191–198, 2016.",
        "[6] B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, \"Item-Based Collaborative Filtering Recommendation Algorithms,\" Proceedings of the 10th International Conference on World Wide Web (WWW), pp. 285–295, 2001.",
        "[7] W.-C. Kang and J. McAuley, \"Self-Attentive Sequential Recommendation (SASRec),\" IEEE International Conference on Data Mining (ICDM), pp. 197–206, 2018.",
        "[8] D. Sculley et al., \"Hidden Technical Debt in Machine Learning Systems,\" Advances in Neural Information Processing Systems (NeurIPS), vol. 28, 2015.",
    ]
    for rtxt in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(rtxt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.color.rgb = TEXT_DARK

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Successfully generated {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")
    return OUT_DOCX


if __name__ == "__main__":
    build_report()
