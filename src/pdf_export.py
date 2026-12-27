"""PDF export for NexusAI research reports.

The PDF is built from the same final report content used by the Markdown
download. Full claim-level verification records from the saved result are
added so that classifications, rationales, evidence excerpts, and source
URLs are readable in the exported document.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PDF_FILENAME = "nexusai_research_report.pdf"
PDF_MIME_TYPE = "application/pdf"

_FONT_FAMILY = "NexusSans"
# Prefer a TrueType font with broad Unicode coverage; fall back to the
# built-in PDF fonts (WinAnsi) when no system font is available.
_FONT_FILES = (
    (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/ariali.ttf",
        "C:/Windows/Fonts/arialbi.ttf",
    ),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ),
    (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    ),
)
_FALLBACK_FONTS = (
    "Helvetica",
    "Helvetica-Bold",
    "Helvetica-Oblique",
    "Helvetica-BoldOblique",
)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*")
_CITATION_LABEL_PATTERN = re.compile(r"^\[?\d+\]?$")
_ORDERED_ITEM_PATTERN = re.compile(r"^(\d+)\.\s+(.*)$")
_BULLET_PATTERN = re.compile(r"^(\s*)-\s+(.*)$")
_SEPARATOR_CELL_PATTERN = re.compile(r"^:?-{2,}:?$")
_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")

_LINK_COLOR = "#1d4ed8"
_MUTED_COLOR = "#475569"
_HEADING_COLOR = "#111827"
_BODY_COLOR = "#1f2937"
_EXCERPT_BACKGROUND = colors.HexColor("#f3f4f6")
_SURFACE_BACKGROUND = colors.HexColor("#f8fafc")
_BORDER_COLOR = colors.HexColor("#cbd5e1")

_STATUS_LABELS = {
    "verified": ("VERIFIED", "#166534"),
    "contradicted": ("CONTRADICTED", "#991b1b"),
    "unsupported": ("INSUFFICIENT EVIDENCE", "#92400e"),
    "insufficient_evidence": ("INSUFFICIENT EVIDENCE", "#92400e"),
}
_NOT_ADJUDICATED_LABEL = ("NOT ADJUDICATED", _MUTED_COLOR)


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, str, str, str, bool]:
    """Register a Unicode TrueType font family when available."""
    names = (
        _FONT_FAMILY,
        f"{_FONT_FAMILY}-Bold",
        f"{_FONT_FAMILY}-Italic",
        f"{_FONT_FAMILY}-BoldItalic",
    )
    for files in _FONT_FILES:
        paths = [Path(item) for item in files]
        if not all(path.is_file() for path in paths):
            continue
        try:
            for name, path in zip(names, paths, strict=True):
                if name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(name, str(path)))
            pdfmetrics.registerFontFamily(
                _FONT_FAMILY,
                normal=names[0],
                bold=names[1],
                italic=names[2],
                boldItalic=names[3],
            )
        except Exception:  # noqa: BLE001, S112 - try the next font candidate
            continue
        return (*names, True)
    return (*_FALLBACK_FONTS, False)


@lru_cache(maxsize=1)
def _supported_codepoints() -> frozenset[int]:
    """Return code points the registered TrueType font can actually render."""
    fonts = _fonts()
    if not fonts[4]:
        return frozenset()
    try:
        face = pdfmetrics.getFont(fonts[0]).face
        mapping = getattr(face, "charToGlyph", None)
        if isinstance(mapping, dict):
            return frozenset(int(code) for code, glyph in mapping.items() if glyph)
    except Exception:  # noqa: BLE001 - unknown coverage keeps text unchanged
        return frozenset()
    return frozenset()


def _text(value: object, unicode_fonts: bool) -> str:
    """Return printable text, replacing glyphs the selected font cannot encode."""
    text = _CONTROL_CHARS.sub("", "" if value is None else str(value))
    text = text.replace("\t", " ")
    if not unicode_fonts:
        return text.encode("cp1252", errors="replace").decode("cp1252")
    supported = _supported_codepoints()
    if not supported:
        return text
    return "".join(ch if ch.isspace() or ord(ch) in supported else "?" for ch in text)


def _plain(value: object, fonts: tuple[str, str, str, str, bool]) -> str:
    """Escape text for use inside a ReportLab Paragraph."""
    return escape(_text(value, fonts[4])).replace("\n", " ")


def _format_plain(value: str, fonts: tuple[str, str, str, str, bool]) -> str:
    escaped = _plain(value, fonts)
    return _BOLD_PATTERN.sub(r"<b>\1</b>", escaped)


def _inline(
    value: object,
    fonts: tuple[str, str, str, str, bool],
    *,
    show_urls: bool = True,
) -> str:
    """Convert simple inline Markdown (links and bold) to Paragraph markup."""
    text = _text(value, fonts[4]).replace("\n", " ")
    parts: list[str] = []
    position = 0
    for match in _LINK_PATTERN.finditer(text):
        parts.append(_format_plain(text[position : match.start()], fonts))
        label = match.group(1)
        url = match.group(2)
        safe_url = escape(url, {'"': "&quot;"})
        label_markup = _format_plain(label, fonts)
        if _CITATION_LABEL_PATTERN.match(label.strip()):
            parts.append(
                f'<link href="{safe_url}" color="{_LINK_COLOR}">{label_markup}</link>'
            )
        elif show_urls:
            url_markup = _plain(url, fonts)
            parts.append(
                f'<link href="{safe_url}" color="{_LINK_COLOR}">'
                f"<u>{label_markup}</u></link> "
                f'<font size="7.5" color="{_MUTED_COLOR}">{url_markup}</font>'
            )
        else:
            parts.append(label_markup)
        position = match.end()
    parts.append(_format_plain(text[position:], fonts))
    return "".join(parts)


def _make_styles(
    fonts: tuple[str, str, str, str, bool],
) -> dict[str, ParagraphStyle]:
    regular, bold, italic = fonts[0], fonts[1], fonts[2]
    body = ParagraphStyle(
        "PdfBody",
        fontName=regular,
        fontSize=10,
        leading=14.4,
        textColor=colors.HexColor(_BODY_COLOR),
        spaceAfter=5,
        splitLongWords=1,
    )
    return {
        "title": ParagraphStyle(
            "PdfTitle",
            fontName=bold,
            fontSize=20,
            leading=25,
            textColor=colors.HexColor(_HEADING_COLOR),
            spaceAfter=2,
            splitLongWords=1,
        ),
        "subtitle": ParagraphStyle(
            "PdfSubtitle",
            fontName=regular,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor(_MUTED_COLOR),
            spaceAfter=7,
        ),
        "question_label": ParagraphStyle(
            "PdfQuestionLabel",
            fontName=bold,
            fontSize=7.6,
            leading=10,
            textColor=colors.HexColor(_MUTED_COLOR),
            spaceAfter=3,
        ),
        "question": ParagraphStyle(
            "PdfQuestion",
            fontName=regular,
            fontSize=10.5,
            leading=14.8,
            textColor=colors.HexColor(_HEADING_COLOR),
            splitLongWords=1,
        ),
        "h2": ParagraphStyle(
            "PdfH2",
            fontName=bold,
            fontSize=13.5,
            leading=17.5,
            textColor=colors.HexColor(_HEADING_COLOR),
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=1,
            splitLongWords=1,
        ),
        "h3": ParagraphStyle(
            "PdfH3",
            fontName=bold,
            fontSize=11,
            leading=14.5,
            textColor=colors.HexColor(_BODY_COLOR),
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=1,
            splitLongWords=1,
        ),
        "body": body,
        "bullet": ParagraphStyle(
            "PdfBullet",
            parent=body,
            leftIndent=14,
            bulletIndent=2,
            spaceAfter=3.5,
        ),
        "bullet_nested": ParagraphStyle(
            "PdfBulletNested",
            parent=body,
            fontName=regular,
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor(_MUTED_COLOR),
            leftIndent=30,
            bulletIndent=18,
            spaceAfter=2.5,
        ),
        "ordered": ParagraphStyle(
            "PdfOrdered",
            parent=body,
            leftIndent=20,
            bulletIndent=2,
            spaceAfter=3.5,
        ),
        "cell": ParagraphStyle(
            "PdfCell",
            fontName=regular,
            fontSize=8.4,
            leading=11,
            textColor=colors.HexColor(_BODY_COLOR),
            splitLongWords=1,
        ),
        "cell_header": ParagraphStyle(
            "PdfCellHeader",
            fontName=bold,
            fontSize=8.4,
            leading=11,
            textColor=colors.white,
            splitLongWords=1,
        ),
        "claim": ParagraphStyle(
            "PdfClaim",
            fontName=regular,
            fontSize=10,
            leading=14.2,
            textColor=colors.HexColor(_HEADING_COLOR),
            spaceBefore=9,
            spaceAfter=3.5,
            splitLongWords=1,
        ),
        "meta": ParagraphStyle(
            "PdfMeta",
            fontName=regular,
            fontSize=8.9,
            leading=12.4,
            textColor=colors.HexColor(_BODY_COLOR),
            spaceAfter=3,
            splitLongWords=1,
        ),
        "excerpt": ParagraphStyle(
            "PdfExcerpt",
            fontName=italic,
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor(_BODY_COLOR),
            leftIndent=8,
            rightIndent=4,
            backColor=_EXCERPT_BACKGROUND,
            borderColor=colors.HexColor("#d1d5db"),
            borderWidth=0.5,
            borderPadding=5,
            spaceBefore=3,
            spaceAfter=6,
            splitLongWords=1,
        ),
        "note": ParagraphStyle(
            "PdfNote",
            fontName=regular,
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor("#78350f"),
            backColor=colors.HexColor("#fef3c7"),
            borderColor=colors.HexColor("#fcd34d"),
            borderWidth=0.5,
            borderPadding=5,
            spaceBefore=3,
            spaceAfter=8,
            splitLongWords=1,
        ),
        "metric_label": ParagraphStyle(
            "PdfMetricLabel",
            fontName=bold,
            fontSize=8,
            leading=10.5,
            textColor=colors.HexColor(_MUTED_COLOR),
            alignment=1,
        ),
        "metric_value": ParagraphStyle(
            "PdfMetricValue",
            fontName=bold,
            fontSize=15,
            leading=19,
            textColor=colors.HexColor(_HEADING_COLOR),
            alignment=1,
        ),
    }


def _split_markdown_sections(
    markdown: str,
) -> tuple[str | None, list[tuple[str, list[str]]]]:
    """Split the final report Markdown into its title and named sections."""
    title: str | None = None
    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_title, current_lines
        if current_title is not None:
            sections.append((current_title, current_lines))
        current_title = None
        current_lines = []

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            continue
        if line.startswith("# "):
            flush()
            heading = line[2:].strip()
            if title is None:
                title = heading
            else:
                current_title = heading
            continue
        if current_title is None:
            preamble.append(line)
        else:
            current_lines.append(line)
    flush()
    if not sections and any(line.strip() for line in preamble):
        sections.append(("Report", preamble))
    return title, sections


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 2 and stripped.startswith("|") and stripped.endswith("|")


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(
        _SEPARATOR_CELL_PATTERN.fullmatch(cell) for cell in cells
    )


def _build_table(
    rows: list[list[str]],
    styles: dict[str, ParagraphStyle],
    fonts: tuple[str, str, str, str, bool],
    width: float,
) -> Table:
    columns = max(len(row) for row in rows)
    column_width = width / columns
    data = []
    for index, row in enumerate(rows):
        cells = (row + [""] * columns)[:columns]
        cell_style = styles["cell_header"] if index == 0 else styles["cell"]
        data.append(
            [
                Paragraph(_inline(cell, fonts, show_urls=False), cell_style)
                for cell in cells
            ]
        )
    table = Table(
        data,
        colWidths=[column_width] * columns,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, _SURFACE_BACKGROUND],
                ),
            ]
        )
    )
    return table


def _markdown_flowables(
    lines: list[str],
    styles: dict[str, ParagraphStyle],
    fonts: tuple[str, str, str, str, bool],
    width: float,
) -> list:
    """Convert report section Markdown lines into PDF flowables."""
    flowables: list = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            text = " ".join(paragraph_lines)
            flowables.append(Paragraph(_inline(text, fonts), styles["body"]))
            paragraph_lines.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if _is_table_line(stripped):
            flush_paragraph()
            rows: list[list[str]] = []
            while index < len(lines) and _is_table_line(lines[index]):
                cells = _table_cells(lines[index])
                if not _is_separator_row(cells):
                    rows.append(cells)
                index += 1
            if rows:
                flowables.append(_build_table(rows, styles, fonts, width))
                flowables.append(Spacer(1, 6))
            continue

        heading = _HEADING_PATTERN.match(stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            style = styles["h2"] if level <= 2 else styles["h3"]
            flowables.append(Paragraph(_plain(heading.group(2), fonts), style))
            index += 1
            continue

        bullet = _BULLET_PATTERN.match(line)
        if bullet:
            flush_paragraph()
            nested = len(bullet.group(1).expandtabs(2)) >= 2
            style = styles["bullet_nested"] if nested else styles["bullet"]
            flowables.append(
                Paragraph(
                    _inline(bullet.group(2), fonts),
                    style,
                    bulletText="•",
                )
            )
            index += 1
            continue

        ordered = _ORDERED_ITEM_PATTERN.match(stripped)
        if ordered:
            flush_paragraph()
            item = Paragraph(
                _inline(ordered.group(2), fonts),
                styles["ordered"],
                bulletText=f"{ordered.group(1)}.",
            )
            flowables.append(item)
            index += 1
            continue

        paragraph_lines.append(stripped)
        index += 1
    flush_paragraph()
    return flowables


def _claim_label(claim: dict, not_adjudicated: bool) -> tuple[str, str]:
    if not_adjudicated or claim.get("adjudication_status") == "not_adjudicated":
        return _NOT_ADJUDICATED_LABEL
    status = str(claim.get("status") or "").casefold()
    return _STATUS_LABELS.get(status, (status.upper() or "UNKNOWN", _MUTED_COLOR))


def _verification_counts(claims: list[dict], not_adjudicated: bool) -> dict[str, int]:
    if not_adjudicated:
        return {
            "verified": 0,
            "contradicted": 0,
            "insufficient": 0,
            "not_adjudicated": len(claims),
        }
    counter: Counter[str] = Counter()
    for claim in claims:
        if claim.get("adjudication_status") == "not_adjudicated":
            counter["not_adjudicated"] += 1
            continue
        status = str(claim.get("status") or "").casefold()
        if status in {"verified", "contradicted"}:
            counter[status] += 1
        elif status in {"unsupported", "insufficient_evidence"}:
            counter["insufficient"] += 1
    return {
        "verified": counter["verified"],
        "contradicted": counter["contradicted"],
        "insufficient": counter["insufficient"],
        "not_adjudicated": counter["not_adjudicated"],
    }


def _verification_is_unadjudicated(verification: dict, claims: list[dict]) -> bool:
    if verification.get("execution_status") == "not_adjudicated":
        return True
    return any(
        isinstance(claim.get("rationale"), str)
        and (
            "verification was unavailable" in claim["rationale"].casefold()
            or "verification was not adjudicated" in claim["rationale"].casefold()
        )
        for claim in claims
    )


def _metrics_table(
    counts: dict[str, int],
    styles: dict[str, ParagraphStyle],
    width: float,
) -> Table:
    labels = ("Verified", "Contradicted", "Insufficient evidence", "Not adjudicated")
    values = (
        counts["verified"],
        counts["contradicted"],
        counts["insufficient"],
        counts["not_adjudicated"],
    )
    data = [
        [Paragraph(label, styles["metric_label"]) for label in labels],
        [Paragraph(str(value), styles["metric_value"]) for value in values],
    ]
    table = Table(data, colWidths=[width / len(labels)] * len(labels), hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _SURFACE_BACKGROUND),
                ("BOX", (0, 0), (-1, -1), 0.5, _BORDER_COLOR),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _verification_flowables(
    result: dict,
    styles: dict[str, ParagraphStyle],
    fonts: tuple[str, str, str, str, bool],
    width: float,
) -> list:
    """Build full claim-level verification details from the saved result."""
    verification = result.get("verification")
    if not isinstance(verification, dict):
        verification = {}
    raw_claims = verification.get("claims")
    claims = [
        claim
        for claim in (raw_claims if isinstance(raw_claims, list) else [])
        if isinstance(claim, dict)
    ]
    flowables: list = []
    if not claims:
        flowables.append(Paragraph("No claims were generated.", styles["body"]))
        return flowables

    not_adjudicated = _verification_is_unadjudicated(verification, claims)
    if not_adjudicated:
        category = _text(verification.get("failure_category") or "", fonts[4])
        detail = f" Recorded failure category: {escape(category)}." if category else ""
        flowables.append(
            Paragraph(
                "Verification did not complete. Claims are not adjudicated; this "
                f"does not mean they lack supporting evidence.{detail}",
                styles["note"],
            )
        )
    flowables.append(
        _metrics_table(_verification_counts(claims, not_adjudicated), styles, width)
    )
    flowables.append(Spacer(1, 4))

    source_titles: dict[str, str] = {}
    raw_sources = result.get("sources")
    for source in raw_sources if isinstance(raw_sources, list) else []:
        if isinstance(source, dict) and isinstance(source.get("url"), str):
            title = _text(source.get("title") or "", fonts[4]).strip()
            if title:
                source_titles[source["url"]] = title

    for claim in claims:
        label, color = _claim_label(claim, not_adjudicated)
        claim_text = _text(claim.get("claim") or "", fonts[4]).strip()
        rationale = _text(claim.get("rationale") or "", fonts[4]).strip()
        excerpt = _text(claim.get("evidence_excerpt") or "", fonts[4]).strip()
        raw_urls = claim.get("source_urls")
        urls = list(
            dict.fromkeys(
                url.strip()
                for url in (raw_urls if isinstance(raw_urls, list) else [])
                if isinstance(url, str) and url.strip()
            )
        )

        block: list = [
            Paragraph(
                f'<font color="{color}"><b>{label}</b></font>&nbsp;&nbsp;'
                f"{_plain(claim_text, fonts)}",
                styles["claim"],
            )
        ]
        if rationale:
            block.append(
                Paragraph(
                    f"<b>Rationale:</b> {_plain(rationale, fonts)}",
                    styles["meta"],
                )
            )
        if excerpt:
            block.append(Paragraph("<b>Evidence excerpt</b>", styles["meta"]))
            block.append(Paragraph(f"“{_plain(excerpt, fonts)}”", styles["excerpt"]))
        if urls:
            block.append(Paragraph("<b>Sources</b>", styles["meta"]))
            for url in urls:
                safe_url = escape(url, {'"': "&quot;"})
                url_markup = _plain(url, fonts)
                title = source_titles.get(url)
                if title:
                    link = (
                        f'<link href="{safe_url}" color="{_LINK_COLOR}">'
                        f"<u>{_plain(title, fonts)}</u></link>"
                    )
                else:
                    link = (
                        f'<link href="{safe_url}" color="{_LINK_COLOR}">'
                        f"<u>{url_markup}</u></link>"
                    )
                display_url = (
                    f' — <font size="8" color="{_MUTED_COLOR}">{url_markup}</font>'
                    if title
                    else ""
                )
                block.append(Paragraph(f"{link}{display_url}", styles["meta"]))
        else:
            block.append(
                Paragraph(
                    "No retrieved source URL was associated with this claim.",
                    styles["meta"],
                )
            )
        block.append(Spacer(1, 7))

        # Keep short claims together; allow long records to split across pages.
        estimated_size = len(claim_text) + len(rationale) + len(excerpt)
        estimated_size += sum(len(url) for url in urls)
        if estimated_size < 1200:
            flowables.append(KeepTogether(block))
        else:
            flowables.extend(block)
    return flowables


class _NumberedCanvas(pdf_canvas.Canvas):
    """Canvas that adds 'Page X of Y' footers after the page count is known."""

    def __init__(self, *args, fonts=None, **kwargs):
        self._fonts = fonts or _fonts()
        self._saved_page_states: list[dict] = []
        super().__init__(*args, **kwargs)

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        page_count = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(page_count)
            super().showPage()
        super().save()

    def _draw_footer(self, page_count: int) -> None:
        width, _height = self._pagesize
        self.saveState()
        self.setStrokeColor(_BORDER_COLOR)
        self.setLineWidth(0.5)
        self.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
        self.setFont(self._fonts[0], 8)
        self.setFillColor(colors.HexColor("#64748b"))
        self.drawString(18 * mm, 9.5 * mm, "NexusAI research report")
        self.drawRightString(
            width - 18 * mm,
            9.5 * mm,
            f"Page {self._pageNumber} of {page_count}",
        )
        self.restoreState()


def _canvas_maker(fonts: tuple[str, str, str, str, bool]):
    def maker(*args, **kwargs):
        return _NumberedCanvas(*args, fonts=fonts, **kwargs)

    return maker


def _question_box(
    question: str,
    styles: dict[str, ParagraphStyle],
    width: float,
) -> Table:
    table = Table(
        [
            [Paragraph("RESEARCH QUESTION", styles["question_label"])],
            [Paragraph(question, styles["question"])],
        ],
        colWidths=[width],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _SURFACE_BACKGROUND),
                ("BOX", (0, 0), (-1, -1), 0.6, _BORDER_COLOR),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 0),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
            ]
        )
    )
    return table


def build_report_pdf(result: dict) -> bytes:
    """Build a PDF from the same final report content used by Markdown export."""
    if not isinstance(result, dict):
        raise TypeError("Research result must be a mapping.")
    report = result.get("report")
    if not isinstance(report, dict):
        report = {}
    fonts = _fonts()
    unicode_fonts = fonts[4]
    styles = _make_styles(fonts)

    markdown = _text(report.get("markdown") or "", unicode_fonts)
    markdown_title, sections = _split_markdown_sections(markdown)
    if not sections:
        raw_sections = report.get("sections")
        if isinstance(raw_sections, list):
            sections = [
                (
                    _text(item.get("title") or "Report", unicode_fonts),
                    _text(item.get("content") or "", unicode_fonts).splitlines(),
                )
                for item in raw_sections
                if isinstance(item, dict)
            ]
    if not sections and markdown.strip():
        sections = [("Report", markdown.splitlines())]

    raw_title = (
        _text(report.get("title") or "", unicode_fonts).strip()
        or _text(markdown_title or "", unicode_fonts).strip()
        or "NexusAI Research Report"
    )
    query = _text(result.get("query") or "", unicode_fonts).strip()
    status = _text(result.get("status") or "", unicode_fonts).strip()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=22 * mm,
        title=raw_title,
        author="NexusAI",
        subject="NexusAI research report",
    )
    width = document.width

    story: list = [
        Paragraph(escape(raw_title), styles["title"]),
        Paragraph("NexusAI research report", styles["subtitle"]),
    ]
    question = query or raw_title
    story.append(_question_box(escape(question), styles, width))
    story.append(Spacer(1, 6))
    if status:
        story.append(
            Paragraph(
                f"<b>Run status:</b> {escape(status.replace('_', ' '))}",
                styles["meta"],
            )
        )

    details_added = False
    for section_title, lines in sections:
        story.append(
            Paragraph(escape(_text(section_title, unicode_fonts)), styles["h2"])
        )
        story.extend(_markdown_flowables(lines, styles, fonts, width))
        if "verification" in section_title.casefold():
            story.append(Paragraph("Claim Verification Details", styles["h3"]))
            story.extend(_verification_flowables(result, styles, fonts, width))
            details_added = True

    if not details_added:
        story.append(Paragraph("Claim Verification Details", styles["h2"]))
        story.extend(_verification_flowables(result, styles, fonts, width))

    if len(story) <= 4 and not sections:
        story.append(
            Paragraph(
                "No report content was available for this result.", styles["body"]
            )
        )

    document.build(story, canvasmaker=_canvas_maker(fonts))
    return buffer.getvalue()
