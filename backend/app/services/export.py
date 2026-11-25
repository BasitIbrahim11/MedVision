"""PDF (reportlab) and DOCX (python-docx) rendering of stored documents: imaging reports, treatment & clinical
management summaries and comparative analyses share one document structure (title, disclaimer, sections,
evidence)."""

from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

from docx import Document as Docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from fastapi import HTTPException
from fastapi.responses import Response
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TABLE_COLS = [
    ("finding", "Finding"),
    ("status", "Status"),
    ("score", "Score"),
    ("location", "Location"),
    ("urgency", "Urgency"),
    ("evidence", "Evidence"),
]


def _columns(sec: dict) -> list[tuple[str, str]]:
    """A section may declare its own table columns ([[key, header], ...]); older reports use TABLE_COLS."""
    return [tuple(c) for c in sec["columns"]] if sec.get("columns") else TABLE_COLS


def _inline(md: str) -> str:
    s = escape(md)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<i>\1</i>", s)
    return s


def _references(content: dict) -> list[dict]:
    return [e for e in content.get("evidence", []) if e.get("kind") in ("literature", "guideline")]


# --------------------------------------------------------------------------- PDF


def to_pdf(content: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=content.get("title", "MedVision report"),
    )
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#475569"))
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle(
        "h2", parent=ss["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0e7490"), spaceBefore=8
    )
    warn = ParagraphStyle("warn", parent=body, textColor=colors.HexColor("#9f1239"))
    flow = [
        Paragraph(escape(content.get("title", "MedVision report")), h1),
        Paragraph(
            f"Detail level: {content.get('detail')} · generated {content.get('generated_at', '')[:19]} UTC",
            small,
        ),
        Spacer(1, 4),
        Paragraph(f"<b>Important:</b> {escape(content.get('disclaimer', ''))}", warn),
        Spacer(1, 6),
    ]
    for sec in content.get("sections", []):
        title = sec["title"] + (
            " (AI-generated, evidence-verified)" if sec.get("source") == "generated" else ""
        )
        flow.append(Paragraph(escape(title), h2))
        if sec.get("table") is not None:
            cols = _columns(sec)
            rows = [[Paragraph(f"<b>{h}</b>", small) for _, h in cols]]
            for r in sec["table"]:
                rows.append(
                    [Paragraph(escape(str(r.get(k) if r.get(k) is not None else "")), small) for k, _ in cols]
                )
            if len(rows) == 1:
                flow.append(
                    Paragraph(escape(sec.get("empty", "No findings above the model thresholds.")), body)
                )
            else:
                t = Table(rows, colWidths=[174 * mm / len(cols)] * len(cols), repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ]
                    )
                )
                flow.append(t)
        bullets = []
        for line in sec.get("body", "").splitlines():
            if re.match(r"^\s*([-*]|\d+\.)\s+", line):
                bullets.append(ListItem(Paragraph(_inline(re.sub(r"^\s*([-*]|\d+\.)\s+", "", line)), body)))
                continue
            if bullets:
                flow.append(ListFlowable(bullets, bulletType="bullet", leftIndent=10))
                bullets = []
            if line.strip():
                flow.append(Paragraph(_inline(line.strip().lstrip("#").strip()), body))
        if bullets:
            flow.append(ListFlowable(bullets, bulletType="bullet", leftIndent=10))
    v = content.get("verification")
    if v:
        flow.append(Paragraph("Evidence verification", h2))
        flow.append(
            Paragraph(
                f"{v['supported']} supported, {v['weak']} weakly supported, {v['unsupported']} "
                f"unsupported statements. Evidence sufficiency: {content.get('sufficiency')}. "
                f"{escape(v['method'])}",
                small,
            )
        )
    refs = _references(content)
    if refs:
        flow.append(Paragraph("References", h2))
        for e in refs:
            date = f" ({e['published'][:10]})" if e.get("published") else ""
            link = (
                f' <link href="{escape(e["url"])}" color="blue">{escape(e["url"])}</link>'
                if e.get("url")
                else ""
            )
            flow.append(
                Paragraph(
                    f"[{e['id']}] {escape(e['title'])}. {escape(e.get('source', ''))}{date}. "
                    f"<i>{escape(e.get('strength_basis', ''))}</i>.{link}",
                    small,
                )
            )
    doc.build(flow)
    return buf.getvalue()


# --------------------------------------------------------------------------- DOCX


def _runs(par, md: str) -> None:
    for chunk in re.split(r"(\*\*.+?\*\*)", md):
        if chunk.startswith("**") and chunk.endswith("**"):
            par.add_run(chunk[2:-2]).bold = True
        elif chunk:
            par.add_run(re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", chunk))


def to_docx(content: dict) -> bytes:
    d = Docx()
    d.styles["Normal"].font.size = Pt(10)
    d.add_heading(content.get("title", "MedVision report"), level=0)
    p = d.add_paragraph(
        f"Detail level: {content.get('detail')} · generated {content.get('generated_at', '')[:19]} UTC"
    )
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    w = d.add_paragraph()
    r = w.add_run("Important: " + content.get("disclaimer", ""))
    r.font.color.rgb = RGBColor(0x9F, 0x12, 0x39)
    for sec in content.get("sections", []):
        d.add_heading(
            sec["title"] + (" (AI-generated, evidence-verified)" if sec.get("source") == "generated" else ""),
            level=2,
        )
        if sec.get("table") is not None:
            cols = _columns(sec)
            if not sec["table"]:
                d.add_paragraph(sec.get("empty", "No findings above the model thresholds."))
            else:
                t = d.add_table(rows=1, cols=len(cols))
                t.style = "Light Grid Accent 1"
                for cell, (_, h) in zip(t.rows[0].cells, cols, strict=True):
                    cell.text = h
                for row in sec["table"]:
                    cells = t.add_row().cells
                    for cell, (k, _) in zip(cells, cols, strict=True):
                        cell.text = "" if row.get(k) is None else str(row.get(k))
        for line in sec.get("body", "").splitlines():
            if not line.strip():
                continue
            if re.match(r"^\s*([-*]|\d+\.)\s+", line):
                _runs(d.add_paragraph(style="List Bullet"), re.sub(r"^\s*([-*]|\d+\.)\s+", "", line))
            else:
                _runs(d.add_paragraph(), line.strip().lstrip("#").strip())
    v = content.get("verification")
    if v:
        d.add_heading("Evidence verification", level=2)
        d.add_paragraph(
            f"{v['supported']} supported, {v['weak']} weakly supported, {v['unsupported']} unsupported "
            f"statements. Evidence sufficiency: {content.get('sufficiency')}. {v['method']}"
        )
    refs = _references(content)
    if refs:
        d.add_heading("References", level=2)
        for e in refs:
            date = f" ({e['published'][:10]})" if e.get("published") else ""
            d.add_paragraph(f"[{e['id']}] {e['title']}. {e.get('source', '')}{date}. {e.get('url') or ''}")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- shared entry points

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def render(content: dict, fmt: str) -> tuple[bytes, str]:
    if fmt == "pdf":
        return to_pdf(content), "application/pdf"
    if fmt == "docx":
        return to_docx(content), DOCX_MIME
    raise HTTPException(400, "format must be pdf or docx")


def attachment(data: bytes, mime: str, filename: str) -> Response:
    return Response(
        data, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


TREATMENT_DISCLAIMER = (
    "Educational, guideline-based clinical management information for the findings of one image. It does not "
    "prescribe: medicines, doses and treatment decisions for an individual patient need a qualified clinician."
)
COMPARISON_DISCLAIMER = (
    "Automated comparison of two images for clinician review. Changes are stated only where the images support "
    "them; it is not a diagnosis and does not replace a radiologist's comparison."
)


def treatment_document(brief, study_title: str) -> dict:
    c = brief.content or {}
    sections = list(c.get("sections", []))
    if c.get("no_abnormality"):
        sections = [{"title": "Summary", "body": f"{c.get('message', '')}\n\n{c.get('note', '')}"}]
    findings = "; ".join(f.get("name", "") for f in c.get("findings", []) if f.get("name"))
    head = [
        {
            "title": "Study and findings",
            "body": f"- Study: {study_title}\n- Findings addressed: {findings or brief.condition}",
        }
    ]
    if brief.reviewed_by:
        head[0]["body"] += f"\n- Reviewed by {brief.reviewed_by}" + (
            f": {brief.review_note}" if brief.review_note else ""
        )
    return {
        "title": f"Treatment & clinical management: {brief.condition}",
        "detail": brief.detail,
        "generated_at": brief.created_at.isoformat(),
        "disclaimer": c.get("safety_notice") or TREATMENT_DISCLAIMER,
        "sections": head + [dict(s, source="generated") for s in sections],
        "evidence": c.get("evidence", []),
        "verification": c.get("verification"),
        "sufficiency": c.get("sufficiency"),
    }


def comparison_document(cmp) -> dict:
    r = cmp.result or {}
    names = [f"{chr(65 + i)}: {a['title']} ({a['modality']})" for i, a in enumerate(r.get("analyses", []))]
    narrative = r.get("narrative") or {}
    sections = [s for s in r.get("report", []) if s.get("title") != "Comparability"]
    measured = [
        {
            "item": ch["item"],
            "a": "" if ch.get("prior") is None else ch["prior"],
            "b": "" if ch.get("current") is None else ch["current"],
            "unit": ch.get("unit", ""),
            "change": ch.get("trend") if ch.get("trend") not in (None, "", "stable") else ch.get("change"),
        }
        for p in r.get("pairs", [])
        for ch in p.get("changes", [])
        if ch.get("kind") == "quantitative"
    ]
    if measured:
        sections.append(
            {
                "title": "Measurements",
                "columns": [
                    ["item", "Measurement"],
                    ["a", "Image A"],
                    ["b", "Image B"],
                    ["unit", "Unit"],
                    ["change", "Change"],
                ],
                "table": measured,
            }
        )
    if narrative.get("answer"):
        sections.append({"title": "Comparative analysis", "body": narrative["answer"], "source": "generated"})
    elif r.get("reason"):
        sections.append({"title": "Comparative analysis", "body": r["reason"]})
    return {
        "title": "Comparative analysis: " + " vs ".join(names),
        "detail": cmp.detail,
        "generated_at": cmp.created_at.isoformat(),
        "disclaimer": COMPARISON_DISCLAIMER,
        "sections": sections,
        "evidence": narrative.get("evidence", []),
        "verification": narrative.get("verification"),
        "sufficiency": narrative.get("evidence_sufficiency"),
    }
