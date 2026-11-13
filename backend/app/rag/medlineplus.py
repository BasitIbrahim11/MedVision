"""NIH/NLM MedlinePlus health topics (public domain).

``parse_topics_xml`` reads the bulk XML (https://medlineplus.gov/xml.html) for indexing.
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

from lxml import etree

from app.rag.sources import Document

_TAGS = re.compile(r"<[^>]+>")


def html_to_text(fragment: str) -> str:
    text = re.sub(r"</(p|li|h\d)>", "\n", fragment)
    text = re.sub(r"<li>", "- ", text)
    text = html.unescape(_TAGS.sub("", text))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _iso(us_date: str) -> str:
    try:
        return datetime.strptime(us_date, "%m/%d/%Y").date().isoformat()
    except ValueError:
        return ""


def parse_topics_xml(path: Path) -> list[Document]:
    root = etree.parse(str(path)).getroot()
    docs = []
    for t in root.findall("health-topic"):
        if t.get("language") != "English":
            continue
        summary = t.findtext("full-summary") or ""
        if not summary:
            continue
        also = [a.text for a in t.findall("also-called") if a.text]
        institute = t.findtext("primary-institute") or "National Library of Medicine"
        body = html_to_text(summary)
        header = t.get("title") + (f" (also called: {', '.join(also)})" if also else "")
        docs.append(
            Document(
                id=f"mplus:{t.get('id')}",
                source="medlineplus",
                title=t.get("title"),
                url=t.get("url"),
                published=_iso(t.get("date-created", "")),
                text=f"{header}\n{body}",
                journal=f"MedlinePlus ({institute.strip()})",
            )
        )
    return docs
