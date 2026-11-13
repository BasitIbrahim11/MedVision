"""openFDA drug label lookup (public domain FDA structured product labeling).

Only regulatory text is returned (indications, boxed warning, contraindications,
warnings); dosage sections are deliberately not requested.
"""

from __future__ import annotations

import httpx

from app.rag.sources import Document

URL = "https://api.fda.gov/drug/label.json"
FIELDS = ("indications_and_usage", "boxed_warning", "contraindications", "warnings_and_cautions", "warnings")


def label(generic_name: str) -> Document | None:
    name = generic_name.strip().lower()
    params = {"search": f'openfda.generic_name:"{name}"', "limit": 1}
    try:
        r = httpx.get(URL, params=params, timeout=20)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    results = r.json().get("results", [])
    if not results:
        return None
    lab = results[0]
    parts = []
    for f in FIELDS:
        if lab.get(f):
            text = " ".join(lab[f])[:900]
            parts.append(f"{f.replace('_', ' ').capitalize()}: {text}")
    if not parts:
        return None
    set_id = lab.get("set_id", "")
    eff = lab.get("effective_time", "")
    published = f"{eff[:4]}-{eff[4:6]}-{eff[6:8]}" if len(eff) == 8 else ""
    brand = ", ".join(lab.get("openfda", {}).get("brand_name", [])[:3])
    return Document(
        id=f"fda:{set_id}",
        source="openfda",
        title=f"FDA drug label: {name}" + (f" ({brand})" if brand else ""),
        url=f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}"
        if set_id
        else "https://open.fda.gov",
        published=published,
        text="\n".join(parts),
        journal="U.S. FDA (openFDA / DailyMed)",
    )
