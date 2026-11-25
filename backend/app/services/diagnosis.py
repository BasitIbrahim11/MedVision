"""Disease Diagnosis view: imaging findings -> supporting evidence (localised abnormalities) -> explanation.

Everything is a re-arrangement of stored analysis outputs in clinical language (app.agent.clinical) plus curated
reference text (services.abnormality_info). An abnormality is listed only when it points at a genuine
localisation (detection box, segmentation mask or tile-classification region) - never at an attention map.
Technical provenance (component, raw score, threshold, measured performance) is returned separately so the
interface can keep it behind a "technical details" disclosure.
"""

from __future__ import annotations

from app.agent import clinical
from app.ai import registry
from app.db_models import Analysis, Study
from app.services import abnormality_info

STATUS_ORDER = {"suspected": 0, "present": 0, "indeterminate": 1, "not_detected": 2}
NO_ABNORMALITY = "No abnormality identified by the available analysis"
LEGACY_INFO = {"bbox3d": "ct:nodule", "Tumour sub-regions": "mr:Enhancing tumour"}


def _model_name(model_id: str) -> str:
    try:
        return registry.card(model_id)["name"]
    except KeyError:
        return model_id


def legacy_abnormalities(result: dict) -> list[dict]:
    """Analyses made before abnormality records existed: derive them from the genuine localisations each finding
    already references (the stored boxes/masks are the real model outputs; only the record is new)."""
    locs = {loc["id"]: loc for loc in result.get("localizations", [])}
    out = []
    for f in result.get("findings", []):
        if f["status"] == "not_detected":
            continue
        ids = []
        for lid in f.get("localization_ids", []):
            loc = locs.get(lid)
            if loc is None or loc["source"] == "attribution" or loc.get("label") == "Thoracic anatomy":
                continue
            aid = f"A{len(out) + 1}"
            ids.append(aid)
            out.append(
                {
                    "id": aid,
                    "finding_id": f["id"],
                    "label": loc["label"],
                    "series_id": loc["series_id"],
                    "model_id": loc["model_id"],
                    "source": loc["source"],
                    "localization_id": lid,
                    "mask_value": None,
                    "box": loc.get("box"),
                    "slices": loc.get("slices"),
                    "location": f.get("location", ""),
                    "location_basis": f.get("location_basis", ""),
                    "size": "",
                    "score": loc.get("score"),
                    "metrics": {},
                    "characteristics": "",
                    "description": loc.get("description", ""),
                    "info_key": LEGACY_INFO.get(loc["kind"]) or LEGACY_INFO.get(loc["label"]),
                }
            )
        f["abnormality_ids"] = ids
    return out


def _main_region(items: list[dict]) -> str | None:
    """The single most significant region of a finding: the largest measured one, else the highest-scoring."""
    if not items:
        return None

    def size(x: dict) -> float:
        m = x.get("metrics") or {}
        return float(m.get("volume_ml") or m.get("area_cm2") or m.get("diameter_mm") or m.get("area_px") or 0)

    return max(items, key=lambda x: (size(x), x.get("score") or 0))["id"]


def _characteristics(x: dict | None) -> list[str]:
    if not x:
        return []
    out = []
    if x.get("location"):
        out.append(f"Location: {x['location']}")
    if x.get("size"):
        out.append(f"Size: {x['size']}")
    if x.get("characteristics"):
        out.append(f"Appearance: {x['characteristics']}")
    return out


def diagnosis_view(a: Analysis, study: Study, technical: bool = False) -> dict:
    from app.pipeline.analyze import PIPELINE_VERSION
    from app.pipeline.cxr_handler import NOT_ASSESSED

    r = dict(a.result or {})
    r["findings"] = [dict(f) for f in r.get("findings", [])]
    if "abnormalities" not in r:
        r["abnormalities"] = legacy_abnormalities(r)
    reviews = a.reviews or {}
    locs = {loc["id"]: loc for loc in r.get("localizations", [])}
    abns = {x["id"]: x for x in r["abnormalities"]}
    visible = [f for f in r["findings"] if not clinical.is_secondary(f)]
    positives = [f for f in visible if f["status"] != "not_detected"]
    negatives = [f for f in visible if f["status"] == "not_detected"]

    groups: dict[tuple[str, str], list[dict]] = {}  # several instances of one finding (e.g. CT nodules)
    for f in positives:
        groups.setdefault((f["label"], f["model_id"]), []).append(f)

    cards = []
    for (_label, model_id), fs in groups.items():
        lead = min(fs, key=lambda f: (STATUS_ORDER[f["status"]], -(f.get("score") or 0)))
        items = []
        for aid in dict.fromkeys(aid for f in fs for aid in f.get("abnormality_ids", [])):
            x = abns.get(aid)
            loc = locs.get(x["localization_id"], {}) if x else {}
            if x is None or loc.get("source") == "attribution":  # never present attention maps as locations
                continue
            items.append(
                {
                    **{
                        k: v
                        for k, v in x.items()
                        if technical or k not in ("score", "model_id", "description")
                    },
                    "label": clinical.region_label(x),
                    "localization": {"kind": loc.get("kind"), "source": loc.get("source")},
                    "info": abnormality_info.get(x["info_key"]) if x.get("info_key") else None,
                }
            )
        states = {clinical.review_state(f, reviews) for f in fs}
        state = (
            "confirmed"
            if states == {"confirmed"}
            else "rejected"
            if states == {"rejected"}
            else ("pending" if "pending" in states else next(iter(states)))
        )
        name = clinical.name(lead)
        info = abnormality_info.get(lead["info_key"]) if lead.get("info_key") else None
        main = _main_region(items)
        main_item = next((x for x in items if x["id"] == main), None)
        card = {
            "id": lead["id"],
            "finding_ids": [f["id"] for f in fs],
            "label": name if len(fs) == 1 else f"{name} ({len(fs)})",
            "status": lead["status"],
            "state": state,
            "confirmed": state == "confirmed",
            "category": lead.get("category"),
            "urgency": lead.get("urgency"),
            "urgency_basis": lead.get("urgency_basis", ""),
            "series_id": lead["series_id"],
            "explanation": lead.get("description", "") if lead.get("primary") else "",
            "characteristics": _characteristics(main_item)
            or ([lead["location"]] if lead.get("location") else []),
            # finding without an outlined region: the typical radiographic appearance, labelled as such in the UI
            "typical_appearance": (info or {}).get("appearance", "") if not main_item else "",
            "info": info,
            "abnormalities": items,
            "main_abnormality_id": main,
            "localization_note": ""
            if items
            else "No single region could be outlined for this finding, so nothing is highlighted rather than "
            "showing an approximate area.",
        }
        if technical:
            card["review"] = next((reviews[f["id"]] for f in fs if f["id"] in reviews), None)
            card["technical"] = {
                "component": _model_name(model_id),
                "score": max((f.get("score") for f in fs if f.get("score") is not None), default=None),
                "threshold": lead.get("threshold"),
                "calibrated": lead.get("calibrated", False),
                "score_semantics": lead.get("score_semantics", ""),
                "validation": lead.get("validation", ""),
                "description": lead.get("description", ""),
            }
        cards.append(card)
    cards.sort(key=lambda c: (c["state"] == "rejected", c["urgency"] != "urgent", STATUS_ORDER[c["status"]]))
    shown = [c for c in cards if c["state"] != "rejected"]
    assessment = r.get("assessment") or {}
    category = assessment.get("category") or ("abnormal" if shown else "normal")
    return {
        "analysis_id": a.id,
        "study": {
            "id": study.id,
            "title": study.title,
            "modality": study.modality,
            "body_part": study.body_part,
        },
        "supported": r.get("supported", False),
        "unsupported_reason": r.get("unsupported_reason", ""),
        "outdated": r.get("pipeline_version") != PIPELINE_VERSION,
        "assessment": {"category": category, "summary": assessment.get("summary", "")},
        "diagnoses": shown if not technical else cards,
        "no_abnormality": not shown,
        "summary": f"{NO_ABNORMALITY}. This does not rule out disease." if not shown else "",
        "negatives": [{"label": clinical.name(f)} for f in negatives],
        # evaluated finding types this analysis does not report (their absence is not a negative result)
        "not_assessed": next(
            (
                lim[len(NOT_ASSESSED) :].rstrip(".")
                for lim in r.get("limitations", [])
                if lim.startswith(NOT_ASSESSED)
            ),
            "",
        ),
        "measurements": clinical.reliable_measurements(a),
        "warnings": [
            w
            for w in r.get("warnings", [])
            if any(k in w.lower() for k in ("projection", "flipped", "lateral"))
        ],
    }
