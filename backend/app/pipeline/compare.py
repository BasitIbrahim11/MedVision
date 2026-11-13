"""Comparative analysis of two or more analysed studies (prior -> current)."""

from __future__ import annotations

import logging

import numpy as np

from app.ai import ct_nodule
from app.core.db import session_scope
from app.db_models import Analysis, Comparison, Study
from app.pipeline import registration as reg
from app.rag import retrieve
from app.schemas.evidence import EvidenceItem
from app.services import grounded, storage

log = logging.getLogger("medvision.compare")
LESION_RATIO = 1.25  # lesion-burden ratio for increased/decreased (presentation rule)
LESION_MIN_PP = 2.0  # ... and at least this many percentage points of lung area
NODULE_MATCH_MM = 10.0
GROWTH_MM = 2.0  # below ~2 mm, box-extent differences are within measurement uncertainty

DENSITY_PP = 5.0  # zonal density change (percentage points of the lung intensity range) reported as a change
ZONES = ("upper", "middle", "lower")


def _key(owner: str, cmp_id: str, name: str) -> str:
    return f"{owner}/comparisons/{cmp_id}/{name}"


def _image(study: Study, idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
    s = study.series[idx]
    arr = storage.load_arrays(storage.series_key(study.owner_id, study.id, s.id))
    return arr["image"], arr.get("affine", np.eye(4))


def _status_change(prior: str | None, current: str | None) -> str:
    pos = {"suspected", "present", "indeterminate"}
    p, c = prior in pos, current in pos
    if p and c:
        return "persistent"
    if c:
        return "new"
    if p:
        return "resolved"
    return "unchanged (not detected)"


def _measure(a: Analysis, name: str) -> float | None:
    for m in a.result.get("measurements", []):
        if m["name"] == name:
            return float(m["value"])
    return None


def _abn_key(x: dict) -> str:
    return f"{x['label']} - {x.get('location') or 'location n/a'}"


def _anatomy(a: Analysis) -> tuple[np.ndarray, dict] | None:
    loc = next((x for x in a.result.get("localizations", []) if x.get("label") == "Thoracic anatomy"), None)
    if not loc:
        return None
    return storage.load_arrays(loc["storage_key"])["mask"], {v: int(k) for k, v in loc["labels"].items()}


def zonal_density(
    current: np.ndarray, prior_aligned: np.ndarray, anatomy: np.ndarray, labels: dict
) -> list[dict]:
    """Lung density in six zones measured directly on the images: the prior radiograph is registered onto the
    current one and each image is normalised within its own lung fields (cancels exposure/processing
    differences); a zone changes when its mean differs by >= DENSITY_PP points of the lung intensity range."""
    rows = []
    valid = prior_aligned > 0
    for side_name, label in (("Right lung", "Right Lung"), ("Left lung", "Left Lung")):
        lung = (anatomy == labels[label]) & valid
        if lung.sum() < 2000:
            continue
        both = ((anatomy == labels["Right Lung"]) | (anatomy == labels["Left Lung"])) & valid

        def norm(img: np.ndarray, both: np.ndarray = both) -> np.ndarray:
            lo, hi = np.percentile(img[both], [5, 95])
            return (img - lo) / max(hi - lo, 1e-6)

        c, p = norm(current), norm(prior_aligned)
        ys = np.nonzero(lung)[0]
        edges = np.linspace(ys.min(), ys.max() + 1, 4).astype(int)
        for z, (y0, y1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            zone = lung.copy()
            zone[:y0], zone[y1:] = False, False
            if zone.sum() < 500:
                continue
            cm, pm = float(c[zone].mean()) * 100, float(p[zone].mean()) * 100
            d = cm - pm
            trend = "increased" if d >= DENSITY_PP else "decreased" if d <= -DENSITY_PP else "stable"
            rows.append(
                {
                    "item": f"{side_name}, {ZONES[z]} zone - radiographic density",
                    "prior": round(pm, 1),
                    "current": round(cm, 1),
                    "delta": round(d, 1),
                    "unit": "density index",
                    "change": "measured",
                    "trend": trend,
                    "kind": "quantitative",
                    "basis": "Mean pixel intensity in the zone after registration and lung-field normalisation "
                    f"(0-100 index); changes < {DENSITY_PP:.0f} points are treated as stable. Increased density = "
                    "whiter (more opaque) lung; decreased = clearer lung.",
                }
            )
    return rows


def _lesion_rows(pa: Analysis, ca: Analysis, spacing_known: bool) -> list[dict]:
    """Localised abnormalities matched by type and lung zone; extent in cm2 when pixel spacing is known."""

    def zones(a: Analysis) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for x in a.result.get("abnormalities", []):
            if x["model_id"] == "medvision-cxr-lesion":
                out.setdefault(_abn_key(x), []).append(x)
        return out

    pz, cz = zones(pa), zones(ca)
    metric, unit = ("area_cm2", "cm²") if spacing_known else ("lung_fraction", "% of lung area")
    scale = 1.0 if spacing_known else 100.0
    rows = []
    for key in sorted(set(pz) | set(cz)):
        p, c = pz.get(key, []), cz.get(key, [])
        pv = sum(x["metrics"].get(metric, 0) for x in p) * scale
        cv = sum(x["metrics"].get(metric, 0) for x in c) * scale
        if p and c:
            ratio = cv / max(pv, 1e-6)
            big = abs(cv - pv) >= (1.0 if spacing_known else LESION_MIN_PP)
            change = "persistent"
            trend = (
                "increased"
                if ratio >= LESION_RATIO and big
                else "decreased"
                if ratio <= 1 / LESION_RATIO and big
                else "stable"
            )
        else:
            change, trend = ("new", "newly visible") if c else ("resolved", "no longer visible")
        rows.append(
            {
                "item": key,
                "prior": round(pv, 1) if p else None,
                "current": round(cv, 1) if c else None,
                "delta": round(cv - pv, 1) if p and c else None,
                "unit": unit,
                "change": change,
                "trend": trend,
                "kind": "quantitative" if p and c else "qualitative",
                "prior_abnormality_ids": [x["id"] for x in p],
                "current_abnormality_ids": [x["id"] for x in c],
                "prior_appearance": "; ".join(
                    x.get("characteristics", "") for x in p if x.get("characteristics")
                ),
                "current_appearance": "; ".join(
                    x.get("characteristics", "") for x in c if x.get("characteristics")
                ),
                "basis": "Outlined regions matched by abnormality type and lung zone; increase/decrease needs "
                f">= {LESION_RATIO:.2f}x change in extent (regions are approximate outlines)",
            }
        )
    return rows


def _finding_status_rows(pa: Analysis, ca: Analysis) -> list[dict]:
    """Primary imaging findings present/absent on each study (clinical names, no scores)."""
    from app.agent import clinical

    def prim(a: Analysis) -> dict[str, dict]:
        return {clinical.name(f): f for f in a.result.get("findings", []) if not clinical.is_secondary(f)}

    p, c = prim(pa), prim(ca)
    rows = []
    for nm in sorted(set(p) | set(c)):
        status = _status_change(p.get(nm, {}).get("status"), c.get(nm, {}).get("status"))
        if status == "unchanged (not detected)":
            status = "absent on both"
        rows.append(
            {
                "item": nm,
                "prior": None,
                "current": None,
                "delta": None,
                "unit": "",
                "change": status,
                "trend": "",
                "kind": "qualitative",
                "basis": "Presence of the finding on each study",
                "current_abnormality_ids": c.get(nm, {}).get("abnormality_ids", []),
                "prior_abnormality_ids": p.get(nm, {}).get("abnormality_ids", []),
            }
        )
    return rows


def compare_cxr(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    spacing = all(
        (s.series[0].meta.get("PixelSpacing") or s.series[0].meta.get("ImagerPixelSpacing")) for s in (ps, cs)
    )
    changes = _finding_status_rows(pa, ca) + _lesion_rows(pa, ca, bool(spacing))
    for name in ("Cardiothoracic ratio", "Right Lung projected area", "Left Lung projected area"):
        pv, cv = _measure(pa, name), _measure(ca, name)
        if pv is not None and cv is not None:
            changes.append(
                {
                    "item": name.replace("Lung", "lung"),
                    "prior": pv,
                    "current": cv,
                    "delta": round(cv - pv, 3),
                    "unit": "ratio" if "ratio" in name else "cm²",
                    "change": "measured",
                    "trend": "stable"
                    if abs(cv - pv) < 0.02 * max(abs(pv), 1e-6)
                    else ("increased" if cv > pv else "decreased"),
                    "kind": "quantitative",
                    "basis": "Measured from the outlined heart and lung fields",
                }
            )
    p_img, _ = _image(ps)
    c_img, _ = _image(cs)
    r = reg.register_2d(c_img, p_img)
    warns = []
    anat = _anatomy(ca)
    if r["metrics"]["success"] and anat is not None:
        changes += zonal_density(reg._norm(c_img), r["aligned"], *anat)
    else:
        warns.append(
            "The two radiographs could not be aligned reliably (different positioning, projection or patient), so "
            "zonal density was not compared; the comparison is qualitative."
        )
    owner = cmp.owner_id
    diff_key = _key(owner, cmp.id, f"diff-{pa.id[:8]}-{ca.id[:8]}")
    storage.save_arrays(diff_key, heat=(r["difference"] * 255).astype(np.uint8))
    aligned_key = _key(owner, cmp.id, f"aligned-{pa.id[:8]}-{ca.id[:8]}")
    lo, hi = np.percentile(c_img, [0.5, 99.5])
    storage.save_arrays(aligned_key, image=(r["aligned"] * (hi - lo) + lo).astype(np.float32))
    return {
        "changes": changes,
        "registration": r["metrics"],
        "difference_key": diff_key,
        "aligned_prior_key": aligned_key,
        "current_series_id": cs.series[0].id,
        "prior_series_id": ps.series[0].id,
        "warnings": warns,
    }


def compare_ct(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    p_img, p_aff = _image(ps)
    c_img, c_aff = _image(cs)
    r = reg.register_rigid_3d(c_img, c_aff, p_img, p_aff, clip=(-1024, 400))
    tx = r["transform"]

    def nodules(a: Analysis) -> list[dict]:
        locs = {loc["id"]: loc for loc in a.result["localizations"]}
        diam = {m["finding_id"]: m["value"] for m in a.result["measurements"] if m.get("finding_id")}
        return [
            {"finding": f, "box": locs[f["localization_ids"][0]]["box"], "diam": diam[f["id"]]}
            for f in a.result["findings"]
            if f["label"] == "Pulmonary nodule candidate" and f["localization_ids"] and f["id"] in diam
        ]

    def center_ras(box, aff):
        c = np.array([(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2, 1.0])
        return (aff @ c)[:3]

    prior_n, cur_n = nodules(pa), nodules(ca)
    cur_centers = [center_ras(n["box"], c_aff) for n in cur_n]
    used, changes = set(), []
    for pn in prior_n:
        mapped = np.array(reg.map_point(tx, list(center_ras(pn["box"], p_aff))))
        dists = [float(np.linalg.norm(mapped - cc)) for cc in cur_centers]
        j = int(np.argmin(dists)) if dists else -1
        if j >= 0 and j not in used and dists[j] <= max(NODULE_MATCH_MM, pn["diam"]):
            used.add(j)
            cn = cur_n[j]
            delta = cn["diam"] - pn["diam"]
            trend = "increased" if delta >= GROWTH_MM else "decreased" if delta <= -GROWTH_MM else "stable"
            changes.append(
                {
                    "item": f"Nodule ({cn['finding']['location'] or 'location n/a'})",
                    "prior": round(pn["diam"], 1),
                    "current": round(cn["diam"], 1),
                    "delta": round(delta, 1),
                    "unit": "mm",
                    "change": "persistent",
                    "trend": trend,
                    "kind": "quantitative",
                    "match_distance_mm": round(dists[j], 1),
                    "current_finding_id": cn["finding"]["id"],
                    "prior_finding_id": pn["finding"]["id"],
                    "current_abnormality_ids": cn["finding"].get("abnormality_ids", []),
                    "prior_abnormality_ids": pn["finding"].get("abnormality_ids", []),
                    "basis": f"Matched after rigid registration (distance {dists[j]:.1f} mm); diameter from "
                    f"detection-box extents, changes < {GROWTH_MM} mm treated as stable",
                }
            )
        else:
            changes.append(
                {
                    "item": f"Nodule ({pn['finding']['location'] or 'location n/a'})",
                    "prior": round(pn["diam"], 1),
                    "current": None,
                    "delta": None,
                    "unit": "mm",
                    "change": "resolved"
                    if pn["finding"]["status"] == "suspected"
                    else "resolved (low-confidence)",
                    "trend": "no longer visible",
                    "kind": "qualitative",
                    "prior_finding_id": pn["finding"]["id"],
                    "prior_abnormality_ids": pn["finding"].get("abnormality_ids", []),
                    "basis": "No current detection within the matching radius after registration",
                }
            )
    for j, cn in enumerate(cur_n):
        if j not in used:
            changes.append(
                {
                    "item": f"Nodule ({cn['finding']['location'] or 'location n/a'})",
                    "prior": None,
                    "current": round(cn["diam"], 1),
                    "delta": None,
                    "unit": "mm",
                    "change": "new" if cn["finding"]["status"] == "suspected" else "new (low-confidence)",
                    "trend": "newly visible",
                    "kind": "qualitative",
                    "current_finding_id": cn["finding"]["id"],
                    "current_abnormality_ids": cn["finding"].get("abnormality_ids", []),
                    "basis": "No prior detection within the matching radius after registration"
                    + (
                        ""
                        if cn["finding"]["status"] == "suspected"
                        else f" (current score {cn['finding']['score']:.2f} is below {ct_nodule.DETECT_SCORE}: "
                        "candidates near the threshold can appear or disappear between scans by detector variability)"
                    ),
                }
            )
    sc = reg.slice_correspondence(tx, c_img.shape, c_aff, p_img.shape, p_aff)
    warns = (
        []
        if r["metrics"]["success"]
        else ["Rigid registration quality is low; nodule matching may be wrong."]
    )
    return {
        "changes": changes,
        "registration": r["metrics"],
        "slice_correspondence": sc,
        "current_series_id": cs.series[0].id,
        "prior_series_id": ps.series[0].id,
        "warnings": warns,
    }


def compare_mr(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    changes = []
    for name in (
        "Whole tumour volume",
        "Tumour core volume",
        "Enhancing tumour volume",
        "Oedema volume",
        "Necrotic core volume",
    ):
        pv, cv = _measure(pa, name), _measure(ca, name)
        if pv is None or cv is None:
            continue
        pct = (cv - pv) / pv * 100 if pv > 0.1 else None
        trend = (
            "increased"
            if cv - pv > max(1.0, 0.1 * pv)
            else "decreased"
            if pv - cv > max(1.0, 0.1 * pv)
            else "stable"
        )
        changes.append(
            {
                "item": name,
                "prior": pv,
                "current": cv,
                "delta": round(cv - pv, 2),
                "unit": "mL",
                "percent_change": None if pct is None else round(pct, 1),
                "change": "measured",
                "kind": "quantitative",
                "trend": trend,
                "basis": "SegResNet segmentation volumes; changes < max(1 mL, 10%) treated as stable "
                "(presentation rule; RANO criteria use bidimensional measurements)",
            }
        )
    flair_p = (
        next((s for s in ps.series if s.id == pa.result["localizations"][0]["series_id"]), ps.series[0])
        if pa.result.get("localizations")
        else ps.series[0]
    )
    flair_c = (
        next((s for s in cs.series if s.id == ca.result["localizations"][0]["series_id"]), cs.series[0])
        if ca.result.get("localizations")
        else cs.series[0]
    )
    p = storage.load_arrays(storage.series_key(ps.owner_id, ps.id, flair_p.id))
    c = storage.load_arrays(storage.series_key(cs.owner_id, cs.id, flair_c.id))
    r = reg.register_rigid_3d(c["image"], c["affine"], p["image"], p["affine"])
    sc = reg.slice_correspondence(
        r["transform"], c["image"].shape, c["affine"], p["image"].shape, p["affine"]
    )
    return {
        "changes": changes,
        "registration": r["metrics"],
        "slice_correspondence": sc,
        "current_series_id": flair_c.id,
        "prior_series_id": flair_p.id,
        "warnings": [] if r["metrics"]["success"] else ["Rigid registration quality is low."],
    }


def compare_generic(pa: Analysis, ca: Analysis) -> dict:
    prior = {f["label"]: f for f in pa.result.get("findings", [])}
    current = {f["label"]: f for f in ca.result.get("findings", [])}
    changes = [
        {
            "item": label,
            "prior": prior.get(label, {}).get("score"),
            "current": current.get(label, {}).get("score"),
            "delta": None,
            "unit": "",
            "change": _status_change(
                prior.get(label, {}).get("status"), current.get(label, {}).get("status")
            ),
            "trend": "",
            "basis": "Finding status only",
        }
        for label in sorted(set(prior) | set(current))
    ]
    return {"changes": changes, "registration": None, "warnings": []}


HANDLERS = {"CXR": compare_cxr, "CT": compare_ct, "MR": compare_mr}


def _evidence_from_pairs(pairs: list[dict]) -> list[EvidenceItem]:
    items = []
    for pair in pairs:
        for ch in pair["changes"]:
            if ch["change"] == "absent on both":
                continue
            n = len(items) + 1
            ch["evidence_id"] = f"IMG-{n}"
            values = (
                f" Prior {ch['prior']} -> current {ch['current']} {ch['unit']}."
                if ch.get("prior") is not None or ch.get("current") is not None
                else ""
            )
            look = "".join(
                f" {when.capitalize()} appearance: {ch[k]}."
                for when, k in (("prior", "prior_appearance"), ("current", "current_appearance"))
                if ch.get(k)
            )
            items.append(
                EvidenceItem(
                    id=f"IMG-{n}",
                    kind="image",
                    title=f"{ch['item']}: {ch['change']}" + (f", {ch['trend']}" if ch.get("trend") else ""),
                    source="Image comparison",
                    source_type="image_analysis",
                    excerpt=f"{ch['item']}: {ch['change']}"
                    + (f" ({ch['trend']})" if ch.get("trend") else "")
                    + f".{values}{look} Method: {ch['basis']}.",
                    strength="moderate" if ch.get("kind") == "quantitative" else "low",
                    strength_basis="Measured on both images"
                    if ch.get("kind") == "quantitative"
                    else "Qualitative",
                )
            )
    return items


def _chronological(analyses: list[Analysis], studies: list[Study]) -> tuple[list, list, str]:
    """Prior -> current order by acquisition date when every study has one, otherwise the order selected."""
    pairs = list(zip(analyses, studies, strict=True))
    if all(s.acquired_on for s in studies):
        pairs.sort(key=lambda p: p[1].acquired_on)
        basis = "acquisition date"
    else:
        basis = (
            "the order selected (Image A, then Image B); acquisition dates are not recorded for every study"
        )
    return [p[0] for p in pairs], [p[1] for p in pairs], basis


def comparability(studies: list[Study]) -> dict:
    """Acquisition differences that limit a meaningful comparison (stated, never silently ignored)."""
    notes, level = [], "comparable"
    modalities = {s.modality for s in studies}
    if len(modalities) > 1:
        return {
            "level": "not comparable",
            "notes": [
                f"Different modalities ({', '.join(sorted(modalities))}): anatomy, contrast and model outputs are not "
                "comparable; studies are shown side by side without change statements."
            ],
        }
    refs = {getattr(s, "patient_ref", "") or "" for s in studies}
    if len(refs - {""}) > 1:
        return {
            "level": "not comparable",
            "notes": [
                "The studies carry different patient references: change statements between different patients are "
                "meaningless, so studies are shown side by side only."
            ],
        }
    if "" in refs:
        notes.append(
            "MedVision cannot verify that these studies belong to the same patient (patient reference missing); "
            "confirm before interpreting any change."
        )
    modality = modalities.pop()
    metas = [s.series[0].meta if s.series else {} for s in studies]
    if modality == "CXR":
        views = [str(m.get("ViewPosition") or "unknown").upper() for m in metas]
        if len(set(views)) > 1:
            level = "limited"
            notes.append(
                f"Projections differ ({' vs '.join(views)}): AP films magnify the heart and mediastinum, so heart size "
                "and lesion areas are only approximately comparable."
            )
        elif "UNKNOWN" in views:
            notes.append(
                "Projection is not recorded for at least one film; magnification differences cannot be excluded."
            )
        if any(not (m.get("PixelSpacing") or m.get("ImagerPixelSpacing")) for m in metas):
            notes.append(
                "Pixel spacing is unknown for at least one film: lesion burden is compared as a share of the segmented "
                "lung area, not in cm²."
            )
        notes.append(
            "Inspiration, rotation and positioning change the projected appearance; small differences may not reflect "
            "disease change."
        )
    elif modality in ("CT", "MR"):
        sp = [s.series[0].spacing if s.series else [] for s in studies]
        thick = [v[2] for v in sp if len(v) > 2]
        if thick and max(thick) > 1.5 * min(thick):
            level = "limited"
            notes.append(
                f"Slice spacing differs ({', '.join(f'{t:.1f} mm' for t in thick)}): size and volume estimates are less "
                "comparable."
            )
        if modality == "CT":
            notes.append(
                "Nodule diameters come from detection boxes; changes below 2 mm are within measurement uncertainty."
            )
    else:
        level = "limited"
        notes.append(f"No quantitative change method for {modality}; only finding status is compared.")
    return {"level": level, "notes": notes}


def comparison_report(result: dict) -> list[dict]:
    """Deterministic header sections of the comparative report (the narrative follows separately)."""
    a = result.get("analyses", [])
    secs = [
        {
            "title": "Studies compared",
            "body": "\n".join(
                f"- {i + 1}. {x['title']} ({x['modality']}; acquired {x.get('acquired_on') or 'date not recorded'})"
                for i, x in enumerate(a)
            )
            + f"\n\nOrdered prior -> current by {result.get('order_basis', 'analysis date')}.",
        },
        {
            "title": "Comparability",
            "body": f"**{result['comparability']['level'].capitalize()}.** "
            + " ".join(result["comparability"]["notes"] + result.get("warnings", [])),
        },
    ]
    if not result.get("comparable"):
        return secs
    lines, counts = [], {}
    for p in result.get("pairs", []):
        for ch in p["changes"]:
            if ch["change"] == "absent on both":
                continue
            key = ch["trend"] if ch["trend"] in ("increased", "decreased") else ch["change"]
            if key in ("new", "resolved", "increased", "decreased", "persistent", "stable"):
                counts[key] = counts.get(key, 0) + 1
            if ch["change"] in ("new", "resolved") or ch["trend"] in ("increased", "decreased"):
                values = (
                    f" ({ch['prior'] if ch['prior'] is not None else '-'} -> "
                    f"{ch['current'] if ch['current'] is not None else '-'} {ch['unit']})"
                    if ch.get("unit")
                    else ""
                )
                verb = ch["trend"] if ch["trend"] in ("increased", "decreased") else ch["change"]
                lines.append(f"- **{ch['item']}**: {verb}{values}")
    summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no detected change"
    secs.append(
        {
            "title": "Change summary",
            "body": f"{summary}.\n"
            + ("\n".join(lines) if lines else "- No new, resolved, increased or decreased finding."),
        }
    )
    return secs


NARRATIVE_HEADINGS = [
    "Anatomical similarities",
    "Anatomical differences",
    "Abnormality comparison",
    "Quantitative measurements",
    "Comparative clinical impression",
]


def _per_study_findings(analyses: list[Analysis], studies: list[Study]) -> list[dict]:
    from app.agent import clinical

    return [
        {
            "analysis_id": a.id,
            "title": s.title,
            "findings": [f["name"] for f in clinical.clinical_findings(a)],
        }
        for a, s in zip(analyses, studies, strict=True)
    ]


def _narrative(db, result: dict, analyses: list[Analysis], studies: list[Study]) -> dict | None:
    """Clinical comparison narrative grounded in the measured/qualitative changes (IMG) and literature on the
    significance of such changes (LIT/GDL); verified sentence by sentence."""
    from app.agent import clinical

    items = _evidence_from_pairs(result["pairs"])
    for k, (a, s) in enumerate(
        zip(analyses, studies, strict=True)
    ):  # each study's own appearance and findings
        tag = f"Image {chr(65 + k)}"  # titles are user labels, never evidence of a diagnosis
        r = a.result or {}
        found = [f["name"] for f in clinical.clinical_findings(a)]
        overall = (r.get("assessment") or {}).get("summary", "")
        items.append(
            EvidenceItem(
                id=f"IMG-{len(items) + 1}",
                kind="image",
                title=f"{tag}: findings",
                source="Image analysis",
                source_type="image_analysis",
                excerpt=f"{tag} ({s.modality}; {s.acquired_on or 'date not recorded'}). "
                + (f"Overall: {overall} " if overall else "")
                + ("Findings: " + "; ".join(found) if found else "No abnormality identified")
                + ".",
                strength="moderate",
                strength_basis="Image findings of one study",
            )
        )
        if r.get("observations"):
            items.append(
                EvidenceItem(
                    id=f"IMG-{len(items) + 1}",
                    kind="image",
                    title=f"{tag}: imaging observations",
                    source="Image analysis",
                    source_type="image_analysis",
                    excerpt=" ".join(r["observations"]),
                    strength="moderate",
                    strength_basis="Measured from the image",
                )
            )
    comp = result.get("comparability", {})
    items.append(
        EvidenceItem(
            id=f"IMG-{len(items) + 1}",
            kind="image",
            title="Comparability of the studies",
            source="Image comparison",
            source_type="image_analysis",
            excerpt=f"Comparability: {comp.get('level', 'unknown')}. "
            + " ".join(comp.get("notes", []))
            + (" " + " ".join(result.get("warnings", [])) if result.get("warnings") else ""),
            strength="moderate",
            strength_basis="Acquisition metadata and registration quality",
        )
    )
    labels = [
        ch["item"].split(" - ")[0]
        for p in result["pairs"]
        for ch in p["changes"]
        if ch["change"] in ("new", "persistent", "resolved")
    ][:3] or [f["name"] for a in analyses for f in clinical.clinical_findings(a)][:3]
    r = retrieve.gather(
        db,
        f"{' '.join(labels)} interval change imaging follow-up significance",
        detail="short",
        topic_terms=retrieve.keywords(" ".join(labels), 4) + ["follow-up"],
    )
    measured = bool(result.get("comparable"))
    task = (
        "Write a clinical comparison of Image A and Image B in professional but plain language, using exactly these "
        "markdown headings: "
        + "; ".join(f"'## {h}'" for h in NARRATIVE_HEADINGS)
        + ". Ground every statement about the images in the IMG items. Under the anatomical headings compare the "
        "depicted anatomy, projection/plane and image quality. Under 'Abnormality comparison' state which "
        "abnormalities are present on each image and whether they are new, resolved, larger, smaller or unchanged. "
        + (
            "Under 'Quantitative measurements' give the measured values with units and say which changes are "
            "measured and which are qualitative. "
            if measured
            else "Under 'Quantitative measurements' state that the images cannot be measured against each other and "
            "why (from the comparability item). "
        )
        + "Under 'Comparative clinical impression' summarise what the comparison means clinically, using LIT/GDL items "
        "for general knowledge, and how comparability limits the conclusion (for example if the images may not "
        "come from the same patient). Do not claim progression or treatment response beyond what the IMG items "
        "support, give no treatment advice, and never mention software, models, scores or probabilities."
    )
    ans = grounded.generate(
        task, evidence=items + r.evidence, passages=r.passages, detail="detailed", retrieval=r
    )
    return ans.model_dump(mode="json")


def run_comparison(comparison_id: str) -> None:
    with session_scope() as db:
        cmp = db.get(Comparison, comparison_id)
        cmp.status = "running"
        db.commit()
        try:
            analyses = [db.get(Analysis, i) for i in cmp.analysis_ids]
            studies = [db.get(Study, a.study_id) for a in analyses]
            analyses, studies, order_basis = _chronological(analyses, studies)
            modalities = {s.modality for s in studies}
            result = {
                "analyses": [
                    {
                        "id": a.id,
                        "study_id": s.id,
                        "title": s.title,
                        "modality": s.modality,
                        "acquired_on": s.acquired_on,
                        "created_at": a.created_at.isoformat(),
                    }
                    for a, s in zip(analyses, studies, strict=True)
                ],
                "pairs": [],
                "warnings": [],
                "order_basis": order_basis,
                "comparability": comparability(studies),
            }
            unsupported = [
                s.title for a, s in zip(analyses, studies, strict=True) if not a.result.get("supported")
            ]
            if result["comparability"]["level"] == "not comparable" and len(modalities) == 1:
                result["comparable"] = False
                result["reason"] = " ".join(result["comparability"]["notes"])
            elif len(modalities) > 1:
                result["comparable"] = False
                result["reason"] = (
                    f"These studies use different imaging techniques ({', '.join(sorted(modalities))}). Their "
                    "intensities and measurements are not directly comparable, so they are shown side by side with "
                    "each study's own findings; any change must be judged clinically."
                )
                result["per_study"] = _per_study_findings(analyses, studies)
            elif unsupported:
                result["comparable"] = False
                result["reason"] = (
                    f"These studies could not be assessed, so they cannot be compared: {', '.join(unsupported)}."
                )
            else:
                result["comparable"] = True
                modality = modalities.pop()
                seq = list(zip(analyses, studies, strict=True))
                for (pa, ps), (ca, cs) in zip(seq, seq[1:], strict=False):
                    fn = HANDLERS.get(modality)
                    pair = fn(cmp, pa, ps, ca, cs) if fn else compare_generic(pa, ca)
                    pair |= {"prior": pa.id, "current": ca.id}
                    result["pairs"].append(pair)
                    result["warnings"].extend(pair.get("warnings", []))
                if modality not in HANDLERS:
                    result["warnings"].append(
                        "Only the presence of findings can be compared for this type of image; no measurements."
                    )
                # timeline of measurements across all analyses
                timeline: dict[str, list] = {}
                for a in analyses:
                    for m in a.result.get("measurements", []):
                        timeline.setdefault(f"{m['name']} ({m['unit']})", []).append(
                            {"analysis_id": a.id, "value": m["value"]}
                        )
                result["timeline"] = {k: v for k, v in timeline.items() if len(v) == len(analyses)}
                result["narrative"] = _narrative(db, result, analyses, studies)
            if not result.get("comparable") and not unsupported:
                result.setdefault("per_study", _per_study_findings(analyses, studies))
                result["narrative"] = _narrative(db, result, analyses, studies)
            result["report"] = comparison_report(result)
            cmp.result = result
            cmp.status = "completed"
        except Exception as exc:
            log.exception("comparison %s failed", comparison_id)
            cmp.status, cmp.error = "failed", f"{exc.__class__.__name__}: {exc}"
