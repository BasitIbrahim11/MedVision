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
    reg2d = _register_pair_2d(cmp, pa, ps, ca, cs)
    r, c_img = reg2d.pop("_raw"), reg2d.pop("_current")
    warns = []
    anat = _anatomy(ca)
    if r["metrics"]["success"] and anat is not None:
        changes += zonal_density(reg._norm(c_img), r["aligned"], *anat)
    else:
        warns.append(
            "The two radiographs could not be aligned reliably (different positioning, projection or patient), so "
            "zonal density was not compared; the comparison is qualitative."
        )
    return {"changes": changes, **reg2d, "warnings": warns}


def _register_pair_2d(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    """Affine registration of the prior 2D image onto the current one; stores the difference map and the aligned
    prior for the viewer. Grayscale and colour images are both reduced to one grayscale plane first."""
    p_img, _ = _image(ps)
    c_img, _ = _image(cs)
    r = reg.register_2d(c_img, p_img)
    owner = cmp.owner_id
    diff_key = _key(owner, cmp.id, f"diff-{pa.id[:8]}-{ca.id[:8]}")
    storage.save_arrays(diff_key, heat=(r["difference"] * 255).astype(np.uint8))
    aligned_key = _key(owner, cmp.id, f"aligned-{pa.id[:8]}-{ca.id[:8]}")
    lo, hi = np.percentile(reg.as_gray_2d(c_img), [0.5, 99.5])
    storage.save_arrays(aligned_key, image=(r["aligned"] * (hi - lo) + lo).astype(np.float32))
    return {
        "registration": r["metrics"],
        "difference_key": diff_key,
        "aligned_prior_key": aligned_key,
        "current_series_id": cs.series[0].id,
        "prior_series_id": ps.series[0].id,
        "_raw": r,
        "_current": c_img,
    }


def _region_rows(
    pa: Analysis, ca: Analysis, model_id: str, metric: str, scales: tuple[float, float], unit: str
) -> list[dict]:
    """Outlined regions of one model matched by region type; extent compared with the same ratio rule as lesions.
    ``scales`` converts the stored metric of the prior / current study into ``unit``."""

    def group(a: Analysis) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for x in a.result.get("abnormalities", []):
            if x["model_id"] == model_id and metric in x.get("metrics", {}):
                out.setdefault(x["label"], []).append(x)
        return out

    pg, cg = group(pa), group(ca)
    rows = []
    for key in sorted(set(pg) | set(cg)):
        p, c = pg.get(key, []), cg.get(key, [])
        pv = sum(x["metrics"][metric] for x in p) * scales[0]
        cv = sum(x["metrics"][metric] for x in c) * scales[1]
        if p and c:
            ratio = cv / max(pv, 1e-6)
            trend = (
                "increased"
                if ratio >= LESION_RATIO
                else "decreased"
                if ratio <= 1 / LESION_RATIO
                else "stable"
            )
            change = "persistent"
        else:
            change, trend = ("new", "newly visible") if c else ("resolved", "no longer visible")
        rows.append(
            {
                "item": f"{key} - extent",
                "prior": round(pv, 2) if p else None,
                "current": round(cv, 2) if c else None,
                "delta": round(cv - pv, 2) if p and c else None,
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
                "basis": f"Outlined regions matched by type; increase/decrease needs >= {LESION_RATIO:.2f}x change in "
                "extent (single slices: the extent depends on the slice level and plane)",
            }
        )
    return rows


def _matched_measurements(pa: Analysis, ca: Analysis) -> list[dict]:
    rows = []
    cur = {m["name"]: m for m in ca.result.get("measurements", [])}
    for m in pa.result.get("measurements", []):
        c = cur.get(m["name"])
        if c is None or c["unit"] != m["unit"]:
            continue
        pv, cv = float(m["value"]), float(c["value"])
        rows.append(
            {
                "item": m["name"],
                "prior": pv,
                "current": cv,
                "delta": round(cv - pv, 3),
                "unit": m["unit"],
                "change": "measured",
                "trend": "stable"
                if abs(cv - pv) < 0.02 * max(abs(pv), 1e-6)
                else ("increased" if cv > pv else "decreased"),
                "kind": "quantitative",
                "basis": m.get("method", "Measured on both images"),
            }
        )
    return rows


def compare_mr_2d(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    """Two single MRI images (slices): finding status, tumour-region extent as a share of the head cross-section
    (or cm2 when pixel spacing is known) and an affine alignment for the difference map."""
    spacing = all(s.series[0].meta.get("PixelSpacing") for s in (ps, cs))
    changes = _finding_status_rows(pa, ca)
    if spacing:
        px_cm2 = tuple(s.series[0].spacing[0] * s.series[0].spacing[1] / 100 for s in (ps, cs))
        changes += _region_rows(pa, ca, "medvision-brain-mri-2d", "area_px", px_cm2, "cm²")
    else:
        changes += _region_rows(
            pa, ca, "medvision-brain-mri-2d", "head_fraction", (100.0, 100.0), "% of head cross-section"
        )
    changes += _matched_measurements(pa, ca)
    reg2d = _register_pair_2d(cmp, pa, ps, ca, cs)
    reg2d.pop("_raw"), reg2d.pop("_current")
    warns = [
        "Single MRI images are compared slice to slice: a different slice level, plane or sequence changes the "
        "depicted anatomy and the visible extent of any region."
    ]
    if not reg2d["registration"]["success"]:
        warns.append(
            "The two images could not be aligned reliably (different slice, plane or patient); the "
            "difference map is not meaningful."
        )
    return {"changes": changes, **reg2d, "warnings": warns}


def compare_2d(cmp: Comparison, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    """Any other pair of single 2D images (radiographs of other regions, single CT slices, mammograms, ...):
    finding status, measurements present on both, and an affine alignment for the difference map."""
    changes = _finding_status_rows(pa, ca) + _matched_measurements(pa, ca)
    reg2d = _register_pair_2d(cmp, pa, ps, ca, cs)
    reg2d.pop("_raw"), reg2d.pop("_current")
    warns = (
        []
        if reg2d["registration"]["success"]
        else [
            "The two images could not be aligned reliably; differences in positioning limit the comparison."
        ]
    )
    return {"changes": changes, **reg2d, "warnings": warns}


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


PET_ITEMS = (
    "SUVmax (body weight)",
    "Peak-to-background uptake ratio",
    "Highest-uptake focus volume (50% of peak)",
)
PET_CHANGE = 0.30  # relative change labelled increased/decreased (the PERCIST response threshold, used for direction only)


def compare_pet(cmp, pa: Analysis, ps: Study, ca: Analysis, cs: Study) -> dict:
    """Whole-scan uptake measurements of two PET studies. The scans are not registered and no lesion is tracked: the
    hottest focus can be a different (often physiological) structure in each scan, so trends are not interpreted."""
    rows, warnings = (
        [],
        [
            "PET scans are compared by whole-scan uptake measurements only; no image registration or lesion matching is "
            "performed. The highest-uptake focus may be a different structure in each scan (often brain or bladder)."
        ],
    )
    for name in PET_ITEMS:
        p, c = _measure(pa, name), _measure(ca, name)
        if p is None or c is None:
            if name.startswith("SUV") and (p is None) != (c is None):
                warnings.append(
                    "SUVmax is available for only one scan (calibration missing in the other); not compared."
                )
            continue
        unit = next(m["unit"] for m in ca.result["measurements"] if m["name"] == name)
        rel = (c - p) / max(abs(p), 1e-6)
        rows.append(
            {
                "item": name,
                "prior": p,
                "current": c,
                "delta": round(c - p, 2),
                "unit": unit,
                "change": "measured",
                "trend": "increased"
                if rel >= PET_CHANGE
                else "decreased"
                if rel <= -PET_CHANGE
                else "stable",
                "kind": "quantitative",
                "basis": f"Whole-scan measurement from each study; changes under {PET_CHANGE:.0%} are labelled stable. "
                "Not lesion-specific.",
            }
        )
    return {"changes": rows, "registration": None, "warnings": warnings}


HANDLERS_3D = {"CT": compare_ct, "MR": compare_mr, "PT": compare_pet}
HANDLERS_2D = {"CXR": compare_cxr, "MR": compare_mr_2d, "PT": compare_pet}


def _dims(study: Study) -> int:
    return study.series[0].ndim if study.series else 0


def handler_for(modality: str, ndim: int):
    """Route by modality AND dimensionality: single 2D images (e.g. MRI slices uploaded as JPEG) must never reach
    the 3D rigid registration of volume studies."""
    if ndim == 3:
        return HANDLERS_3D.get(modality)
    if ndim == 2:
        return HANDLERS_2D.get(modality, compare_2d)
    return None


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


SHORT_HEADINGS = ["Key differences", "Comparative impression"]
NARRATIVE_TOKENS = {"short": 450, "balanced": 1100, "detailed": 2000}
_GUARD = (
    " Ground every statement about the images in the IMG items. Do not claim progression or treatment response "
    "beyond what the IMG items support, give no treatment advice, and never mention software, models, scores or "
    "probabilities."
)


def narrative_task(detail: str, *, measured: bool) -> str:
    """The written comparison at the chosen depth: Short = key differences and a one-paragraph impression;
    Balanced = the five structured headings with brief explanations; Detailed = the same headings covering anatomy,
    structure and every measurement systematically, with a detailed impression."""
    if detail == "short":
        return (
            "Write a concise comparison of Image A and Image B (about 80-140 words) using exactly these markdown "
            "headings: '## Key differences' (3-5 bullet points: the most important anatomical or abnormality "
            "differences, with measured values and units where measured) and '## Comparative impression' (2-3 "
            "sentences)." + _GUARD
        )
    quantitative = (
        "give the measured values of both images with units and the difference, and say which changes are measured "
        "and which are qualitative"
        if measured
        else "state that the images cannot be measured against each other and why (from the comparability item)"
    )
    headings = "; ".join(f"'## {h}'" for h in NARRATIVE_HEADINGS)
    if detail == "detailed":
        return (
            "Write a comprehensive clinical comparison of Image A and Image B (about 450-700 words) in professional "
            f"language, using exactly these markdown headings: {headings}. Under the anatomical headings compare "
            "systematically the depicted anatomy region by region, the projection or plane, positioning, and image "
            "quality, noting structural similarities and differences. Under 'Abnormality comparison' describe each "
            "abnormality on each image (location, extent, appearance) and whether it is new, resolved, larger, smaller "
            f"or unchanged. Under 'Quantitative measurements' {quantitative}; list every measurement as a bullet. "
            "Under 'Comparative clinical impression' give a detailed impression: what the comparison means clinically "
            "(using LIT/GDL items for general knowledge), how acquisition differences limit the conclusion (for example "
            "if the images may not come from the same patient or slice level), and what a clinician should verify."
            + _GUARD
        )
    return (
        "Write a structured clinical comparison of Image A and Image B (about 220-350 words) in professional but plain "
        f"language, using exactly these markdown headings: {headings}. Keep each section brief. Under the anatomical "
        "headings compare the depicted anatomy, projection/plane and image quality. Under 'Abnormality comparison' "
        "state which abnormalities are present on each image and whether they are new, resolved, larger, smaller or "
        f"unchanged. Under 'Quantitative measurements' {quantitative}. Under 'Comparative clinical impression' "
        "summarise what the comparison means clinically, using LIT/GDL items for general knowledge, and how "
        "comparability limits the conclusion." + _GUARD
    )


def _narrative(
    db, result: dict, analyses: list[Analysis], studies: list[Study], cmp: Comparison | None = None
) -> dict | None:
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
    detail = getattr(cmp, "detail", None) or "balanced"
    r = retrieve.gather(
        db,
        f"{' '.join(labels)} interval change imaging follow-up significance",
        detail="short" if detail == "short" else "balanced",
        topic_terms=retrieve.keywords(" ".join(labels), 4) + ["follow-up"],
    )
    task = narrative_task(detail, measured=bool(result.get("comparable")))
    ans = grounded.generate(
        task,
        evidence=items + r.evidence,
        passages=r.passages,
        detail=detail,
        retrieval=r,
        max_tokens=NARRATIVE_TOKENS[detail],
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
            unsupported = [  # PET without a lesion model still carries comparable uptake measurements
                s.title
                for a, s in zip(analyses, studies, strict=True)
                if not a.result.get("supported")
                and not (s.modality == "PT" and _measure(a, PET_ITEMS[1]) is not None)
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
            elif len({_dims(s) for s in studies}) > 1:
                result["comparable"] = False
                result["reason"] = (
                    "One study is a single 2D image and the other a 3D volume. Their anatomy cannot be aligned or "
                    "measured against each other, so they are shown side by side with each study's own findings."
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
                fn = handler_for(modality, _dims(studies[0]))
                for (pa, ps), (ca, cs) in zip(seq, seq[1:], strict=False):
                    pair = fn(cmp, pa, ps, ca, cs) if fn else compare_generic(pa, ca)
                    pair |= {"prior": pa.id, "current": ca.id}
                    result["pairs"].append(pair)
                    result["warnings"].extend(pair.get("warnings", []))
                if fn is None:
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
                result["narrative"] = _narrative(db, result, analyses, studies, cmp)
            if not result.get("comparable") and not unsupported:
                result.setdefault("per_study", _per_study_findings(analyses, studies))
                result["narrative"] = _narrative(db, result, analyses, studies, cmp)
            result["report"] = comparison_report(result)
            cmp.result = result
            cmp.status = "completed"
        except Exception as exc:
            log.exception("comparison %s failed", comparison_id)
            cmp.status, cmp.error = "failed", f"{exc.__class__.__name__}: {exc}"
