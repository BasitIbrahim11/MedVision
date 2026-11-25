"""Image Analysis view: what the image *is* and what it *shows anatomically*, never what disease it suggests.

Built at read time from the stored analysis (series metadata, quality statistics, anatomical segmentation and
measurements) so that the same analysis serves both sections while keeping a strict functional separation:
disease names, abnormality outlines, assessments and likelihoods appear only in Disease Diagnosis
(services/diagnosis.py). As a final guard every sentence is screened for diagnostic language.
"""

from __future__ import annotations

import re

from app.agent.describe import DIAGNOSTIC, clean
from app.ai.registry import MODALITY_SUPPORT
from app.db_models import Analysis, Study

# measurements of abnormal regions (tumour volumes, nodule diameters, lesion extent) are diagnostic outputs
_ABNORMAL_MEASURE = re.compile(
    r"tumou?r|lesion|nodule|oedema|edema|necro|enhancing|abnormal|opacit|infect|parasit|malaria|polyp|carcinoma",
    re.I,
)
_FORMAT = {"dicom": "DICOM", "dicom-series": "DICOM series", "nifti": "NIfTI", "jpeg": "JPEG", "png": "PNG"}
_VIEW = {"PA": "Posteroanterior (PA)", "AP": "Anteroposterior (AP)", "LL": "Lateral", "LAT": "Lateral"}


def _spacing_known(series) -> bool:
    return series.ndim == 3 or bool(series.meta.get("PixelSpacing") or series.meta.get("ImagerPixelSpacing"))


def _characteristics(study: Study) -> list[dict]:
    s = study.series[0]
    rows: list[tuple[str, str]] = []
    if s.ndim == 3:
        rows.append(("Image type", f"3D volume, {s.shape[2]} slices"))
        rows.append(("Matrix", f"{s.shape[0]} × {s.shape[1]} pixels per slice"))
    else:
        rows.append(("Image type", "2D image"))
        rows.append(("Matrix", f"{s.shape[1]} × {s.shape[0]} pixels"))
    if _spacing_known(s):
        sp = s.spacing
        rows.append(("Pixel spacing", " × ".join(f"{v:.2f}" for v in sp[: s.ndim]) + " mm"))
        if s.ndim == 2:
            rows.append(
                ("Field of view", f"{s.shape[1] * sp[1] / 10:.1f} × {s.shape[0] * sp[0] / 10:.1f} cm")
            )
        else:
            rows.append(
                (
                    "Coverage",
                    " × ".join(f"{n * v / 10:.1f}" for n, v in zip(s.shape[:3], sp[:3], strict=False))
                    + " cm",
                )
            )
    else:
        rows.append(("Pixel spacing", "Not recorded (physical sizes cannot be measured)"))
    rows.append(("Colour", "Colour (RGB)" if s.channels >= 3 else "Grayscale"))
    if s.meta.get("BitsStored"):
        rows.append(("Bit depth", f"{int(float(s.meta['BitsStored']))}-bit"))
    if s.meta.get("PhotometricInterpretation"):
        rows.append(("Photometric interpretation", str(s.meta["PhotometricInterpretation"])))
    view = str(s.meta.get("ViewPosition") or "").upper()
    if view:
        rows.append(("Projection", _VIEW.get(view, view)))
    if study.body_part:
        rows.append(("Body region", study.body_part.title()))
    rows.append(("Source format", _FORMAT.get(s.source_format, s.source_format.upper())))
    if len(study.series) > 1:
        rows.append(("Series", ", ".join(x.label or f"series {i + 1}" for i, x in enumerate(study.series))))
    return [{"label": k, "value": v} for k, v in rows]


def _anatomical(sentences: list[str], drop_prefixes: list[str]) -> list[str]:
    out = []
    for s in sentences:
        if any(s.startswith(p) for p in drop_prefixes if p):
            continue
        if DIAGNOSTIC.search(s) or s.startswith("No disease-detection model"):
            continue
        out.append(s)
    return out


def describe(a: Analysis, study: Study) -> dict:
    r = a.result or {}
    abnormal_labels = [x.get("label", "") for x in r.get("abnormalities", [])]
    measurements = [
        m
        for m in r.get("measurements", [])
        if not _ABNORMAL_MEASURE.search(m["name"]) and not m.get("finding_id")
    ]
    hidden_measures = [m["name"] for m in r.get("measurements", []) if m not in measurements]
    structures = r.get("structures", [])
    modality = r.get("modality") or {}
    info = MODALITY_SUPPORT.get(study.modality, {})
    return {
        "modality": {
            "code": study.modality,
            "name": info.get("name", study.modality),
            "source": {"dicom": "DICOM header", "user": "declared at upload", "model": "image content"}.get(
                study.modality_source, study.modality_source
            ),
            "content_check": None
            if modality.get("clip_agrees") is None
            else (
                "consistent with the image content"
                if modality["clip_agrees"]
                else "differs from the image content"
            ),
        },
        "characteristics": _characteristics(study),
        "observations": _anatomical(r.get("observations", []), abnormal_labels + hidden_measures),
        "structures": [
            {
                k: x.get(k)
                for k in (
                    "id",
                    "name",
                    "description",
                    "series_id",
                    "localization_id",
                    "mask_value",
                    "box",
                    "slices",
                )
            }
            for x in structures
        ],
        # outlines the viewer may show here: anatomy only, never abnormality regions or attention maps
        "structures_note": r.get("structures_note", "") if not structures else "",
        "anatomy_localization_ids": sorted(
            {x["localization_id"] for x in structures if x.get("localization_id")}
        ),
        "measurements": [{k: m[k] for k in ("name", "value", "unit", "method")} for m in measurements],
        "quality": [q for q in r.get("quality_report", []) if not DIAGNOSTIC.search(q.get("text", ""))],
        "general_description": clean(r.get("description", "")),
        "scope": "Describes the image and its anatomy only. Disease findings are reported in Disease Diagnosis.",
    }
