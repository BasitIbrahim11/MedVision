"""Upload -> de-identified, encrypted, canonical study."""

from __future__ import annotations

import numpy as np
from sqlalchemy.orm import Session

from app.ai.registry import MODALITY_SUPPORT
from app.db_models import Series, Study, User
from app.imaging import quality
from app.imaging.io import DecodedSeries, IngestError, decode_upload
from app.services import storage

DICOM_TO_CODE = {
    "CR": "XR",
    "DX": "XR",
    "CT": "CT",
    "MR": "MR",
    "US": "US",
    "MG": "MG",
    "PT": "PT",
    "NM": "PT",
    "OP": "FUNDUS",
    "OPT": "OCT",
    "SM": "PATH",
    "ES": "ENDO",
    "XC": "DERM",
    "GM": "PATH",
}
# a user may refine a DICOM-derived code within these families
REFINEMENTS = {"XR": {"CXR", "XR"}, "PATH": {"PATH", "MICRO"}}


CHEST_WORDS = ("CHEST", "THORAX", "LUNG", "TORAX", "THORACIC")


def _is_chest(text: str) -> bool:
    return any(w in text.upper() for w in CHEST_WORDS)


def resolve_modality(
    decoded: list[DecodedSeries], declared: str | None, body_part: str = ""
) -> tuple[str, str]:
    """Radiographs (X-ray) are one category: a radiograph of the chest is analysed as CXR (validated chest models),
    any other body region as XR (described, no diagnostic model). DICOM CR/DX and declared XR are both resolved
    this way, so 'X-ray' and 'Radiograph' never become two categories."""
    declared = (declared or "").upper() or None
    if declared == "XR" and _is_chest(body_part):
        declared = "CXR"
    if declared and declared not in MODALITY_SUPPORT:
        raise IngestError(f"Unknown modality '{declared}'. Choose one of: {', '.join(MODALITY_SUPPORT)}")
    tags = {str(d.meta.get("Modality", "")).upper() for d in decoded if d.meta.get("Modality")}
    if len(tags) > 1:
        raise IngestError(f"Upload mixes DICOM modalities {sorted(tags)}; upload them as separate studies.")
    if tags:
        code = DICOM_TO_CODE.get(tags.pop(), "OTHER")
        if code == "XR":
            text = " ".join(
                str(decoded[0].meta.get(k, ""))
                for k in ("BodyPartExamined", "StudyDescription", "SeriesDescription", "ProtocolName")
            )
            if _is_chest(text + " " + body_part):
                code = "CXR"
        if declared and declared != code:
            if declared in REFINEMENTS.get(code, set()):
                return declared, "user"
            raise IngestError(f"Declared modality {declared} contradicts the DICOM Modality tag ({code}).")
        return code, "dicom"
    if not declared:
        raise IngestError("Non-DICOM uploads need a declared modality (e.g. CXR, CT, MR, MG, PATH).")
    return declared, "user"


def create_study(
    db: Session,
    user: User,
    files: list[tuple[str, bytes]],
    *,
    title: str,
    declared: str | None,
    body_part: str = "",
    specimen: str = "",
    patient_ref: str = "",
    acquired_on: str = "",
    notes: str = "",
    channel_labels: list[str] | None = None,
) -> tuple[Study, list[str]]:
    decoded = decode_upload(files, channel_labels)
    modality, source = resolve_modality(decoded, declared, body_part)
    ndims = {d.ndim for d in decoded}
    if len(ndims) > 1:
        raise IngestError("Upload mixes 2D images and 3D volumes; upload them as separate studies.")
    if modality in ("CT", "MR", "PT") and ndims == {2}:
        warn_2d = [f"{modality} uploaded as 2D image(s): volumetric models cannot run on single slices."]
    else:
        warn_2d = []
    study = Study(
        owner_id=user.id,
        title=title or decoded[0].label or "Untitled study",
        patient_ref=patient_ref,
        modality=modality,
        modality_source=source,
        body_part=body_part
        or str(decoded[0].meta.get("BodyPartExamined", ""))
        or ("Chest" if modality == "CXR" else ""),
        specimen=specimen,
        acquired_on=acquired_on,
        notes=notes,
    )
    db.add(study)
    db.flush()
    warnings = list(warn_2d)
    for d in decoded:
        warnings.extend(d.warnings)
        if d.ndim == 2:
            spacing = d.spacing or [1.0, 1.0]
            q = quality.assess_2d(d.image, modality)
        else:
            spacing = d.spacing
            q = quality.assess_3d(d.image, spacing, modality)
        s = Series(
            study_id=study.id,
            label=d.label[:64],
            source_format=d.source_format,
            storage_key="",
            ndim=d.ndim,
            shape=list(d.image.shape[:3] if d.ndim == 3 else d.image.shape[:2]),
            spacing=[float(v) for v in spacing],
            channels=d.channels,
            meta=d.meta,
            quality=q,
        )
        db.add(s)
        db.flush()
        key = storage.series_key(user.id, study.id, s.id)
        arrays = {
            "image": d.image.astype(np.int16)
            if modality == "CT" and d.ndim == 3 and d.image.min() >= -32768 and d.image.max() <= 32767
            else d.image,
            "affine": d.affine,
        }
        if d.display_image is not None:
            arrays["display"] = d.display_image
        s.size_bytes = storage.save_arrays(key, **arrays)
        s.storage_key = key
    db.commit()
    db.refresh(study)
    return study, warnings
