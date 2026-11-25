"""General visual description for image types without a disease-detection model (e.g. ultrasound, fundus).

The vision-language model is asked for a non-diagnostic description only (image type, body region, view,
visible structures, technical quality). Sentences that use diagnostic language are removed before the text is
stored, and the interface labels it as a general description, never as findings.
"""

from __future__ import annotations

import logging
import re

from app.core.config import get_settings
from app.core.db import session_scope
from app.db_models import Analysis, Study
from app.imaging import render
from app.services import storage

log = logging.getLogger("medvision.describe")

PROMPT = (
    "Describe this medical image for a clinician in 3-5 short sentences: the type of image, the body region and "
    "view or plane, the anatomical structures that are visible, and the technical quality (contrast, exposure, "
    "artefacts). Do NOT state any diagnosis, abnormality, disease, normality or interpretation - describe only "
    "what is depicted. Plain text, no lists."
)
DIAGNOSTIC = re.compile(
    r"\b(normal|abnormal\w*|diagnos\w*|disease|patholog\w*|lesion\w*|tumou?r\w*|mass(es)?|cancer\w*|malignan\w*|"
    r"benign|nodule\w*|pneumon\w*|infect\w*|fractur\w*|effusion\w*|opacit\w*|consolidat\w*|haemorrh\w*|hemorrh\w*|"
    r"bleed\w*|suggest\w*|consistent with|indicat\w*|suspicio\w*|concern\w*|cyst\w*|stone\w*|inflamm\w*|"
    r"parasit\w*|malaria\w*|polyp\w*|carcinom\w*|melanom\w*|neovascular\w*|drusen|oedema|edema|colitis|"
    r"oesophagitis|esophagitis|leuk(a)?emi\w*)\b",
    re.I,
)


def clean(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(s for s in sentences if s and not DIAGNOSTIC.search(s)).strip()


def _image_png(study: Study) -> bytes:
    s = study.series[0]
    arr = storage.load_arrays(storage.series_key(study.owner_id, study.id, s.id))["image"]
    if s.ndim == 3:
        arr = render.plane_slice(arr, s.spacing, "axial", arr.shape[2] // 2).data
    wc, ww = render.default_window(arr, study.modality, s.meta)
    return render.thumbnail(arr, wc, ww, size=512)


def describe_image(analysis_id: str) -> None:
    """RQ job (llm queue): store a filtered, non-diagnostic description on the analysis result."""
    from app.llm import client

    with session_scope() as db:
        a = db.get(Analysis, analysis_id)
        if a is None or a.status != "completed":
            return
        study = db.get(Study, a.study_id)
        try:
            region = f" The uploader states the body region is: {study.body_part}." if study.body_part else ""
            res = client.chat(
                [{"role": "user", "content": PROMPT + region}],
                max_tokens=220,
                temperature=0.1,
                images=[_image_png(study)],
            )
            text = clean(res.text)
        except Exception:  # noqa: BLE001 - optional enrichment
            log.exception("description of %s failed", analysis_id)
            return
        if text:
            a.result = {**(a.result or {}), "description": text}
            db.commit()
    if not get_settings().is_test:
        client.warm()
