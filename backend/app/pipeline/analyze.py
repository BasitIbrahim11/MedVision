"""Analysis orchestration: modality validation -> specialised model handler -> evidence."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

import numpy as np

from app.ai import modality as modality_ai
from app.ai.registry import MODALITY_SUPPORT
from app.core.config import get_settings
from app.core.db import session_scope
from app.db_models import Analysis, Study
from app.imaging import render
from app.pipeline import anatomy, image_quality, observations, routing
from app.pipeline.context import Context, SeriesData
from app.schemas.analysis import AnalysisResult, ModalityAssessment
from app.services import jobs, storage

log = logging.getLogger("medvision.pipeline")
PIPELINE_VERSION = "1.6.0"
NONMEDICAL_REFUSE = 0.5

GENERAL_LIMITATIONS = [
    "MedVision is research-grade clinical decision support. Every output requires review by a qualified "
    "clinician and must not be used as a standalone diagnosis.",
    "Model scores are not calibrated probabilities and do not prove clinical correctness.",
    "Absence of a reported finding does not exclude disease.",
]


def load_series(study: Study) -> list[SeriesData]:
    out = []
    for s in study.series:
        arrays = storage.load_arrays(storage.series_key(study.owner_id, study.id, s.id))
        out.append(
            SeriesData(
                id=s.id,
                label=s.label,
                ndim=s.ndim,
                image=arrays["image"],
                affine=arrays.get("affine", np.eye(4)),
                spacing=list(s.spacing),
                meta=s.meta,
                display=arrays.get("display"),
            )
        )
    return out


def representative_slice(s: SeriesData, modality: str) -> np.ndarray:
    if s.ndim == 2:
        return s.image
    if modality == "CT":
        view = render.plane_slice(s.image, s.spacing, "axial", s.image.shape[2] // 2)
        return render.apply_window(view.data, 40, 400)
    # MR / other volumes: the axial slice with most non-zero signal near the middle
    k = s.image.shape[2] // 2
    return render.plane_slice(s.image, s.spacing, "axial", k).data


def check_modality(study: Study, series: list[SeriesData]) -> ModalityAssessment:
    img = representative_slice(series[0], study.modality)
    ranking, _ = modality_ai.classify([modality_ai.to_rgb8(img)])
    ranking = ranking[0]
    agree = modality_ai.agrees(study.modality, ranking)
    notes = []
    if not agree:
        notes.append(
            f"BiomedCLIP ranks {ranking[0][0]} ({ranking[0][1]:.0%}) first; declared modality "
            f"{study.modality} is not among its top-2 predictions."
        )
    return ModalityAssessment(
        resolved=study.modality,
        source=study.modality_source,
        clip_ranking=ranking[:5],
        clip_agrees=agree,
        notes=notes,
    )


def analyze(ctx: Context, study: Study) -> AnalysisResult:
    ctx.progress("validating modality (BiomedCLIP)")
    assessment = check_modality(study, ctx.series)
    top_code, top_p = assessment.clip_ranking[0]
    supported = True
    if top_code == "NONMED" and top_p >= NONMEDICAL_REFUSE and not ctx.force:
        ctx.unsupported_reason = (
            f"The image does not appear to be a medical image (BiomedCLIP: non-medical "
            f"{top_p:.0%}). No diagnostic model was run."
        )
    elif not assessment.clip_agrees and study.modality_source == "user" and not ctx.force:
        ctx.unsupported_reason = (
            f"Declared modality {study.modality} conflicts with the image content ({assessment.notes[0]}) "
            "Confirm the modality and re-run with 'force' if the declaration is correct."
        )
    elif not assessment.clip_agrees:
        ctx.warnings.extend(assessment.notes)

    route, reason = routing.resolve(study.modality, study.body_part, study.specimen)
    handler = routing.runner(route)
    if not ctx.unsupported_reason:
        if handler is None:
            name = MODALITY_SUPPORT.get(study.modality, {}).get("name", study.modality)
            ctx.unsupported_reason = (
                reason
                or f"No disease-detection model for {name} is installed, so no diagnostic findings are reported."
            ) + " The image is described from its measured properties only."
        else:
            handler(ctx)
    if ctx.unsupported_reason:
        supported = False
    ctx.progress("anatomical structures")
    anatomy.add_structures(ctx)
    ctx.progress("assembling evidence")
    ctx.build_image_evidence()
    obs = observations.build(ctx, supported)
    overall = ctx.assessment or observations.default_assessment(ctx, supported)
    quality = {s.id: s.meta.get("_quality", {}) for s in ctx.series}
    return AnalysisResult(
        pipeline_version=PIPELINE_VERSION,
        route=route,
        modality=assessment,
        supported=supported,
        unsupported_reason=ctx.unsupported_reason,
        quality=quality,
        models=ctx.models,
        findings=ctx.findings,
        localizations=ctx.localizations,
        abnormalities=ctx.abnormalities,
        measurements=ctx.measurements,
        evidence=ctx.evidence,
        limitations=GENERAL_LIMITATIONS + ctx.limitations,
        warnings=ctx.warnings,
        assessment=overall,
        structures=ctx.structures,
        structures_note=ctx.structures_note,
        observations=obs,
        quality_report=image_quality.report(ctx),
    )


def run_analysis(analysis_id: str, force: bool = False) -> None:
    """RQ job entrypoint."""
    t0 = time.perf_counter()
    with session_scope() as db:
        a = db.get(Analysis, analysis_id)
        if a is None or a.status == "completed":  # idempotent: a batch may already have run this analysis
            return
        a.status, a.progress = "running", "loading images"
        db.commit()
        study = db.get(Study, a.study_id)
        try:
            series = load_series(study)
            for s, row in zip(series, study.series, strict=True):
                s.meta = {**row.meta, "_quality": row.quality}
            ctx = Context(
                analysis_id=a.id,
                owner_id=study.owner_id,
                study_id=study.id,
                modality=study.modality,
                series=series,
                body_part=study.body_part,
                specimen=study.specimen,
                force=force,
            )

            def publish(stage: str) -> None:
                a.progress = stage[:120]
                db.commit()

            ctx.on_progress = publish
            result = analyze(ctx, study)
            a.result = result.model_dump(mode="json")
            a.status, a.progress = "completed", ""
            if result.supported and not get_settings().is_test:  # warm the assistant's literature context
                jobs.enqueue("llm", "app.agent.orchestrator.prefetch_evidence", a.id)
            elif not get_settings().is_test:  # no disease model: add a general (non-diagnostic) description
                jobs.enqueue("llm", "app.agent.describe.describe_image", a.id)
        except Exception as exc:  # surfaced to the user; full trace in logs
            log.exception("analysis %s failed", analysis_id)
            a.status, a.error, a.progress = "failed", f"{exc.__class__.__name__}: {exc}", ""
        a.runtime_ms = round((time.perf_counter() - t0) * 1000, 1)
        a.completed_at = datetime.now(UTC)
