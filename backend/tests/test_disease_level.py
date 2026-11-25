"""Disease-level decision when the class is uncertain (scripts/select_disease_level.py cut-offs)."""

from __future__ import annotations

import numpy as np

from app.ai import specialist as sp
from app.pipeline import specialist as steps
from app.pipeline.context import Context, SeriesData

STEM = "gi_endoscopy_v1"


def _run(monkeypatch, probs: dict, disease_level: dict | None):
    classes = list(probs)
    cfg = {"id": "medvision-gi-endoscopy", "classes": classes, "decision": {"abstain_below": 0.9}}
    if disease_level:
        cfg["disease_level"] = disease_level
    monkeypatch.setattr(sp, "load_config", lambda stem: cfg)
    monkeypatch.setattr(sp, "classify", lambda stem, image: (probs, {"device": "cpu"}))
    monkeypatch.setattr(steps, "validation_text", lambda stem, cls=None: "test")
    s = SeriesData(id="S1", label="endo", ndim=2, image=np.zeros((32, 32, 3), np.uint8), affine=np.eye(3), spacing=[1, 1], meta={})  # fmt: skip
    ctx = Context(analysis_id="a", owner_id="o", study_id="st", modality="ENDO", series=[s])
    ctx.record_model = lambda *a, **k: None  # registry lookups are not under test
    return ctx, steps.classify(ctx, s, STEM)


LEVEL = {
    "abnormal_at_or_above": 0.87,
    "normal_at_or_below": None,
    "test": {"abnormal_side": {"n": 25, "precision": 0.96}},
}
ABSTAINED = {"esophagitis": 0.71, "barretts": 0.28, "normal_z_line": 0.01}


def test_uncertain_type_but_clearly_abnormal_is_reported_without_asserting_a_class(monkeypatch):
    ctx, (top, decided, fid) = _run(monkeypatch, ABSTAINED, LEVEL)
    f = next(f for f in ctx.findings if f.id == fid)
    assert not decided and f.status == "suspected" and "type not confirmed" in f.label
    assert "oesophagitis" in f.label.lower() and "barrett" in f.label.lower()  # both candidates named
    assert ctx.assessment.category == "abnormal" and "96%" in f.validation


def test_without_a_validated_cut_off_the_result_stays_indeterminate(monkeypatch):
    ctx, (_, decided, fid) = _run(monkeypatch, ABSTAINED, None)
    assert not decided and ctx.assessment.category == "indeterminate"
    assert next(f for f in ctx.findings if f.id == fid).status == "indeterminate"


def test_mixed_normal_and_abnormal_candidates_below_the_cut_off_stay_indeterminate(monkeypatch):
    ctx, _ = _run(monkeypatch, {"esophagitis": 0.5, "normal_z_line": 0.45, "barretts": 0.05}, LEVEL)
    assert ctx.assessment.category == "indeterminate"
