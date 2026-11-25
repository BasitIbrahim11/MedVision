"""Chest radiograph disease layer: validated operating points, gating with the triage, findings it produces."""

from __future__ import annotations

import numpy as np
import pytest

from app.ai import cxr_disease
from app.pipeline import cxr_handler
from app.pipeline.context import Context, SeriesData
from app.services import abnormality_info

CFG = {
    "version": 1,
    "models": {"chex": "densenet121-res224-chex"},
    "categories": {
        "effusion": {"classifier_labels": ["Effusion"], "threshold": 0.6},
        "cardiomegaly": {
            "classifier_labels": ["Cardiomegaly", "Enlarged Cardiomediastinum"],
            "threshold": 0.55,
        },
        "pneumothorax": {"classifier_labels": ["Pneumothorax"], "threshold": 0.5},
    },
    "not_reported": {"edema": "test AUROC below the minimum"},
    "policy": "gated",
    "overlay": {"effusion": False, "cardiomegaly": True, "pneumothorax": False},
    "validation": {
        c: {"n_pos": 10, "n_neg": 90, "sensitivity": 0.7, "specificity": 0.9, "auroc": 0.85}
        for c in ("effusion", "cardiomegaly", "pneumothorax")
    },
}


@pytest.fixture
def cfg(monkeypatch):
    from app.pipeline import cxr_handler

    c = {**CFG}
    monkeypatch.setattr(cxr_disease, "load_config", lambda: c)
    # these tests cover the configured overlays; the ChestX-Det localiser path has its own test below
    monkeypatch.setattr(cxr_handler, "localiser_validated", lambda cat: False)
    return c


def test_category_score_is_mean_of_member_max(cfg):
    outs = [{"Cardiomegaly": 0.4, "Enlarged Cardiomediastinum": 0.8, "Effusion": 0.2}, {"Cardiomegaly": 0.6}]
    s = cxr_disease.category_scores(outs)
    assert s["cardiomegaly"] == pytest.approx(0.7)  # mean(max(0.4, 0.8), 0.6)
    assert s["effusion"] == pytest.approx(0.2)  # members without the label do not count
    assert "edema" not in s  # failed categories are absent from the configuration


def test_reporting_follows_thresholds_and_gating(cfg):
    scores = {"effusion": 0.61, "cardiomegaly": 0.54, "pneumothorax": 0.9}
    assert cxr_disease.reported(scores, "abnormal") == ["effusion", "pneumothorax"]
    assert cxr_disease.reported(scores, "normal") == []  # gated: a normal triage reports nothing
    cfg["policy"] = "independent"
    assert cxr_disease.reported(scores, "normal") == ["effusion", "pneumothorax"]
    assert "sensitivity 70%" in cxr_disease.validation_text("effusion")
    assert cxr_disease.validation_text("edema") == "Not independently evaluated."


def test_every_category_has_a_cited_explanation():
    for cat in cxr_disease.CATEGORY:
        info = abnormality_info.get(f"cxr:disease:{cat}")
        assert info and info["definition"] and info["appearance"] and info["references"], cat


def _ctx():
    img = np.zeros((64, 64), np.float32)
    s = SeriesData(id="S1", label="cxr", ndim=2, image=img, affine=np.eye(3), spacing=[1, 1], meta={})
    return Context(analysis_id="a", owner_id="o", study_id="st", modality="CXR", series=[s]), s


def _run(cfg, dscores, triage_cat, tb_head=False, consolidation=0.0):
    ctx, s = _ctx()
    lesion = {
        "cfg": {"decision_threshold": 0.5},
        "out": {"probability": 0.9 if tb_head else 0.1},
        "regions": [],
        "lb": None,
    }
    targets = ["Left Lung", "Right Lung", "Heart"]
    label_full = np.zeros((64, 64), np.uint8)
    label_full[20:40, 25:45] = 3
    lungs = np.zeros((64, 64), bool)
    triage = {"category": triage_cat, "probability": 0.8}
    cxr_handler._primary(
        ctx,
        s,
        lesion,
        {"Consolidation": consolidation},
        triage,
        lungs,
        lungs,
        {
            "right lung": 0,
            "left lung": 0,
        },  # as the handler passes it (no lung outlined in this synthetic image)
        None,
        dscores,
        ("L1", label_full, targets, None),
    )
    return ctx


def test_findings_are_disease_specific_with_real_overlays_only(cfg):
    ctx = _run(cfg, {"effusion": 0.7, "cardiomegaly": 0.9, "pneumothorax": 0.1}, "abnormal")
    assert ctx.assessment.category == "abnormal"
    assert "pleural effusion" in ctx.assessment.summary and "cardiomegaly" in ctx.assessment.summary
    by = {f.label: f for f in ctx.findings}
    eff, card, ptx = by["Pleural effusion"], by["Cardiomegaly"], by["Pneumothorax"]
    assert eff.status == card.status == "suspected" and ptx.status == "not_detected"
    assert eff.threshold == 0.6 and eff.info_key == "cxr:disease:effusion"
    # effusion overlay was not validated: no region, the compartment is the stated location
    assert not eff.abnormality_ids and eff.location == "Pleural space" and eff.localization_note
    # cardiomegaly overlay validated: the heart segmentation is outlined
    (heart,) = [a for a in ctx.abnormalities if a.id in card.abnormality_ids]
    assert heart.mask_value == 3 and heart.box == [25.0, 20.0, 45.0, 40.0]
    assert not any(
        f.label == "Tuberculosis-pattern abnormality" and f.status == "suspected" for f in ctx.findings
    )


def test_normal_triage_reports_no_disease_under_gating(cfg):
    ctx = _run(cfg, {"effusion": 0.95, "cardiomegaly": 0.9, "pneumothorax": 0.9}, "normal")
    assert ctx.assessment.category == "normal"
    assert all(f.status == "not_detected" for f in ctx.findings)
    assert not ctx.abnormalities


def test_independent_disease_makes_the_film_abnormal(cfg):
    cfg["policy"] = "independent"
    ctx = _run(cfg, {"effusion": 0.1, "cardiomegaly": 0.1, "pneumothorax": 0.95}, "indeterminate")
    assert ctx.assessment.category == "abnormal"
    ptx = next(f for f in ctx.findings if f.label == "Pneumothorax")
    assert ptx.status == "suspected" and ptx.urgency == "urgent"


def test_abnormal_without_specific_disease_stays_generic(cfg):
    ctx = _run(cfg, {"effusion": 0.1, "cardiomegaly": 0.1, "pneumothorax": 0.1}, "abnormal")
    suspected = [f for f in ctx.findings if f.status == "suspected"]
    assert [f.label for f in suspected] == ["Abnormal chest radiograph"]
    assert "without a specific disease pattern" in ctx.assessment.summary


def test_tuberculosis_pattern_is_described_not_diagnosed(cfg):
    ctx = _run(cfg, {"effusion": 0.1, "cardiomegaly": 0.1, "pneumothorax": 0.1}, "abnormal", tb_head=True)
    tb = next(f for f in ctx.findings if f.status == "suspected")
    assert tb.label == "Tuberculosis-pattern abnormality"
    assert "cannot diagnose tuberculosis" in tb.description


def test_pneumonia_pattern_rule_only_keeps_the_tb_label_off(cfg):
    ctx = _run(
        cfg,
        {"effusion": 0.1, "cardiomegaly": 0.1, "pneumothorax": 0.1},
        "abnormal",
        tb_head=True,
        consolidation=0.99,
    )
    suspected = [f.label for f in ctx.findings if f.status == "suspected"]
    assert suspected == ["Abnormal chest radiograph"]  # no TB label, and no unvalidated consolidation finding
    assert not any("onsolidation" in f.label for f in ctx.findings)


def test_unreported_categories_are_listed_as_not_assessed(cfg):
    from app.pipeline.cxr_handler import NOT_ASSESSED

    ctx, s = _ctx()
    ctx.series = []
    cxr_handler.handle_cxr(ctx)
    lim = next(lim for lim in ctx.limitations if lim.startswith(NOT_ASSESSED))
    assert "pulmonary oedema" in lim  # 'edema' is in not_reported of the test configuration


def test_localiser_outlines_reported_findings_only(cfg, monkeypatch):
    """A validated localiser category is outlined from the localiser's own map (one region per component); a finding
    whose category has no localiser region keeps its configured outline (heart) instead of losing it."""
    from app.ai import specialist as sp
    from app.pipeline import cxr_handler

    loc_cfg = {"id": "medvision-cxr-lesion-segment", "classes": ["effusion", "cardiomegaly"], "pixel_threshold": {"effusion": 0.5, "cardiomegaly": 0.5}, "min_region_fraction": 0.001}  # fmt: skip
    maps = np.zeros((2, 64, 64), np.float32)
    maps[0, 50:60, 5:20] = 0.9  # one effusion region, lower left of the image
    monkeypatch.setattr(cxr_handler, "localiser_validated", lambda cat: True)
    monkeypatch.setattr(sp, "load_config", lambda stem: loc_cfg)
    monkeypatch.setattr(sp, "segment", lambda stem, img: (maps, {"device": "cpu", "runtime_ms": 1.0}))
    monkeypatch.setattr(
        cxr_handler.registry,
        "card",
        lambda mid: {"name": mid, "version": "1", "task": "t", "limitations": []},
    )
    ctx = _run(cfg, {"effusion": 0.7, "cardiomegaly": 0.9, "pneumothorax": 0.1}, "abnormal")
    by = {f.label: f for f in ctx.findings}
    eff, card = by["Pleural effusion"], by["Cardiomegaly"]
    (region,) = [a for a in ctx.abnormalities if a.id in eff.abnormality_ids]
    assert region.model_id == "medvision-cxr-lesion-segment" and region.box == [5.0, 50.0, 20.0, 60.0]
    (heart,) = [
        a for a in ctx.abnormalities if a.id in card.abnormality_ids
    ]  # empty localiser map -> heart outline
    assert heart.mask_value == 3
    assert not by["Pneumothorax"].abnormality_ids  # not reported -> never outlined
