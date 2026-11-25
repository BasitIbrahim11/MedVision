"""Diagnosis view, abnormality highlighting, image-driven treatment and comparison rules (no model weights)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
from conftest import register
from helpers import png_bytes, synthetic_cxr_like
from PIL import Image

from app.ai import cxr_lesion
from app.core.db import session_scope
from app.db_models import Analysis
from app.pipeline.compare import comparability
from app.services import abnormality_info, storage


def _study(client) -> dict:
    r = client.post(
        "/api/studies",
        files={"files": ("x.png", png_bytes(synthetic_cxr_like(256)), "image/png")},
        data={"title": "synthetic", "modality": "CXR"},
    )
    assert r.status_code == 201, r.text
    return r.json()


def _finding(fid, label, status, **kw):
    base = {
        "id": fid,
        "label": label,
        "category": "pathology",
        "status": status,
        "score": 0.8 if status != "not_detected" else 0.1,
        "threshold": 0.5,
        "score_semantics": "",
        "calibrated": False,
        "model_id": "medvision-cxr-lesion",
        "series_id": "S",
        "localization_ids": [],
        "location": "",
        "location_basis": "",
        "description": "",
        "urgency": None,
        "urgency_basis": "",
        "evidence_ids": [],
    }
    return {**base, **kw}


def _insert(study: dict, owner_id: str, result: dict, status: str = "completed") -> str:
    with session_scope() as db:
        a = Analysis(study_id=study["id"], owner_id=owner_id, status=status, result=result)
        db.add(a)
        db.flush()
        return a.id


def _result(study: dict, findings: list, abnormalities=(), localizations=()) -> dict:
    return {
        "pipeline_version": "test",
        "route": study["modality"],  # radiology studies route by modality (pipeline.routing)
        "modality": {
            "resolved": "CXR",
            "source": "user",
            "clip_ranking": [],
            "clip_agrees": True,
            "notes": [],
        },
        "supported": True,
        "findings": findings,
        "localizations": list(localizations),
        "abnormalities": list(abnormalities),
        "measurements": [],
        "evidence": [],
        "limitations": [],
        "warnings": [],
        "quality": {},
        "models": [],
    }


def test_running_analysis_exposes_no_partial_result(client):
    user = register(client)
    study = _study(client)
    aid = _insert(study, user["id"], {"findings": "partial"}, status="running")
    body = client.get(f"/api/analyses/{aid}").json()
    assert body["status"] == "running" and body["result"] is None
    assert client.get(f"/api/analyses/{aid}/diagnosis").status_code == 409


def test_diagnosis_view_lists_only_genuine_regions_primary_first(client):
    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    locs = [
        {
            "id": "L1",
            "series_id": sid,
            "kind": "mask",
            "source": "segmentation",
            "label": "Lesion regions",
            "model_id": "medvision-cxr-lesion",
            "labels": {"1": "1: Cavity"},
            "colors": {"1": "#a855f7"},
            "description": "",
        },
        {
            "id": "L2",
            "series_id": sid,
            "kind": "heatmap",
            "source": "attribution",
            "label": "Grad-CAM",
            "model_id": "xrv-densenet121-all",
            "description": "",
        },
    ]
    abns = [
        {
            "id": "A1",
            "finding_id": "F1",
            "label": "Cavity",
            "series_id": sid,
            "model_id": "medvision-cxr-lesion",
            "source": "segmentation",
            "localization_id": "L1",
            "mask_value": 1,
            "box": [1, 2, 30, 40],
            "location": "right lung, upper zone",
            "location_basis": "",
            "size": "",
            "description": "",
            "info_key": "cxr:Cavity",
        },
        # an abnormality wrongly pointing at an attention map must never be shown as a location
        {
            "id": "A2",
            "finding_id": "F2",
            "label": "bogus",
            "series_id": sid,
            "model_id": "xrv-densenet121-all",
            "source": "segmentation",
            "localization_id": "L2",
            "location": "",
            "location_basis": "",
            "size": "",
            "description": "",
        },
    ]
    findings = [
        _finding(
            "F2",
            "Consolidation",
            "suspected",
            model_id="xrv-densenet121-all",
            abnormality_ids=["A2"],
            series_id=sid,
            score=0.95,
        ),
        _finding(
            "F1",
            "Tuberculosis-pattern abnormality",
            "suspected",
            abnormality_ids=["A1"],
            primary=True,
            info_key="cxr:tb_pattern",
            validation="measured",
            series_id=sid,
        ),
        _finding("F3", "Effusion", "not_detected", model_id="xrv-densenet121-all", series_id=sid),
    ]
    aid = _insert(study, user["id"], _result(study, findings, abns, locs))
    view = client.get(f"/api/analyses/{aid}/diagnosis").json()
    # raw secondary label scores are never shown as diagnoses (nor as negatives)
    assert [d["label"] for d in view["diagnoses"]] == ["Tuberculosis-pattern lung abnormality"]
    (tb,) = view["diagnoses"]
    assert tb["state"] == "pending" and not tb["confirmed"] and tb["main_abnormality_id"] == "A1"
    assert tb["abnormalities"][0]["info"]["references"]
    assert tb["abnormalities"][0]["localization"]["source"] == "segmentation"
    assert "technical" not in tb and "score" not in tb["abnormalities"][0]  # technical details: admins only
    assert not view["no_abnormality"] and view["negatives"] == []
    tech = client.get(f"/api/analyses/{aid}/diagnosis?technical=true").json()  # the test user is an admin
    assert tech["diagnoses"][0]["technical"]["component"]


def test_no_abnormality_diagnosis_and_treatment(client):
    user = register(client)
    study = _study(client)
    aid = _insert(
        study,
        user["id"],
        _result(study, [_finding("F1", "Tuberculosis-pattern abnormality", "not_detected", primary=True)]),
    )
    view = client.get(f"/api/analyses/{aid}/diagnosis").json()
    assert view["no_abnormality"] and "No abnormality identified" in view["summary"]
    r = client.post("/api/treatment", json={"analysis_id": aid})
    assert r.status_code == 202, r.text
    b = r.json()
    assert b["status"] == "completed" and b["content"]["no_abnormality"]
    assert b["content"]["message"] == "No abnormality detected by the current model"
    assert "does not rule out disease" in b["content"]["note"]
    assert b["content"]["sections"] == [] and b["content"]["evidence"] == []


def test_treatment_only_accepts_positive_findings_of_the_analysis(client):
    user = register(client)
    study = _study(client)
    aid = _insert(
        study,
        user["id"],
        _result(
            study, [_finding("F1", "Pneumothorax", "suspected"), _finding("F2", "Effusion", "not_detected")]
        ),
    )
    assert client.post("/api/treatment", json={"analysis_id": aid, "finding_ids": ["F2"]}).status_code == 422
    assert (
        client.post("/api/treatment", json={"condition": "anything"}).status_code == 422
    )  # no free-text topics


def test_overlay_value_filter_renders_one_region(client):
    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    mask = np.zeros((256, 256), np.uint8)
    mask[10:50, 10:50] = 1
    mask[100:150, 100:150] = 2
    key = f"{user['id']}/test/lesions"
    storage.save_arrays(key, mask=mask)
    loc = {
        "id": "L1",
        "series_id": sid,
        "kind": "mask",
        "source": "segmentation",
        "label": "Lesion regions",
        "model_id": "medvision-cxr-lesion",
        "storage_key": key,
        "labels": {"1": "a", "2": "b"},
        "colors": {"1": "#ff0000", "2": "#00ff00"},
        "description": "",
    }
    aid = _insert(study, user["id"], _result(study, [], localizations=[loc]))
    png = client.get(f"/api/analyses/{aid}/overlay/L1?plane=image&index=0&value=2")
    assert png.status_code == 200
    rgba = np.array(Image.open(io.BytesIO(png.content)))
    drawn = rgba[..., 3] > 0
    assert drawn.any() and not rgba[drawn][:, 0].any()  # only the green (value 2) region is drawn
    assert client.get(f"/api/analyses/{aid}/overlay/L1?plane=image&index=0&value=9").status_code == 404


def test_comparability_states_projection_and_modality_limits():
    def st(modality, view=None, spacing=(0.2, 0.2)):
        meta = {"ViewPosition": view, "PixelSpacing": list(spacing)} if view else {}
        return SimpleNamespace(modality=modality, series=[SimpleNamespace(meta=meta, spacing=[1, 1, 1])])

    assert comparability([st("CXR"), st("CT")])["level"] == "not comparable"
    lim = comparability([st("CXR", "AP"), st("CXR", "PA")])
    assert lim["level"] == "limited" and any("Projections differ" in n for n in lim["notes"])
    same = comparability([st("CXR", "PA"), st("CXR", "PA")])
    assert same["level"] == "comparable" and any("same patient" in n for n in same["notes"])
    a, b = st("CXR", "PA"), st("CXR", "PA")
    a.patient_ref, b.patient_ref = "P-1", "P-2"
    assert comparability([a, b])["level"] == "not comparable"


def test_every_lesion_group_has_a_cited_explanation():
    for group in cxr_lesion.GROUPS:
        info = abnormality_info.get(f"cxr:{group}")
        assert info and info["definition"] and info["references"], group
    for key in abnormality_info.INFO:
        for ref in abnormality_info.get(key)["references"]:
            assert ref["url"].startswith("https://"), ref


def test_letterbox_geometry_roundtrip_and_component_grouping():
    img = np.zeros((600, 400), np.uint8)
    lb = cxr_lesion.letterbox(img)
    assert lb.x.shape == (512, 512) and lb.pad == (0, 100) and lb.side == 600
    mask = np.zeros((600, 400), bool)
    mask[100:200, 50:150] = True
    small = cxr_lesion.letterbox_mask(mask, lb)
    back = cxr_lesion.unletterbox(small.astype(np.float32), lb) >= 0.5
    inter = (back & mask).sum() / (back | mask).sum()
    assert back.shape == mask.shape and inter > 0.9
    maps = np.zeros((len(cxr_lesion.CHANNELS), 512, 512), np.float32)
    maps[0, 50:90, 50:90] = 0.9
    maps[cxr_lesion.CHANNELS.index("Cavity"), 50:90, 50:90] = 0.8
    maps[0, 300:310, 300:310] = 0.9  # 100 px: below a 200 px minimum size
    out = cxr_lesion.lesions(maps, {"pixel_threshold": 0.5, "min_component_px": 200})
    assert [x.group for x in out] == ["Cavity"] and out[0].area_px == 1600


def test_clinical_evidence_never_names_components_or_scores(client):
    from app.agent import clinical
    from app.db_models import Study

    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    findings = [
        _finding(
            "F1",
            "Tuberculosis-pattern abnormality",
            "suspected",
            primary=True,
            calibrated=True,
            score=0.93,
            threshold=0.41,
            series_id=sid,
        ),
        _finding("F2", "Effusion", "suspected", model_id="xrv-densenet121-all", series_id=sid, score=0.61),
    ]
    aid = _insert(study, user["id"], _result(study, findings))
    with session_scope() as db:
        a, st = db.get(Analysis, aid), db.get(Study, study["id"])
        text = " ".join(e.title + " " + e.excerpt + " " + e.source for e in clinical.image_evidence(a, st))
        assert "Likelihood high" in text and "not clinician-reviewed" in text
        assert "Effusion" not in text  # raw secondary label scores are not reasoned about
        for banned in ("xrv", "densenet", "medvision-cxr", "0.93", "0.61", "threshold", "score"):
            assert banned not in text.lower(), banned
        a.reviews = {
            "F1": {
                "decision": "confirmed",
                "reviewer": "Dr A",
                "reviewer_id": "x",
                "at": "2026-11-09",
                "note": "",
            }
        }
        text = " ".join(e.excerpt for e in clinical.image_evidence(a, st))
        assert "Clinician-confirmed" in text


def test_planner_routes_requests():
    from app.agent.orchestrator import plan

    assert plan("What is pneumothorax?", has_study=False) == "knowledge"
    assert plan("Write a detailed report", has_study=True) == "report"
    assert plan("Compare with the previous scan", has_study=True) == "compare"
    assert plan("How should this be treated?", has_study=True) == "treatment"
    assert plan("Where is the abnormality?", has_study=True) == "interpret"


def test_legacy_analysis_gets_abnormalities_from_its_genuine_localisations(client):
    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    locs = [
        {
            "id": "L1",
            "series_id": sid,
            "kind": "bbox3d",
            "source": "detection",
            "label": "Nodule candidate",
            "model_id": "monai-lung-nodule-retinanet",
            "box": [1, 2, 3, 9, 9, 9],
            "slices": [3, 4, 5],
            "description": "",
        },
        {
            "id": "L2",
            "series_id": sid,
            "kind": "heatmap",
            "source": "attribution",
            "label": "Grad-CAM",
            "model_id": "xrv-densenet121-all",
            "description": "",
        },
    ]
    findings = [
        _finding(
            "F1",
            "Pulmonary nodule candidate",
            "suspected",
            model_id="monai-lung-nodule-retinanet",
            localization_ids=["L1", "L2"],
            location="right upper lobe",
            series_id=sid,
        )
    ]
    res = _result(study, findings, localizations=locs)
    del res["abnormalities"]  # pipeline 1.0 results have no abnormality records
    aid = _insert(study, user["id"], res)
    view = client.get(f"/api/analyses/{aid}/diagnosis").json()
    (card,) = view["diagnoses"]
    assert view["outdated"] and card["label"] == "Pulmonary nodule"
    assert [x["localization_id"] for x in card["abnormalities"]] == ["L1"]  # never the attention map
    assert card["abnormalities"][0]["slices"] == [3, 4, 5] and card["abnormalities"][0]["info"]


def test_report_finalisation_requires_review_and_uses_confirmed_findings_only(client, monkeypatch):
    from app.schemas.evidence import GroundedAnswer, Verification
    from app.services import grounded

    def fake_generate(task, *, evidence, **kw):
        confirmed_only = "ONLY clinician-confirmed" in task
        return GroundedAnswer(
            answer="## Impression\n1. Consolidation in the left upper zone [IMG-1]."
            + (" (final)" if confirmed_only else " (draft)"),
            detail="balanced",
            evidence=evidence,
            verification=Verification(
                method="test", claims=[], supported=1, weak=0, unsupported=0, removed_content=[]
            ),
            evidence_sufficiency="limited",
        )

    monkeypatch.setattr(grounded, "generate", fake_generate)
    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    findings = [
        _finding("F1", "Tuberculosis-pattern abnormality", "suspected", primary=True, series_id=sid),
        _finding(
            "F2",
            "Pulmonary nodule candidate",
            "suspected",
            model_id="monai-lung-nodule-retinanet",
            series_id=sid,
        ),
    ]
    aid = _insert(study, user["id"], _result(study, findings))
    rep = client.post("/api/reports", json={"analysis_id": aid, "detail": "short"}).json()
    rep = client.get(f"/api/reports/{rep['id']}").json()
    titles = [s["title"] for s in rep["content"]["sections"]]
    body = " ".join(s["body"] for s in rep["content"]["sections"])
    assert rep["content"]["review_status"] == "draft" and "Clinician-confirmed findings" not in titles
    assert (
        "pending clinician review" not in body
        and "not been reviewed by a clinician" in rep["content"]["disclaimer"]
    )
    for banned in ("medvision-cxr", "monai", "xrv", "Limitations", "Models used"):
        assert banned not in body and banned not in titles
    r = client.post(f"/api/reports/{rep['id']}/finalise")
    assert r.status_code == 409 and "Review these findings" in r.json()["detail"]
    client.post(f"/api/analyses/{aid}/reviews", json={"finding_id": "F1", "decision": "confirmed"})
    client.post(f"/api/analyses/{aid}/reviews", json={"finding_id": "F2", "decision": "rejected"})
    assert client.post(f"/api/reports/{rep['id']}/finalise").status_code == 202
    final = client.get(f"/api/reports/{rep['id']}").json()["content"]
    text = " ".join(s["body"] for s in final["sections"])
    assert final["review_status"] == "final" and final["signed_by"] == "Ada Admin"
    assert "Tuberculosis-pattern lung abnormality" in text and "Pulmonary nodule" not in text
    assert "(final)" in text and "pending clinician review" not in text


def test_pubmed_responses_are_cached(monkeypatch):
    import httpx

    from app.rag import pubmed

    store: dict = {}

    class FakeRedis:
        def get(self, k):
            return store.get(k)

        def setex(self, k, ttl, v):
            store[k] = v

    calls = []

    def live(endpoint, params):
        calls.append(endpoint)
        return httpx.Response(200, json={"esearchresult": {"idlist": ["1", "2"]}})

    monkeypatch.setattr(pubmed, "jobs", SimpleNamespace(redis_conn=lambda: FakeRedis()))
    monkeypatch.setattr(pubmed, "_get_live", live)
    assert pubmed.search("pleural effusion") == ["1", "2"]
    assert pubmed.search("pleural effusion") == ["1", "2"]
    assert calls == ["esearch.fcgi"]  # second identical search served from the cache
