"""Unified study workflow: shared analysis reuse, modality/input routing, triage bands, safe descriptions."""

from __future__ import annotations

import numpy as np
from conftest import needs_weights, register
from helpers import png_bytes, synthetic_cxr_like
from test_diagnosis import _finding, _insert, _result, _study

from app.agent import describe


@needs_weights("biomedclip")
def test_study_analysis_is_shared_between_sections(client):
    register(client)
    study = client.post(
        "/api/studies",
        files={"files": ("us.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"modality": "US"},
    ).json()
    first = client.post(f"/api/studies/{study['id']}/analysis").json()
    second = client.post(f"/api/studies/{study['id']}/analysis").json()
    assert first["id"] == second["id"]  # reused: opening another section never repeats inference
    assert second["status"] == "completed"
    listed = client.get(f"/api/analyses?study_id={study['id']}").json()
    assert len(listed) == 1


@needs_weights("biomedclip")
@needs_weights("medvision", "brain_mri_2d_v1.pt")
@needs_weights("medvision", "brain_mri_2d_v1.json")
def test_single_image_mri_is_analysed_without_brats_sequences(client):
    register(client)
    yy, xx = np.mgrid[:256, :256]
    head = (((yy - 128) / 110) ** 2 + ((xx - 128) / 90) ** 2 < 1).astype(np.float32)
    img = (head * 120 + (((yy - 100) ** 2 + (xx - 150) ** 2) < 400) * 100).astype(np.uint8)
    study = client.post(
        "/api/studies", files={"files": ("brain.png", png_bytes(img), "image/png")}, data={"modality": "MR"}
    ).json()
    a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": True}).json()
    res = client.get(f"/api/analyses/{a['id']}").json()["result"]
    assert res["supported"], res["unsupported_reason"]
    assert "four co-registered sequences" not in res["unsupported_reason"]
    assert res["assessment"]["category"] in ("normal", "indeterminate", "abnormal")
    assert any(m["model_id"] == "medvision-brain-mri-2d" for m in res["models"])
    tumour = next(f for f in res["findings"] if f["primary"])
    if tumour["status"] == "not_detected":
        assert not tumour["abnormality_ids"]  # never an outline without a detected tumour


@needs_weights("medvision", "cxr_triage_v1.json")
def test_triage_bands_follow_the_validated_cut_offs():
    from app.ai import cxr_triage

    cfg = cxr_triage.load_config()
    assert cfg["normal_below"] <= cfg["threshold"] <= cfg["abnormal_at_or_above"]
    n = len(cxr_triage.FEATURES)
    assert len(cfg["coef"]) == n
    # moving along the coefficient direction moves the decision monotonically through the three bands
    w = np.array(cfg["coef"])
    cats = [cxr_triage.assess(list(w * t / max(np.dot(w, w), 1e-9)))["category"] for t in (-20, 0, 20)]
    order = {"normal": 0, "indeterminate": 1, "abnormal": 2}
    assert [order[c] for c in cats] == sorted(order[c] for c in cats)
    assert cats[0] == "normal" and cats[-1] == "abnormal"


def test_visual_description_drops_diagnostic_sentences():
    text = (
        "Axial T2-weighted MRI of the brain at the level of the lateral ventricles. "
        "There is a large mass in the right frontal lobe suggesting glioma. "
        "Grey and white matter are clearly differentiated. The study appears normal."
    )
    out = describe.clean(text)
    assert "lateral ventricles" in out and "differentiated" in out
    assert "mass" not in out and "glioma" not in out and "normal" not in out


def test_inconclusive_image_gets_no_condition_specific_treatment(client):
    user = register(client)
    study = _study(client)
    result = _result(
        study,
        [
            _finding(
                "F1",
                "Indeterminate chest radiograph",
                "indeterminate",
                primary=True,
                model_id="medvision-cxr-triage",
            )
        ],
    )
    result["assessment"] = {"category": "indeterminate", "summary": "Indeterminate", "basis": ""}
    aid = _insert(study, user["id"], result)
    b = client.post("/api/treatment", json={"analysis_id": aid}).json()
    assert b["status"] == "completed" and b["content"]["inconclusive"]
    assert b["content"]["sections"] == [] and "could not decide" in b["content"]["note"]
    view = client.get(f"/api/analyses/{aid}/diagnosis").json()
    assert view["assessment"]["category"] == "indeterminate"
    assert view["diagnoses"][0]["status"] == "indeterminate"


def test_editing_study_details_keeps_images_analyses_and_dicom_metadata(client):
    from app.services import storage

    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    aid = _insert(
        study,
        user["id"],
        _result(study, [_finding("F1", "Airspace consolidation", "suspected", primary=True)]),
    )
    key = storage.series_key(user["id"], study["id"], sid)
    before_pixels = storage.load_arrays(key)["image"].copy()
    before_meta = client.get(f"/api/studies/{study['id']}").json()["series"][0]["meta"]

    r = client.patch(
        f"/api/studies/{study['id']}",
        json={"title": "  Renamed  ", "notes": "cough 3 weeks", "body_part": "chest", "patient_ref": "P-1"},
    )
    assert r.status_code == 200, r.text
    s = r.json()
    assert (s["title"], s["notes"], s["body_part"], s["patient_ref"]) == (
        "Renamed",
        "cough 3 weeks",
        "chest",
        "P-1",
    )
    assert s["series"][0]["meta"] == before_meta  # source metadata untouched
    assert np.array_equal(storage.load_arrays(key)["image"], before_pixels)  # image untouched
    assert client.get(f"/api/analyses/{aid}").json()["status"] == "completed"  # analysis kept

    assert client.patch(f"/api/studies/{study['id']}", json={"title": "   "}).status_code == 422
    assert client.patch(f"/api/studies/{study['id']}", json={"modality": "NOPE"}).status_code == 422
    assert (
        client.get(f"/api/studies/{study['id']}").json()["title"] == "Renamed"
    )  # failed edits change nothing


def test_corrected_modality_makes_earlier_analysis_outdated(client):
    from app.core.db import session_scope
    from app.db_models import Analysis, Study
    from app.services import study_analysis

    user = register(client)
    study = _study(client)
    res = _result(study, [])
    res["pipeline_version"] = study_analysis.pipeline_version()
    aid = _insert(study, user["id"], res)
    with session_scope() as db:
        st = db.get(Study, study["id"])
        assert study_analysis.ensure(db, st)[0].id == aid  # current for its modality (CXR)
    client.patch(f"/api/studies/{study['id']}", json={"modality": "XR"})
    with session_scope() as db:
        st, a = db.get(Study, study["id"]), db.get(Analysis, aid)
        assert a.status == "completed"  # kept ...
        assert not study_analysis.is_current(a, st)  # ... but no longer the study's current analysis


def test_regions_are_real_and_clinically_named(client):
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
            "labels": {"1": "1"},
        },
        {
            "id": "L2",
            "series_id": sid,
            "kind": "heatmap",
            "source": "attribution",
            "label": "Grad-CAM",
            "model_id": "xrv-densenet121-all",
        },
    ]
    abns = [
        {
            "id": "A1",
            "finding_id": "F1",
            "label": "Consolidation / infiltrate",
            "series_id": sid,
            "model_id": "medvision-cxr-lesion",
            "source": "segmentation",
            "localization_id": "L1",
            "mask_value": 1,
            "box": [10, 10, 40, 40],
        },
        {
            "id": "A2",
            "finding_id": "F2",
            "label": "x",
            "series_id": sid,
            "model_id": "xrv-densenet121-all",
            "source": "attribution",
            "localization_id": "L2",
        },
    ]
    findings = [
        _finding(
            "F1",
            "Tuberculosis-pattern abnormality",
            "suspected",
            primary=True,
            abnormality_ids=["A1"],
            series_id=sid,
        ),
        _finding(
            "F2",
            "Effusion",
            "suspected",
            model_id="xrv-densenet121-all",
            exploratory=True,
            abnormality_ids=["A2"],
            series_id=sid,
        ),
    ]
    aid = _insert(study, user["id"], _result(study, findings, abns, locs))
    regions = client.get(f"/api/analyses/{aid}/regions").json()
    assert [(r["key"], r["label"], r["mask_value"]) for r in regions] == [
        ("A1", "Tuberculosis-pattern lung abnormality", 1)
    ]  # no attention maps, no raw secondary scores


def test_indeterminate_regions_are_named_by_the_area(client):
    """An indeterminate whole-image result does not label its outlined areas with the verdict itself."""
    user = register(client)
    study = _study(client)
    sid = study["series"][0]["id"]
    locs = [{"id": "L1", "series_id": sid, "kind": "mask", "source": "segmentation", "label": "Lesion regions",
             "model_id": "medvision-cxr-lesion", "labels": {"1": "1", "2": "2"}}]  # fmt: skip
    abns = [
        {"id": f"A{k}", "finding_id": "F1", "label": "Area of possible abnormality", "series_id": sid,
         "model_id": "medvision-cxr-lesion", "source": "segmentation", "localization_id": "L1", "mask_value": k}
        for k in (1, 2)
    ]  # fmt: skip
    findings = [
        _finding(
            "F1",
            "Indeterminate chest radiograph",
            "indeterminate",
            primary=True,
            abnormality_ids=["A1", "A2"],
            series_id=sid,
        )  # fmt: skip
    ]
    aid = _insert(study, user["id"], _result(study, findings, abns, locs))
    labels = [r["label"] for r in client.get(f"/api/analyses/{aid}/regions").json()]
    assert labels == ["Area of possible abnormality (1)", "Area of possible abnormality (2)"]


def test_reports_and_treatment_lists_follow_the_selected_study(client):
    user = register(client)
    s1, s2 = _study(client), _study(client)
    a1 = _insert(s1, user["id"], _result(s1, []))
    _insert(s2, user["id"], _result(s2, []))
    b = client.post("/api/treatment", json={"analysis_id": a1}).json()
    assert [x["id"] for x in client.get(f"/api/treatment?study_id={s1['id']}").json()] == [b["id"]]
    assert client.get(f"/api/treatment?study_id={s2['id']}").json() == []
    assert client.get(f"/api/reports?study_id={s2['id']}").json() == []


def test_treatment_sections_cover_comprehensive_management():
    from app.services import treatment

    for s in (
        "Treatment objectives",
        "First-line and alternative treatment approaches",
        "Medication classes and their clinical roles",
        "Non-pharmacological management",
        "Surgical and procedural options",
        "Additional investigations",
        "Potential complications",
        "Prevention and prognosis",
        "Urgent warning signs",
    ):
        assert s in treatment.SECTIONS
