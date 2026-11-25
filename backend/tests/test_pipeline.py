"""Model adapters and the end-to-end analysis pipeline (real inference; marked ``models``)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from conftest import DATASETS, needs_dataset, needs_weights, register
from helpers import ct_series, png_bytes, synthetic_cxr_like
from PIL import Image

pytestmark = pytest.mark.models
MONT = DATASETS / "montgomery" / "MontgomerySet" / "CXR_png" / "MCUCXR_0104_1.png"


@needs_weights("torchxrayvision")
@needs_weights("biomedclip")
@needs_weights("medvision", "cxr_lesion_v1.pt")
@needs_dataset("montgomery", "MontgomerySet", "CXR_png", "MCUCXR_0104_1.png")
def test_cxr_end_to_end_with_overlays_and_review(client):
    """Montgomery 0104 is a TB-positive radiograph (external dataset, never used in training)."""
    register(client)
    r = client.post(
        "/api/studies",
        files={"files": ("cxr.png", MONT.read_bytes(), "image/png")},
        data={"title": "Montgomery 0104", "modality": "CXR"},
    )
    study = r.json()
    a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": False}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()  # jobs run inline in tests
    assert a["status"] == "completed", a["error"]
    res = a["result"]
    assert res["supported"] and res["modality"]["clip_ranking"][0][0] == "CXR"
    xrv_labels = {f["label"] for f in res["findings"] if f["model_id"] == "xrv-densenet121-all"}
    assert len(xrv_labels) == 18
    # raw per-label scores are kept for the technical view only
    assert all(
        f["exploratory"] and not f["primary"]
        for f in res["findings"]
        if f["model_id"] == "xrv-densenet121-all"
    )
    assert res["assessment"]["category"] in ("normal", "indeterminate", "abnormal")
    primary = [f for f in res["findings"] if f["primary"]]
    assert primary and all(
        f["model_id"] in ("medvision-cxr-triage", "medvision-cxr-disease", "xrv-chestxdet-pspnet")
        for f in primary
    )
    # disease-pattern labels only on films the triage calls abnormal
    if res["assessment"]["category"] != "abnormal":
        assert not any(
            f["status"] != "not_detected"
            and f["label"] in ("Tuberculosis-pattern abnormality", "Airspace consolidation")
            for f in primary
        )
    assert res["observations"] and any("lung" in o.lower() for o in res["observations"])
    aspects = {q["aspect"]: q for q in res["quality_report"]}
    assert {"Resolution", "Clarity", "Contrast", "Noise", "Overall visibility"} <= aspects.keys()
    assert all(q["rating"] in ("good", "acceptable", "limited") for q in aspects.values())
    assert not any(
        w in " ".join(q["text"] for q in aspects.values()).lower() for w in ("model", "score", "medvision")
    )
    names = {st["name"] for st in res["structures"]}
    assert {"Right Lung", "Left Lung", "Heart"} <= names
    anatomy = next(loc for loc in res["localizations"] if loc["label"] == "Thoracic anatomy")
    assert "Heart" in anatomy["labels"].values()
    # every localisation is either a real model output or explicitly an explanation
    assert {loc["source"] for loc in res["localizations"]} <= {"segmentation", "attribution"}
    locs = {loc["id"]: loc for loc in res["localizations"]}
    for x in res["abnormalities"]:  # non-pleural lesions are never reported outside the outlined lungs
        if x["label"] not in ("Pleural effusion", "Pleural thickening", "Cardiac silhouette"):
            assert "outside the segmented lung" not in x["location"], x
    for x in res["abnormalities"]:  # abnormalities only ever point at genuine model outputs
        assert locs[x["localization_id"]]["source"] != "attribution"
        if x["mask_value"] is not None:
            assert str(x["mask_value"]) in locs[x["localization_id"]]["labels"]
    for f in res["findings"]:
        if f["status"] != "not_detected":
            assert f["evidence_ids"], f
    ctr = next(m for m in res["measurements"] if m["name"] == "Cardiothoracic ratio")
    assert 0.25 < ctr["value"] < 0.7
    png = client.get(f"/api/analyses/{a['id']}/overlay/{anatomy['id']}")
    assert png.status_code == 200 and Image.open(io.BytesIO(png.content)).mode == "RGBA"
    view = client.get(f"/api/analyses/{a['id']}/diagnosis").json()
    assert view["assessment"]["category"] == res["assessment"]["category"]
    for d in view["diagnoses"]:
        assert "technical" not in d and d["state"] == "pending"
    lesions = [x for d in view["diagnoses"] for x in d["abnormalities"] if x["label"] != "Cardiac silhouette"]
    assert all("model_id" not in x and "score" not in x for x in lesions)  # no component names / raw scores
    for x in lesions:
        assert x["info"]["references"] and x["location"] and x["characteristics"]
        one = client.get(
            f"/api/analyses/{a['id']}/overlay/{x['localization_id']}?plane=image&index=0&value={x['mask_value']}"
        )
        assert one.status_code == 200
    suspected = next(f for f in res["findings"] if f["status"] != "not_detected" and f["primary"])
    rv = client.post(
        f"/api/analyses/{a['id']}/reviews", json={"finding_id": suspected["id"], "decision": "rejected"}
    )
    assert rv.json()["reviews"][suspected["id"]]["decision"] == "rejected"
    ev = client.get(f"/api/evidence/analysis/{a['id']}").json()
    assert ev["counts"]["image"] >= 1


@needs_weights("biomedclip")
def test_nonmedical_or_mismatched_image_is_declined(client):
    register(client)
    rng = np.random.default_rng(0)
    photo = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    photo[:128, :, 1] = 200  # coloured noise: neither a radiograph nor a CT
    study = client.post(
        "/api/studies", files={"files": ("photo.png", png_bytes(photo), "image/png")}, data={"modality": "CT"}
    ).json()
    a = client.post(f"/api/studies/{study['id']}/analyses", json={}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()
    assert a["status"] == "completed"
    assert a["result"]["supported"] is False and a["result"]["unsupported_reason"]
    assert a["result"]["findings"] == []


@needs_weights("biomedclip")
def test_unsupported_modality_reports_no_model(client):
    register(client)
    img = synthetic_cxr_like(256)
    for modality, body, reason in (
        ("XR", "Knee", "No disease-detection model"),
        (
            "US",
            "Abdomen",
            "breast imaging only",
        ),  # ultrasound is routed by body part: only breast has a model
    ):
        study = client.post(
            "/api/studies",
            files={"files": ("img.png", png_bytes(img), "image/png")},
            data={"modality": modality, "body_part": body},
        ).json()
        assert study["diagnosis"]["supported"] is False
        a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": True}).json()
        res = client.get(f"/api/analyses/{a['id']}").json()["result"]
        assert res["supported"] is False and reason in res["unsupported_reason"]
        assert res["route"] == f"{modality}:none"
        assert res["assessment"]["category"] == "not_assessed"
        assert res["observations"] and "no diagnostic findings" in res["observations"][-1]


@needs_weights("monai", "lung_nodule_ct_detection")
@needs_weights("biomedclip")
def test_ct_without_lungs_is_refused_by_gate(client):
    register(client)
    vol = np.full((24, 64, 64), 40, np.int16)  # soft tissue everywhere, no aerated lung
    study = client.post(
        "/api/studies", files=[("files", (n, d, "application/dicom")) for n, d in ct_series(vol)]
    ).json()
    assert study["modality"] == "CT" and study["modality_source"] == "dicom"
    a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": True}).json()
    res = client.get(f"/api/analyses/{a['id']}").json()["result"]
    assert res["supported"] is False and "aerated-lung" in res["unsupported_reason"]


def test_brats_sequence_matching_and_preflight():
    from app.ai import mri_brats

    mapping, missing = mri_brats.match_sequences(
        {"a": "T1 post-contrast", "b": "T1w", "c": "T2", "d": "T2-FLAIR"}
    )
    assert missing == [] and mapping == {"T1c": "a", "T1": "b", "T2": "c", "FLAIR": "d"}
    assert mri_brats.match_sequences({"a": "FLAIR"})[1] == ["T1c", "T1", "T2"]
    full = np.ones((20, 20, 20))
    problems = mri_brats.preflight([full] * 4, [[1, 1, 1]] * 4)
    assert any("skull-stripped" in p for p in problems)


@needs_weights("monai", "breast_density_classification")
@needs_weights("monai", "breast_density_classification", "sample_data")
def test_density_model_on_bundle_samples_beats_chance():
    from conftest import MODEL_DIR

    from app.ai import mammo_density

    correct = n = 0
    for cls in "ABCD":
        for f in sorted(
            (MODEL_DIR / "monai" / "breast_density_classification" / "sample_data" / cls).glob("*")
        ):
            img = np.asarray(Image.open(f).convert("L")).astype(np.float32)
            scores, _ = mammo_density.classify(img)
            correct += max(scores, key=scores.get) == cls
            n += 1
    assert correct / n >= 0.5  # 12/16 measured; regression guard against preprocessing errors


@needs_weights("monai", "pathology_tumor_detection")
def test_pathology_skips_background_tiles():
    from app.ai import pathology

    white = np.full((448, 448, 3), 250, np.uint8)
    grid, frac, stats = pathology.tile_probabilities(white)
    assert np.isnan(grid).all() and stats["tiles"] == 0
    tissue = np.zeros((448, 448, 3), np.uint8)
    tissue[..., 0], tissue[..., 1], tissue[..., 2] = 180, 90, 160  # H&E-like pink/purple
    grid, _, stats = pathology.tile_probabilities(tissue)
    assert stats["tiles"] == 4 and np.all((grid >= 0) & (grid <= 1))


def test_registration_recovers_shift():
    from app.pipeline.registration import register_2d

    img = synthetic_cxr_like(256).astype(np.float32)
    img[100:140, 60:120] = 255
    moved = np.roll(img, (12, -9), axis=(0, 1))
    r = register_2d(img, moved)
    assert r["metrics"]["ncc_after"] > r["metrics"]["ncc_before"]
    assert r["metrics"]["ncc_after"] > 0.9
