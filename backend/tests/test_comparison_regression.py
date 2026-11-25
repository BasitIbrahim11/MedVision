"""Regression tests for comparative analysis.

Root cause of the production failure ``ValueError: axes don't match array`` (3 of 4 comparisons on 2026-11-14):
two single-image brain MRIs (2D JPEG slices) were routed to the volumetric MRI handler, whose rigid 3D registration
transposes the array with three axes. Comparisons are now routed by modality *and* dimensionality, the registration
functions validate their input shapes, and 2D/3D mixtures are reported as not comparable instead of crashing.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from conftest import DATASETS, needs_dataset, needs_weights, register
from helpers import ct_series, png_bytes, synthetic_cxr_like
from PIL import Image
from test_diagnosis import _finding, _insert, _result

from app.pipeline import compare
from app.pipeline import registration as reg

FIGSHARE = DATASETS / "figshare_brain_tumor" / "mat"


@pytest.fixture
def fake_narrative(monkeypatch):
    """The written comparison needs the language model; the image pipeline under test does not."""
    from app.rag import retrieve
    from app.schemas.evidence import GroundedAnswer, Verification
    from app.services import grounded

    tasks: list[str] = []

    def fake_generate(task, *, evidence, **kw):
        tasks.append(task)
        return GroundedAnswer(
            answer="## Key differences\n- Region extent differs [IMG-1].",
            detail=kw.get("detail", "balanced"),
            evidence=evidence,
            verification=Verification(
                method="test", claims=[], supported=1, weak=0, unsupported=0, removed_content=[]
            ),
            evidence_sufficiency="limited",
        )

    monkeypatch.setattr(grounded, "generate", fake_generate)
    monkeypatch.setattr(
        retrieve,
        "gather",
        lambda *a, **k: retrieve.Retrieval(
            evidence=[], passages={}, pubmed_query="", live_errors=[], top_score=0.0
        ),
    )
    return tasks


def _jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _figshare_slice(name: str, rgb: bool = False) -> bytes:
    """A real T1c brain MRI slice from the Figshare set, exported as JPEG like the user's uploads."""
    import h5py

    with h5py.File(FIGSHARE / name, "r") as h:
        img = np.array(h["cjdata"]["image"], dtype=np.float32).T
    img = (np.clip(img / np.percentile(img, 99.5), 0, 1) * 255).astype(np.uint8)
    return _jpeg(np.stack([img] * 3, -1) if rgb else img)


def _upload(client, data: bytes, name: str, modality: str) -> dict:
    r = client.post(
        "/api/studies",
        files={"files": (name, data, "image/jpeg" if name.endswith(".jpg") else "image/png")},
        data={"title": name, "modality": modality, "body_part": "Brain" if modality == "MR" else ""},
    )
    assert r.status_code == 201, r.text
    return r.json()


def _compare(client, a: str, b: str, detail: str = "balanced") -> dict:
    r = client.post("/api/comparisons", json={"analysis_ids": [a, b], "detail": detail})
    assert r.status_code == 202, r.text
    return client.get(f"/api/comparisons/{r.json()['id']}").json()


# --------------------------------------------------------------------------- shape handling (no weights)


def test_registration_validates_dimensionality():
    with pytest.raises(ValueError, match="3D registration needs a volume"):
        reg.to_sitk(np.zeros((64, 64), np.float32), np.eye(4))
    gray = synthetic_cxr_like(128).astype(np.float32)
    for moving in (
        gray,
        gray[..., None],
        np.stack([gray] * 3, -1),
        np.dstack([gray] * 3 + [np.full_like(gray, 255)]),
    ):
        out = reg.register_2d(gray, moving)
        assert out["aligned"].shape == gray.shape and out["metrics"]["ncc_after"] > 0.9
    with pytest.raises(ValueError, match="2D registration needs a 2D image"):
        reg.register_2d(gray, np.zeros((16, 64, 64), np.float32))  # a volume is never misread as colour


def test_handlers_are_chosen_by_modality_and_dimensionality():
    assert compare.handler_for("MR", 2) is compare.compare_mr_2d
    assert compare.handler_for("MR", 3) is compare.compare_mr
    assert compare.handler_for("CT", 3) is compare.compare_ct
    assert (
        compare.handler_for("CT", 2) is compare.compare_2d
    )  # a single CT slice never reaches 3D registration
    assert compare.handler_for("CXR", 2) is compare.compare_cxr
    assert compare.handler_for("XR", 2) is compare.compare_2d


def _mri_result(study: dict, fraction: float | None) -> dict:
    sid = study["series"][0]["id"]
    res = _result(
        study,
        [
            _finding(
                "F1",
                "Brain tumour",
                "suspected" if fraction else "not_detected",
                model_id="medvision-brain-mri-2d",
                series_id=sid,
                primary=True,
                abnormality_ids=["A1"] if fraction else [],
            )
        ],
    )
    res["modality"]["resolved"] = "MR"
    if fraction:
        res["abnormalities"] = [
            {
                "id": "A1",
                "finding_id": "F1",
                "label": "Tumour region",
                "series_id": sid,
                "model_id": "medvision-brain-mri-2d",
                "source": "segmentation",
                "localization_id": "L1",
                "metrics": {"area_px": fraction * 40000, "head_fraction": fraction},
                "characteristics": "irregular outline",
            }
        ]
    return res


def test_two_single_image_mris_compare_without_crashing(client, fake_narrative):
    """Synthetic 2D MRI JPEGs (grayscale and RGB) with stored analyses: the exact path that failed before."""
    user = register(client)
    yy, xx = np.mgrid[:256, :256]
    head = (((yy - 128) / 110) ** 2 + ((xx - 128) / 90) ** 2 < 1) * 120
    a_img = (head + (((yy - 100) ** 2 + (xx - 150) ** 2) < 400) * 100).astype(np.uint8)
    b_img = (head + (((yy - 104) ** 2 + (xx - 146) ** 2) < 900) * 100).astype(np.uint8)
    sa = _upload(client, _jpeg(a_img), "a.jpg", "MR")
    sb = _upload(client, _jpeg(np.stack([b_img] * 3, -1)), "b.jpg", "MR")  # RGB JPEG of a grayscale MRI
    aa = _insert(sa, user["id"], _mri_result(sa, 0.02))
    ab = _insert(sb, user["id"], _mri_result(sb, 0.05))
    cmp = _compare(client, aa, ab)
    assert cmp["status"] == "completed", cmp["error"]
    pair = cmp["result"]["pairs"][0]
    row = next(r for r in pair["changes"] if r["item"] == "Tumour region - extent")
    assert (row["prior"], row["current"], row["unit"], row["trend"]) == (
        2.0,
        5.0,
        "% of head cross-section",
        "increased",
    )
    assert pair["registration"]["method"].startswith("SimpleITK affine")
    assert client.get(f"/api/comparisons/{cmp['id']}/difference/0").status_code == 200


def test_2d_and_3d_studies_are_shown_side_by_side_not_crashed(client, fake_narrative):
    user = register(client)
    vol = np.full((24, 64, 64), -800, np.int16)
    s3 = client.post(
        "/api/studies",
        files=[("files", (n, d, "application/dicom")) for n, d in ct_series(vol)],
        data={"title": "vol"},
    ).json()
    s2 = client.post(
        "/api/studies",
        files={"files": ("slice.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"title": "slice", "modality": "CT"},
    ).json()
    ids = []
    for s in (s3, s2):
        res = _result(s, [])
        res["modality"]["resolved"] = "CT"
        ids.append(_insert(s, user["id"], res))
    cmp = _compare(client, *ids)
    assert cmp["status"] == "completed", cmp["error"]
    assert cmp["result"]["comparable"] is False and "2D image" in cmp["result"]["reason"]


def test_depth_controls_the_written_comparison(client, fake_narrative):
    user = register(client)
    s = [_upload(client, png_bytes(synthetic_cxr_like(256)), f"{k}.png", "CXR") for k in "ab"]
    ids = [_insert(x, user["id"], _result(x, [])) for x in s]
    for detail in ("short", "balanced", "detailed"):
        cmp = _compare(client, *ids, detail=detail)
        assert cmp["status"] == "completed" and cmp["detail"] == detail
    short, balanced, detailed = fake_narrative[-3:]
    assert "## Key differences" in short and "Anatomical similarities" not in short
    assert "Anatomical similarities" in balanced and "Keep each section brief" in balanced
    assert "comprehensive" in detailed and "every measurement" in detailed
    assert len(short) < len(balanced) < len(detailed)
    # stored results are reopened and downloaded without being regenerated
    n = len(fake_narrative)
    listed = client.get("/api/comparisons").json()
    assert {c["detail"] for c in listed} == {"short", "balanced", "detailed"}
    for fmt in ("pdf", "docx"):
        r = client.get(f"/api/comparisons/{listed[0]['id']}/export?format={fmt}")
        assert r.status_code == 200 and len(r.content) > 1000
    assert len(fake_narrative) == n


def test_identical_in_flight_comparison_is_joined_not_duplicated(client):
    from app.core.db import session_scope
    from app.db_models import Comparison

    user = register(client)
    s = [_upload(client, png_bytes(synthetic_cxr_like(256)), f"{k}.png", "CXR") for k in "ab"]
    ids = [_insert(x, user["id"], _result(x, [])) for x in s]
    with session_scope() as db:
        c = Comparison(owner_id=user["id"], analysis_ids=ids, detail="balanced", status="running")
        db.add(c)
        db.flush()
        running = c.id
    r = client.post("/api/comparisons", json={"analysis_ids": ids, "detail": "balanced"})
    assert r.status_code == 202 and r.json()["id"] == running


# --------------------------------------------------------------------------- real images and real models


@needs_dataset("figshare_brain_tumor", "mat", "26.mat")
@needs_weights("medvision", "brain_mri_2d_v1.pt")
def test_real_brain_mri_jpegs_analyse_and_compare(client, fake_narrative):
    """End to end on real brain MRI slices exported as JPEG (one grayscale, one RGB), the user's failing image
    type: real model analysis, then the comparison that used to raise 'axes don't match array'."""
    register(client)
    studies = [
        _upload(client, _figshare_slice("26.mat"), "slice-a.jpg", "MR"),
        _upload(client, _figshare_slice("269.mat", rgb=True), "slice-b.jpg", "MR"),
    ]
    ids = []
    for s in studies:
        a = client.post(f"/api/studies/{s['id']}/analysis").json()
        a = client.get(f"/api/analyses/{a['id']}").json()
        assert a["status"] == "completed", a["error"]
        ids.append(a["id"])
    cmp = _compare(client, *ids, detail="detailed")
    assert cmp["status"] == "completed", cmp["error"]
    assert cmp["result"]["comparable"] is True
    assert cmp["result"]["pairs"][0]["registration"] is not None
