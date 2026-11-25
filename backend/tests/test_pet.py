"""PET Disease Diagnosis end to end on a real autoPET FDG PET volume of a TEST patient (never used for training or
for choosing the operating point)."""

from __future__ import annotations

import io
import sys

import numpy as np
from conftest import REPO, needs_dataset, needs_weights, register
from PIL import Image

sys.path.insert(0, str(REPO / "scripts"))  # dataset loaders shared with training/evaluation


def _test_case():
    import nibabel as nib
    from specialist_data import pet_cases

    cases = [c for c in pet_cases() if c["split"] == "test"]
    sizes = [int(np.asarray(nib.load(str(c["mask"])).dataobj).sum()) for c in cases]
    return cases[int(np.argmax(sizes))]  # the test patient with the largest tumour burden


@needs_dataset("autopet3_lite", "Masks.zip")
@needs_weights("medvision", "pet_lesion_segment_v2.pt")
def test_pet_volume_gets_3d_lesion_outlines_on_the_expert_tumour_without_a_cancer_verdict(client):
    from specialist_data import load_pet_case

    from app.ai import specialist as sp

    if not sp.load_config("pet_lesion_segment_v2").get("deployed"):
        import pytest

        pytest.skip("PET lesion model did not pass its reporting rule")
    register(client)
    c = _test_case()
    st = client.post(
        "/api/studies",
        files={"files": ("pet.nii.gz", c["pet"].read_bytes(), "application/gzip")},
        data={"modality": "PT", "body_part": "Chest"},
    ).json()
    a = client.post(f"/api/studies/{st['id']}/analyses", json={"force": True}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()
    assert a["status"] == "completed", a.get("error")
    r = a["result"]
    assert r["route"] == "PT" and r["supported"]
    f = next(f for f in r["findings"] if f["primary"])
    assert f["status"] == "suspected" and "lesion" in f["label"].lower()
    text = " ".join([f["label"], f["description"], r["assessment"]["summary"]]).lower()
    assert "not decided" in text and "cancer" not in f["label"].lower()  # no malignancy verdict
    regions = client.get(f"/api/analyses/{a['id']}/regions").json()
    assert regions and all(g["slices"] for g in regions)
    _, mask, _ = load_pet_case(c)
    hit = False
    for g in regions:  # the drawn lesion's 3D extent contains expert tumour voxels
        i0, j0, k0, i1, j1, k1 = (int(v) for v in g["box"])
        hit |= bool(mask[i0:i1, j0:j1, k0:k1].any())
    assert hit, "no drawn PET lesion overlaps the expert tumour outline"
    g = regions[0]
    png = client.get(
        f"/api/analyses/{a['id']}/overlay/{g['localization_id']}?value={g['mask_value']}&index={g['slices'][len(g['slices']) // 2]}"
    ).content
    assert (
        np.array(Image.open(io.BytesIO(png)))[..., 3] > 0
    ).any()  # the viewer gets a visible outline on that slice
    # Image Analysis keeps describing anatomy/uptake only; disease is in Disease Diagnosis
    d = client.get(f"/api/analyses/{a['id']}/description").json()
    assert not any("lesion" in s["name"].lower() for s in d["structures"])


@needs_weights("medvision", "pet_lesion_segment_v2.pt")
def test_a_2d_pet_image_is_described_with_the_reason_no_diagnosis(client):
    from helpers import png_bytes, synthetic_cxr_like

    register(client)
    st = client.post(
        "/api/studies",
        files={"files": ("pet.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"modality": "PT", "body_part": "Brain"},
    ).json()
    a = client.post(f"/api/studies/{st['id']}/analyses", json={"force": True}).json()
    r = client.get(f"/api/analyses/{a['id']}").json()["result"]
    assert not any(f["status"] == "suspected" for f in r["findings"])
    assert "3D PET volume" in r["unsupported_reason"]
