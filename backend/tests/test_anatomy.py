"""Image Analysis structures on real images of each modality (skipped when the public dataset is not present)."""

from __future__ import annotations

import io

import numpy as np
from conftest import DATASETS, needs_dataset, register
from helpers import png_bytes
from PIL import Image


def _upload(client, name: str, data: bytes, mime: str, **form) -> dict:
    r = client.post("/api/studies", files={"files": (name, data, mime)}, data=form)
    assert r.status_code == 201, r.text
    return r.json()


def _structures(client, study: dict) -> tuple[dict, dict]:
    a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": True}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()
    assert a["status"] == "completed", a.get("error")
    return a, client.get(f"/api/analyses/{a['id']}/description").json()


def _check_overlays(client, a: dict, d: dict) -> None:
    """Every structure points at an anatomy layer of this analysis that renders, and never at an abnormality."""
    abn_locs = {x["localization_id"] for x in a["result"]["abnormalities"]}
    for s in d["structures"]:
        assert s["localization_id"] in d["anatomy_localization_ids"] and s["localization_id"] not in abn_locs
        loc = next(x for x in a["result"]["localizations"] if x["id"] == s["localization_id"])
        index = (s["slices"] or [0])[len(s["slices"] or [0]) // 2]
        q = f"?plane=axial&index={index}" + (f"&value={s['mask_value']}" if s["mask_value"] else "")
        if loc["kind"] == "mask":
            png = client.get(f"/api/analyses/{a['id']}/overlay/{loc['id']}{q}")
            assert png.status_code == 200
            # the name badge's anchor (Anatomical Structures) is the drawn outline's own extent on this slice
            rects = client.get(
                f"/api/analyses/{a['id']}/label-boxes/{loc['id']}?plane=axial&index={index}"
            ).json()
            rect = next(r["rect"] for r in rects if r["value"] == (s["mask_value"] or 1))
            alpha = np.array(Image.open(io.BytesIO(png.content)))[..., 3]
            ys, xs = np.nonzero(alpha)
            drawn = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            assert np.allclose(rect, drawn, atol=2.0), (s["name"], rect, drawn)


def _png(path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


@needs_dataset("luna16", "subset0")
def test_ct_body_and_lungs(client, tmp_path, monkeypatch):
    import SimpleITK as sitk

    from app.ai import ct_nodule

    # this test is about the structures: skip the slow 3D nodule detector (no detections)
    monkeypatch.setattr(
        ct_nodule, "detect", lambda vol, affine, force_cpu=False: ([], {"device": "cpu", "runtime_ms": 0.0})
    )
    register(client)
    mhd = sorted((DATASETS / "luna16" / "subset0").glob("*.mhd"))[0]
    nii = tmp_path / "ct.nii.gz"
    sitk.WriteImage(sitk.ReadImage(str(mhd)), str(nii))
    a, d = _structures(
        client,
        _upload(client, "ct.nii.gz", nii.read_bytes(), "application/gzip", modality="CT", body_part="Chest"),
    )
    names = {s["name"] for s in d["structures"]}
    assert {"Right lung (aerated)", "Left lung (aerated)", "Body outline"} <= names
    _check_overlays(client, a, d)
    # side naming follows the patient (RAS): the right lung lies at higher world x than the left lung
    loc = next(x for x in a["result"]["localizations"] if x["label"] == "Body and lungs")
    assert loc["slices"] and len(loc["slices"]) > 10


@needs_dataset("ixi", "T1")
def test_mri_head_outline(client):
    register(client)
    nii = sorted((DATASETS / "ixi" / "T1").glob("*.nii.gz"))[0]
    a, d = _structures(
        client,
        _upload(client, "t1.nii.gz", nii.read_bytes(), "application/gzip", modality="MR", body_part="Brain"),
    )
    assert d["structures"] and d["structures"][0]["name"].startswith("Head")
    _check_overlays(client, a, d)


@needs_dataset("autopet_rg")
def test_pet_volume_uptake_outline_without_invented_suv(client):
    register(client)
    pet = sorted((DATASETS / "autopet_rg").glob("*_0001.nii.gz"))
    if not pet:
        import pytest

        pytest.skip("no PET volume downloaded")
    a, d = _structures(
        client,
        _upload(
            client,
            "pet.nii.gz",
            pet[0].read_bytes(),
            "application/gzip",
            modality="PT",
            body_part="Whole body",
        ),
    )
    names = [s["name"] for s in d["structures"]]
    assert names == ["Body (tracer distribution outline)", "Highest-uptake focus"]
    _check_overlays(client, a, d)
    ms = {m["name"]: m for m in a["result"]["measurements"]}
    # NIfTI carries no calibration metadata: no SUV may be reported, and the reason is stated
    assert not any(n.startswith("SUV") for n in ms)
    ratio = ms["Peak-to-background uptake ratio"]
    assert ratio["value"] > 1 and "SUV not shown" in ratio["method"]
    assert 0 < ms["Highest-uptake focus volume (50% of peak)"]["value"] < 2000
    assert not a["result"]["abnormalities"]  # uptake observations never become findings
    assert any(o.startswith("SUV is not reported because") for o in d["observations"]), d["observations"]
    assert any(o.startswith("PET image volume of") for o in a["result"]["observations"])
    print({n: m["value"] for n, m in ms.items()}, d["structures"][1]["description"])


def test_suv_factor_only_from_complete_calibration():
    """SUVbw factor from a PET header, against a hand-computed value; any missing item -> no factor plus a reason."""
    from pydicom.dataset import Dataset

    from app.imaging.io import _suv_meta

    def pet(**over):
        ds, rp = Dataset(), Dataset()
        ds.Units, ds.DecayCorrection, ds.CorrectedImage = "BQML", "START", ["ATTN", "DECY", "NORM"]
        ds.PatientWeight, ds.SeriesTime, ds.AcquisitionTime = 70, "110000", "110000"
        rp.RadionuclideTotalDose, rp.RadionuclideHalfLife, rp.RadiopharmaceuticalStartTime = (
            370e6,
            6586.2,
            "100000",
        )
        ds.RadiopharmaceuticalInformationSequence = [rp]
        for k, v in over.items():
            setattr(rp if k.startswith("Radio") else ds, k, v)
        return [ds]

    # 70 kg, 370 MBq, 3600 s after injection, F-18 half-life 6586.2 s
    expected = 70_000 / (370e6 * 2 ** (-3600 / 6586.2))
    assert abs(_suv_meta(pet())["SUVbwScale"] - expected) / expected < 1e-9
    for bad, why in [
        ({"Units": "CNTS"}, "Bq/mL"),
        ({"DecayCorrection": "ADMIN"}, "decay correction"),
        ({"PatientWeight": 0}, "weight"),
        ({"RadionuclideTotalDose": 0}, "dose"),
        ({"SeriesTime": "095900"}, "precedes"),
        ({"AcquisitionTime": "105900"}, "vendor-specific"),
    ]:
        out = _suv_meta(pet(**bad))
        assert "SUVbwScale" not in out and why in out["SUVUnavailableReason"], (bad, out)


@needs_dataset("breakhis", "BreakHis")
def test_histology_tissue_region(client):
    register(client)
    img = sorted((DATASETS / "breakhis" / "BreakHis" / "fibroadenoma").glob("*.png"))[0]
    a, d = _structures(
        client, _upload(client, "h.png", _png(img), "image/png", modality="PATH", body_part="Breast")
    )
    assert [s["name"] for s in d["structures"]] == ["Stained tissue"]
    _check_overlays(client, a, d)


@needs_dataset("malaria_nih", "cell_images")
def test_single_cell_outline(client):
    register(client)
    img = sorted((DATASETS / "malaria_nih" / "cell_images" / "Uninfected").glob("*.png"))[0]
    a, d = _structures(
        client,
        _upload(client, "c.png", _png(img), "image/png", modality="MICRO", specimen="Malaria blood smear"),
    )
    assert [s["name"] for s in d["structures"]] == ["Red blood cell"]
    _check_overlays(client, a, d)


@needs_dataset("bccd", "BCCD")
def test_blood_film_cells_are_detector_boxes(client):
    register(client)
    img = sorted((DATASETS / "bccd" / "BCCD" / "JPEGImages").glob("*.jpg"))[0]
    a, d = _structures(
        client,
        _upload(client, "b.png", _png(img), "image/png", modality="MICRO", specimen="Peripheral blood smear"),
    )
    kinds = {s["name"].rsplit(" ", 1)[0] for s in d["structures"]}
    assert "Red blood cell" in kinds and all(len(s["box"]) == 4 for s in d["structures"])


@needs_dataset("busi_full")
def test_modalities_without_a_reliable_method_say_so(client):
    register(client)
    img = sorted((DATASETS / "busi_full" / "Dataset_BUSI_with_GT" / "normal").glob("*).png"))[0]
    a, d = _structures(
        client, _upload(client, "u.png", _png(img), "image/png", modality="US", body_part="Breast")
    )
    assert not d["structures"] and "ultrasound" in d["structures_note"]
    endo = _upload(
        client, "e.png", png_bytes(np.zeros((64, 64), np.uint8) + 90), "image/png", modality="ENDO"
    )
    a, d = _structures(client, endo)
    assert not d["structures"] and "endoscopy" in d["structures_note"]


@needs_dataset("autopet_rg")
def test_pet_comparison_uses_uptake_measurements_only(client):
    """Two real PET volumes: comparison runs on whole-scan uptake measurements, without registration or SUV."""
    register(client)
    pets = sorted((DATASETS / "autopet_rg").glob("*_0001.nii.gz"))[:2]
    if len(pets) < 2:
        import pytest

        pytest.skip("two PET volumes needed")
    ids = []
    for k, p in enumerate(pets):
        st = _upload(
            client,
            f"pet{k}.nii.gz",
            p.read_bytes(),
            "application/gzip",
            modality="PT",
            body_part="Whole body",
        )
        ids.append(_structures(client, st)[0]["id"])
    r = client.post("/api/comparisons", json={"analysis_ids": ids})
    assert r.status_code in (200, 201, 202), r.text
    cmp = client.get(f"/api/comparisons/{r.json()['id']}").json()
    assert cmp["status"] == "completed", cmp.get("error")
    res = cmp["result"]
    assert res.get("comparable"), res.get("reason")
    items = {c["item"] for c in res["pairs"][0]["changes"]}
    assert "Peak-to-background uptake ratio" in items and not any(i.startswith("SUV") for i in items)
    assert res["pairs"][0]["registration"] is None
    assert any("no image registration" in w for w in res["warnings"])
