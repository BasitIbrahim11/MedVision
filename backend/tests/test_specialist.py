"""Specialist modality workflows: routing, clinical wording coverage and real-model end-to-end runs."""

from __future__ import annotations

import io

import numpy as np
from conftest import DATASETS, MODEL_DIR, needs_dataset, needs_weights, register
from helpers import png_bytes
from PIL import Image

from app.pipeline import routing


def _jpeg(path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def _analyse(
    client, data: bytes, modality: str, body_part: str = "", specimen: str = ""
) -> tuple[dict, dict]:
    study = client.post(
        "/api/studies",
        files={"files": ("img.png", data, "image/png")},
        data={"modality": modality, "body_part": body_part, "specimen": specimen},
    ).json()
    a = client.post(f"/api/studies/{study['id']}/analyses", json={"force": True}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()
    assert a["status"] == "completed", a.get("error")
    return a, client.get(f"/api/analyses/{a['id']}/diagnosis").json()


def test_routing_table():
    assert routing.resolve("MICRO", "Blood", "")[0] == "MICRO:blood"
    assert routing.resolve("MICRO", "Malaria", "")[0] == "MICRO:malaria"  # legacy body part text
    assert routing.resolve("MICRO", "", "Malaria blood smear")[0] == "MICRO:malaria"
    assert (
        routing.resolve("MICRO", "Blood", "Red blood cells")[0] == "MICRO:malaria"
    )  # red cells: malaria model
    assert routing.resolve("MICRO", "Blood", "White blood cells")[0] == "MICRO:blood"
    assert routing.resolve("MICRO", "", "Urine microscopy") == ("MICRO:none", routing.UNSUPPORTED["MICRO"])
    assert routing.resolve("PATH", "Breast")[0] == "PATH:breast"
    assert routing.resolve("PATH", "Lungs")[0] == "PATH:lung_colon"
    assert (
        routing.resolve("PATH", "", "Histopathology slide")[0] == "PATH:none"
    )  # the tissue decides the model
    assert (
        routing.resolve("US", "Breast")[0] == "US:breast" and routing.resolve("US", "Abdomen")[0] == "US:none"
    )
    assert routing.resolve("CXR", "Chest")[0] == "CXR" and routing.resolve("PT", "Chest")[0] == "PT"
    caps = routing.capabilities()
    assert {r["code"] for r in caps} >= {"CXR", "MICRO", "PATH", "OCT", "DERM", "ENDO", "US", "PT", "FUNDUS"}
    assert all(set(r["features"]) == set(routing.FEATURES) for r in caps)
    pet = next(r for r in caps if r["code"] == "PT")
    ok = routing.model_installed("pet_lesion_segment_v2") and not routing._withheld("pet_lesion_segment_v2")
    assert (pet["features"]["diagnosis"][0] != "no") == ok  # offered exactly when installed and not withheld
    if ok and not routing._evaluated("pet_lesion_segment_v2"):
        assert "not independently evaluated" in pet["features"]["diagnosis"][1]
    xr = next(r for r in caps if r["code"] == "XR")
    assert xr["features"]["diagnosis"][0] == "no"  # never claimed without a model


def test_every_installed_model_class_has_clinical_wording():
    from app.ai import pet_lesion as pl
    from app.ai import registry
    from app.ai import specialist as sp
    from app.pipeline import handlers
    from app.pipeline.specialist import SPECS

    stems = {c["artefact"] for c in registry.MODEL_CARDS if "artefact" in c}
    for w in routing.WORKFLOWS.values():
        for m in w.models:
            assert m in stems or m in registry.CARDS_BY_ID, m  # every workflow model has a model card
    for stem in stems:
        if (
            not sp.available(stem) or stem == "cxr_lesion_segment_v1"
        ):  # the chest localiser is worded by cxr_handler
            continue
        cfg = sp.load_config(stem)
        assert cfg["id"] in registry.CARDS_BY_ID
        if stem == handlers.MG_LESION:  # worded by the mammography handler
            assert set(cfg["classes"]) <= set(handlers.MG_NAMES)
            continue
        if stem == pl.NAME:  # worded by the PET handler ("Suspected tracer-avid lesion")
            assert cfg["classes"] == ["lesion"]
            continue
        assert set(cfg["classes"]) <= set(SPECS[stem].labels), stem


@needs_weights("medvision", "malaria_cell_v1.pt")
@needs_dataset("malaria_nih", "cell_images")
def test_malaria_cell_end_to_end(client):
    register(client)
    infected = sorted((DATASETS / "malaria_nih" / "cell_images" / "Parasitized").glob("*.png"))[0]
    a, d = _analyse(client, _jpeg(infected), "MICRO", specimen="Malaria blood smear")
    r = a["result"]
    assert r["route"] == "MICRO:malaria" and r["supported"]
    f = next(f for f in r["findings"] if f["primary"])
    assert (
        f["model_id"] == "medvision-malaria-cell"
        and f["calibrated"]
        and f["validation"].startswith("held-out")
    )
    assert (
        f["status"] == "suspected" and f["urgency"] == "urgent" and r["assessment"]["category"] == "abnormal"
    )
    assert d["diagnoses"][0]["label"] == "Malaria parasite-infected red blood cell"


@needs_weights("medvision", "blood_cell_type_v2.pt")
def test_blood_film_end_to_end(client):
    register(client)
    z = np.load(DATASETS / "medmnist" / "bloodmnist_128.npz")
    k = int(np.where(z["test_labels"].ravel() == 6)[0][0])  # a neutrophil
    a, d = _analyse(
        client, png_bytes(z["test_images"][k]), "MICRO", body_part="Blood", specimen="Peripheral blood smear"
    )
    r = a["result"]
    assert r["route"] == "MICRO:blood"
    cell = [f for f in r["findings"] if f["category"] == "cell" and f["primary"]]
    assert cell and all(f["model_id"] == "medvision-blood-cell-type" for f in cell)
    assert d["supported"] and r["assessment"]["category"] in ("normal", "abnormal", "indeterminate")


@needs_weights("medvision", "skin_lesion_v1.pt")
@needs_dataset("isic2018", "test.parquet")
def test_dermoscopy_end_to_end_with_outline(client):
    import pyarrow.parquet as pq

    register(client)
    row = pq.read_table(DATASETS / "isic2018" / "test.parquet").slice(0, 1).to_pylist()[0]
    a, d = _analyse(client, row["filename"]["bytes"], "DERM", body_part="Skin")
    r = a["result"]
    assert r["route"] == "DERM:lesion"
    card = d["diagnoses"][0]
    if (
        card["label"] != "Indeterminate result"
        and (MODEL_DIR / "medvision" / "skin_lesion_segment_v1.pt").exists()
    ):
        assert card["abnormalities"] and card["abnormalities"][0]["localization"]["source"] == "segmentation"
        loc = next(x for x in r["localizations"] if x["id"] == card["abnormalities"][0]["localization_id"])
        assert (
            client.get(f"/api/analyses/{a['id']}/overlay/{loc['id']}?plane=axial&index=0").status_code == 200
        )


def test_specimen_field_routes_and_outdates_analysis(client):
    from test_diagnosis import _insert, _result

    from app.core.db import session_scope
    from app.db_models import Analysis, Study
    from app.services import study_analysis

    user = register(client)
    st = client.post(
        "/api/studies",
        files={"files": ("c.png", png_bytes(np.zeros((64, 64), np.uint8)), "image/png")},
        data={"modality": "MICRO", "specimen": "Urine microscopy"},
    ).json()
    assert st["specimen"] == "Urine microscopy" and st["diagnosis"]["workflow"] == "MICRO:none"
    assert not st["diagnosis"]["supported"] and "specimen" in st["diagnosis"]["reason"]
    res = _result(st, [])
    res["pipeline_version"], res["route"] = study_analysis.pipeline_version(), "MICRO:none"
    res["modality"]["resolved"] = "MICRO"
    aid = _insert(st, user["id"], res)
    with session_scope() as db:
        assert study_analysis.is_current(db.get(Analysis, aid), db.get(Study, st["id"]))
    up = client.patch(f"/api/studies/{st['id']}", json={"specimen": "Malaria blood smear"}).json()
    assert up["diagnosis"]["workflow"] == "MICRO:malaria"
    with (
        session_scope() as db
    ):  # a corrected specimen selects another model: the earlier analysis is outdated
        assert not study_analysis.is_current(db.get(Analysis, aid), db.get(Study, st["id"]))
    assert any(s["specimen"] == "Malaria blood smear" for s in client.get("/api/studies?q=malaria").json())


def test_capabilities_endpoint(client):
    register(client)
    body = client.get("/api/capabilities").json()
    assert body["features"] == list(routing.FEATURES)
    rows = {r["workflow"]: r for r in body["rows"]}
    assert rows["XR:none"]["features"]["diagnosis"][0] == "no"
    # mammography treatment exists only with the lesion model (density alone is not a condition)
    lesion = routing.model_installed("mammography_lesion_segment_v1") and routing._evaluated(
        "mammography_lesion_segment_v1"
    )
    assert rows["MG"]["features"]["treatment"][0] == ("yes" if lesion else "no")
