"""Mammography end to end on real CBIS-DDSM TEST mammograms (official split, never used for training or selection)."""

from __future__ import annotations

import csv
import io

import numpy as np
from conftest import DATASETS, needs_dataset, needs_weights, register
from PIL import Image

CBIS = DATASETS / "cbis_ddsm_seg"


def _case(kind: str) -> tuple[bytes, np.ndarray, str]:
    """First official-test image of a patient without training images whose only abnormality is of ``kind``."""
    every = list(csv.DictReader(open(CBIS / "dataset_info.csv")))
    train_pats = {r["patient_id"] for r in every if r["split"] == "train"}  # 25 patients are in both lists
    rows = [r for r in every if r["split"] == "test" and r["patient_id"] not in train_pats]
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["case_id"].rsplit("_", 1)[0], []).append(r)
    for key, rs in sorted(by_image.items()):
        if {r["abnormality_type"] for r in rs} == {kind}:
            mask = np.any(
                [np.array(Image.open(CBIS / r["mask_path"]).convert("L")) > 127 for r in rs], axis=0
            )
            buf = io.BytesIO()
            Image.open(CBIS / rs[0]["image_path"]).convert("L").save(buf, "PNG")
            return buf.getvalue(), mask, key
    raise AssertionError(f"no {kind} case")


def _analyse(client, data: bytes, key: str) -> dict:
    side = "Right" if "_RIGHT_" in key else "Left"
    st = client.post(
        "/api/studies",
        files={"files": ("mg.png", data, "image/png")},
        data={"modality": "MG", "body_part": f"{side} breast"},
    ).json()
    a = client.post(f"/api/studies/{st['id']}/analyses", json={"force": True}).json()
    a = client.get(f"/api/analyses/{a['id']}").json()
    assert a["status"] == "completed", a.get("error")
    return a


@needs_dataset("cbis_ddsm_seg", "dataset_info.csv")
@needs_weights("medvision", "mammography_lesion_segment_v1.pt")
def test_mass_is_outlined_on_the_expert_region_without_a_malignancy_verdict(client):
    register(client)
    data, truth, key = _case("mass")
    a = _analyse(client, data, key)
    r = a["result"]
    assert r["route"] == "MG" and r["supported"]
    names = {f["label"] for f in r["findings"]}
    # never a definitive malignancy verdict from the image
    assert not any("malignan" in n.lower() or "cancer" in n.lower() for n in names)
    regions = client.get(f"/api/analyses/{a['id']}/regions").json()
    masses = [g for g in regions if g["label"].startswith("Breast mass")]
    assert masses, (names, regions)
    drawn = np.zeros(truth.shape, bool)
    for g in masses:  # the overlay exactly as the viewer draws it, mapped back to the original frame
        png = client.get(
            f"/api/analyses/{a['id']}/overlay/{g['localization_id']}?value={g['mask_value']}"
        ).content
        alpha = np.array(Image.open(io.BytesIO(png)))[..., 3] > 0
        drawn |= np.array(Image.fromarray(alpha).resize(truth.shape[::-1], Image.NEAREST))
    assert (drawn & truth).sum() > 0, "the drawn mass does not touch the radiologist outline"
    # Image Analysis keeps anatomy only: the breast outline, never the lesion
    d = client.get(f"/api/analyses/{a['id']}/description").json()
    assert [s["name"] for s in d["structures"]] == ["Breast tissue"]
    assert all(g["location"] for g in masses)


@needs_dataset("cbis_ddsm_seg", "dataset_info.csv")
@needs_weights("medvision", "mammography_lesion_segment_v1.pt")
def test_mammography_capability_row_reports_lesions_with_the_stated_gap(client, monkeypatch):
    from app.ai.registry import CARDS_BY_ID, MODEL_CARDS
    from app.pipeline import routing

    def evaluated(
        model: str,
    ) -> bool:  # the repository's evaluation ledger (tests run on a temporary data dir)
        card = CARDS_BY_ID.get(model) or next((c for c in MODEL_CARDS if c.get("artefact") == model), None)
        return (
            bool(card and card.get("evaluation_file"))
            and (DATASETS.parent / "evaluations" / card["evaluation_file"]).exists()
        )

    monkeypatch.setattr(routing, "_evaluated", evaluated)
    register(client)
    rows = {r["workflow"]: r for r in client.get("/api/capabilities").json()["rows"]}
    diag = rows["MG"]["features"]["diagnosis"]
    assert diag[0] == "partial" and "normal screening mammograms" in diag[1], diag
    assert "calcification clusters are not assessed" in diag[1]
    assert rows["MG"]["features"]["localization"][0] == "yes"
    assert rows["MG"]["features"]["treatment"][0] == "yes"
