"""Image Analysis / Disease Diagnosis separation, radiographs, library status, history lists, exports and the
System & AI Infrastructure endpoint."""

from __future__ import annotations

import re

from conftest import register
from helpers import dicom_2d, png_bytes, synthetic_cxr_like
from test_diagnosis import _finding, _insert, _result, _study

DISEASE = re.compile(r"tumou?r|pneumon|tubercul|glioma|abnormal|lesion|suspect|consolidation", re.I)


def _abnormal_cxr_result(study: dict) -> dict:
    sid = study["series"][0]["id"]
    res = _result(
        study,
        [
            _finding(
                "F1",
                "Tuberculosis-pattern abnormality",
                "suspected",
                series_id=sid,
                primary=True,
                abnormality_ids=["A1"],
            )
        ],
        abnormalities=[
            {
                "id": "A1",
                "finding_id": "F1",
                "label": "Area of possible abnormality",
                "series_id": sid,
                "model_id": "medvision-cxr-lesion",
                "source": "segmentation",
                "localization_id": "L2",
                "location": "left lung, upper zone",
                "metrics": {"area_cm2": 3.1},
            }
        ],
    )
    res["assessment"] = {"category": "abnormal", "summary": "Abnormal chest radiograph."}
    res["observations"] = [
        "Frontal chest radiograph (projection not recorded).",
        "Both lung fields are outlined.",
        "Cardiothoracic ratio 0.48 (conventional upper limit 0.50 on a PA film; projection not recorded).",
        "Area of possible abnormality outlined in the left lung, upper zone; 3.1 cm².",
        "Lesion burden: 4 %.",
    ]
    res["structures"] = [
        {
            "id": "S1",
            "name": "Heart",
            "series_id": sid,
            "localization_id": "L1",
            "mask_value": 1,
            "description": "Heart outline",
        }
    ]
    res["measurements"] = [
        {
            "name": "Cardiothoracic ratio",
            "value": 0.48,
            "unit": "ratio",
            "method": "outlines",
            "model_id": "x",
        },
        {
            "name": "Lesion burden",
            "value": 4,
            "unit": "%",
            "method": "outlines",
            "model_id": "x",
            "finding_id": "F1",
        },
    ]
    res["quality_report"] = [{"aspect": "Resolution", "rating": "good", "text": "256 × 256 pixels."}]
    return res


def test_image_analysis_describes_without_diagnosing(client):
    user = register(client)
    study = _study(client)
    aid = _insert(study, user["id"], _abnormal_cxr_result(study))
    d = client.get(f"/api/analyses/{aid}/description").json()
    text = " ".join(
        [
            *d["observations"],
            *(m["name"] for m in d["measurements"]),
            *(s["name"] for s in d["structures"]),
            *(f"{c['label']} {c['value']}" for c in d["characteristics"]),
            d["general_description"],
        ]
    )
    assert not DISEASE.search(text), text
    assert "Cardiothoracic ratio" in [m["name"] for m in d["measurements"]]
    assert d["anatomy_localization_ids"] == ["L1"]  # anatomy outlines only, never the abnormality mask L2
    assert {"Matrix", "Colour", "Pixel spacing"} <= {c["label"] for c in d["characteristics"]}
    # the diagnosis section still reports the finding
    dx = client.get(f"/api/analyses/{aid}/diagnosis").json()
    assert dx["diagnoses"] and dx["assessment"]["category"] == "abnormal"


def test_radiographs_are_one_category(client):
    register(client)
    up = lambda **data: client.post(  # noqa: E731
        "/api/studies", files={"files": ("x.png", png_bytes(synthetic_cxr_like(256)), "image/png")}, data=data
    ).json()
    assert up(modality="XR", body_part="Chest")["modality"] == "CXR"  # chest X-ray -> validated chest models
    knee = up(modality="XR", body_part="Knee")
    assert knee["modality"] == "XR" and knee["body_part"] == "Knee"  # other regions: described, not diagnosed
    dcm = client.post(
        "/api/studies",
        files={
            "files": (
                "h.dcm",
                dicom_2d(synthetic_cxr_like(256).astype("uint16") * 16, BodyPartExamined="HAND"),
                "application/dicom",
            )
        },
    ).json()
    assert dcm["modality"] == "XR"
    codes = {s["modality"] for s in client.get("/api/studies?modality=XR*").json()}
    assert codes == {"CXR", "XR"}
    models = client.get("/api/models").json()["modalities"]
    names = {m["code"]: m["name"] for m in models}
    assert names["CXR"].startswith("Radiograph (X-ray)") and names["XR"].startswith("Radiograph (X-ray)")


def test_library_lists_carry_analysis_status_and_study_names(client, monkeypatch):
    from app.schemas.evidence import GroundedAnswer, Verification
    from app.services import grounded

    monkeypatch.setattr(
        grounded,
        "generate",
        lambda task, *, evidence, **kw: GroundedAnswer(
            answer="## Findings\nNo localised abnormality [IMG-1].",
            detail="balanced",
            evidence=evidence,
            verification=Verification(
                method="t", claims=[], supported=1, weak=0, unsupported=0, removed_content=[]
            ),
            evidence_sufficiency="limited",
        ),
    )
    user = register(client)
    s1, s2 = _study(client), _study(client)
    aid = _insert(s1, user["id"], _result(s1, []))
    status = {s["id"]: s["analysis_status"] for s in client.get("/api/studies").json()}
    assert status == {s1["id"]: "completed", s2["id"]: "none"}
    rep = client.post("/api/reports", json={"analysis_id": aid, "detail": "short"}).json()
    row = client.get("/api/reports").json()[0]
    assert (row["id"], row["study_title"], row["modality"], row["study_id"]) == (
        rep["id"],
        "synthetic",
        "CXR",
        s1["id"],
    )


def test_treatment_summaries_are_listed_and_downloadable(client):
    from app.core.db import session_scope
    from app.db_models import TreatmentBrief

    user = register(client)
    s = _study(client)
    aid = _insert(s, user["id"], _result(s, []))
    with session_scope() as db:
        b = TreatmentBrief(
            owner_id=user["id"],
            analysis_id=aid,
            condition="Airspace consolidation",
            detail="detailed",
            status="completed",
            content={
                "sections": [{"title": "Overview", "body": "Supportive care [GDL-1]."}],
                "evidence": [],
                "findings": [{"name": "Airspace consolidation"}],
            },
        )
        db.add(b)
        db.flush()
        bid = b.id
    rows = client.get("/api/treatment").json()
    assert (
        rows[0]["study_title"] == "synthetic"
        and rows[0]["modality"] == "CXR"
        and rows[0]["detail"] == "detailed"
    )
    for fmt in ("pdf", "docx"):
        r = client.get(f"/api/treatment/{bid}/export?format={fmt}")
        assert (
            r.status_code == 200
            and "attachment" in r.headers["content-disposition"]
            and len(r.content) > 1000
        )
    assert client.get(f"/api/treatment/{bid}/export?format=txt").status_code == 400


def test_dashboard_overview_counts_real_findings(client):
    from app.services import study_analysis

    user = register(client)
    s = _study(client)
    res = _abnormal_cxr_result(s)
    res["pipeline_version"] = study_analysis.pipeline_version()
    _insert(s, user["id"], res)
    d = client.get("/api/dashboard").json()
    assert d["studies"] == 1 and d["studies_analysed"] == 1
    assert d["assessment_overview"] == {"abnormal": 1}
    assert len(d["findings_overview"]) == 1 and d["findings_overview"][0]["studies"] == 1


def test_infrastructure_reports_measured_values_only(client, monkeypatch):
    from app.services import telemetry

    register(client)
    monkeypatch.setattr(telemetry, "heartbeats", lambda: {"vision": None, "llm": None})
    body = client.get("/api/system/infrastructure").json()
    host = body["hardware"]["host"]
    assert host["available"] and host["memory_total_mb"] > 0 and 0 <= host["cpu_percent"] <= 100
    gpu = body["hardware"]["gpu"]
    assert gpu["available"] in (True, False) and ("name" in gpu if gpu["available"] else gpu["reason"])
    names = {s["name"]: s for s in body["services"]}
    assert names["Backend API"]["status"] == "ok"
    assert (
        names["Imaging inference worker"]["status"] == "down"
    )  # no heartbeat -> reported down, not assumed up
    assert {m["id"] for m in body["inference"]["models"]} >= {
        "medvision-cxr-lesion",
        "medvision-brain-mri-2d",
    }
    assert body["system"]["pipeline_version"] and body["system"]["storage"]["study_data_mb"] >= 0
    # administrative control requires system.configure
    assert client.post("/api/system/controls/llm", json={"action": "explode"}).status_code == 422


def test_disease_trends_bucket_studies_by_upload_week():
    from datetime import UTC, datetime, timedelta

    from app.api.routes.system import finding_trends

    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    dated = [
        (now - timedelta(days=29), {"Pneumonia"}),  # W1
        (now - timedelta(days=20), {"Pneumonia", "Pleural effusion"}),  # W2
        (now - timedelta(days=1), {"Pneumonia"}),  # W4
        (now - timedelta(hours=1), {"Brain tumour"}),  # W4
        (now - timedelta(hours=2), set()),  # analysed, no finding: counted in studies only
        (now - timedelta(days=45), {"Pneumonia"}),  # outside the period
        ((now - timedelta(days=2)).replace(tzinfo=None), {"Nodule"}),  # naive timestamp treated as UTC
    ]
    t = finding_trends(dated, now)
    assert [b["label"] for b in t["buckets"]] == ["W1", "W2", "W3", "W4"]
    series = {x["name"]: x["counts"] for x in t["series"]}
    assert list(series) == ["Pneumonia", "Brain tumour", "Nodule"]  # top 3 by count, ties by name
    assert series["Pneumonia"] == [1, 1, 0, 1]
    assert series["Brain tumour"] == [0, 0, 0, 1]
    assert t["studies_per_bucket"] == [1, 1, 0, 4]


def test_vision_worker_parent_never_initialises_cuda():
    """Regression: the heartbeat of the forking vision worker called torch.cuda in the parent process, so every
    analysis job (a forked child) failed with 'Cannot re-initialize CUDA in forked subprocess'. Reproduced in a fresh
    interpreter: run the parent-side heartbeat code, then fork and use CUDA in the child, as RQ does."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    code = """
import os, sys
from app.services import telemetry
info = telemetry.worker_device()      # what the heartbeat publishes
telemetry.gpu_status()                # what the heartbeat loop measures
import torch
assert not torch.cuda.is_initialized(), "the worker parent initialised CUDA"
pid = os.fork()
if pid == 0:
    try:
        if info["cuda"]:
            torch.zeros(1, device="cuda").add_(1)
        os._exit(0)
    except Exception as exc:
        print(exc)
        os._exit(1)
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
"""
    backend = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", code], cwd=backend, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    if shutil.which("nvidia-smi") is None:
        print("no NVIDIA GPU here: fork safety checked without the CUDA step")
