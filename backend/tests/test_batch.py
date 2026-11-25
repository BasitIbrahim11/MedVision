"""Batch processing (Run All Analyses / Generate Reports / Run Disease Diagnosis for selected studies)."""

from __future__ import annotations

from conftest import MODEL_DIR, register
from helpers import png_bytes, synthetic_cxr_like
from test_diagnosis import _finding, _insert, _result, _study

from app.schemas.evidence import GroundedAnswer, Verification


def _stub_llm(monkeypatch):
    from app.services import grounded

    def fake_generate(task, *, evidence, **kw):
        return GroundedAnswer(
            answer="## Impression\n1. Test impression [IMG-1].",
            detail="balanced",
            evidence=evidence,
            verification=Verification(
                method="t", claims=[], supported=1, weak=0, unsupported=0, removed_content=[]
            ),
            evidence_sufficiency="limited",
        )

    monkeypatch.setattr(grounded, "generate", fake_generate)


def _current(study, owner_id, findings=()):
    from app.services import study_analysis

    res = _result(study, list(findings))
    res["pipeline_version"] = study_analysis.pipeline_version()
    return _insert(study, owner_id, res)


def test_batch_reuses_current_analyses_and_reports(client, monkeypatch):
    _stub_llm(monkeypatch)
    user = register(client)
    s1, s2 = _study(client), _study(client)
    sid = s1["series"][0]["id"]
    a1 = _current(
        s1, user["id"], [_finding("F1", "Pleural effusion", "suspected", series_id=sid, primary=True)]
    )
    a2 = _current(s2, user["id"])

    b = client.post(
        "/api/batches", json={"kind": "diagnosis", "study_ids": [s1["id"], s2["id"], s1["id"]]}
    ).json()
    assert b["total"] == 2 and b["status"] == "completed" and b["counts"]["completed"] == 2
    assert {it["analysis_id"] for it in b["items"]} == {a1, a2} and all(it["reused"] for it in b["items"])

    r = client.post(
        "/api/batches", json={"kind": "report", "study_ids": [s1["id"], s2["id"]], "detail": "short"}
    ).json()
    assert r["status"] == "completed" and r["counts"]["completed"] == 2
    reports = {it["report_id"] for it in r["items"]}
    assert len(reports) == 2 and None not in reports  # one report per study
    for it in r["items"]:
        rep = client.get(f"/api/reports/{it['report_id']}").json()
        assert rep["status"] == "completed" and rep["analysis_id"] == it["analysis_id"]
    again = client.post(
        "/api/batches", json={"kind": "report", "study_ids": [s1["id"], s2["id"]], "detail": "short"}
    ).json()
    assert {it["report_id"] for it in again["items"]} == reports and all(
        it["reused"] for it in again["items"]
    )
    assert len(client.get("/api/reports").json()) == 2  # nothing generated twice
    listed = client.get("/api/batches?kind=report").json()
    assert [x["id"] for x in listed] == [again["id"], r["id"]]


def test_batch_diagnosis_skips_studies_without_a_model(client):
    register(client)
    pet = client.post(
        "/api/studies",
        files={"files": ("pet.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"modality": "XR", "body_part": "Knee"},
    ).json()
    b = client.post("/api/batches", json={"kind": "diagnosis", "study_ids": [pet["id"]]}).json()
    item = b["items"][0]
    assert b["status"] == "completed" and item["status"] == "skipped" and "No validated" in item["detail"]
    assert item["analysis_id"] is None  # no inference was run for a skipped diagnosis


def test_batch_runs_missing_analysis_through_the_pipeline(client):
    import pytest

    if not (MODEL_DIR / "biomedclip").exists():
        pytest.skip("BiomedCLIP weights not installed")
    register(client)
    us = client.post(
        "/api/studies",
        files={"files": ("us.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"modality": "US", "body_part": "Abdomen"},
    ).json()
    b = client.post("/api/batches", json={"kind": "analysis", "study_ids": [us["id"]]}).json()
    item = b["items"][0]
    assert item["status"] == "completed" and not item["reused"] and item["analysis_id"]
    a = client.get(f"/api/analyses/{item['analysis_id']}").json()
    assert a["status"] == "completed" and a["result"]["route"] == "US:none"
    again = client.post("/api/batches", json={"kind": "analysis", "study_ids": [us["id"]]}).json()
    assert again["items"][0]["reused"] and again["items"][0]["analysis_id"] == item["analysis_id"]


def test_batch_access_permissions_and_isolation(client):
    owner = register(client)
    mine = _study(client)
    _current(mine, owner["id"])
    client.post("/api/auth/logout")
    register(client, email="other@example.org", name="Other")
    assert (
        client.post("/api/batches", json={"kind": "analysis", "study_ids": [mine["id"]]}).status_code == 404
    )
    theirs = _study(client)
    b = client.post("/api/batches", json={"kind": "analysis", "study_ids": [theirs["id"]]})
    assert b.status_code == 202
    client.post("/api/auth/logout")
    client.post("/api/auth/login", json={"email": "admin@example.org", "password": "correct-horse-1"})
    assert client.post(f"/api/batches/{b.json()['id']}/cancel").status_code in (403, 404)
    assert all(x["id"] != b.json()["id"] for x in client.get("/api/batches").json())  # own batches only


def test_batch_cancel_and_retry(client):
    from app.core.db import session_scope
    from app.db_models import BatchItem, BatchJob

    user = register(client)
    s1, s2 = _study(client), _study(client)
    for s in (s1, s2):
        _current(s, user["id"])
    with session_scope() as db:  # a batch whose step has not run yet (jobs run inline in tests)
        b = BatchJob(owner_id=user["id"], kind="analysis", options={})
        db.add(b)
        db.flush()
        db.add_all([BatchItem(batch_id=b.id, study_id=s["id"], position=i) for i, s in enumerate((s1, s2))])
        db.commit()
        bid = b.id
    c = client.post(f"/api/batches/{bid}/cancel").json()
    assert c["status"] == "cancelled" and c["counts"]["cancelled"] == 2
    r = client.post(f"/api/batches/{bid}/retry").json()
    assert r["status"] == "completed" and r["counts"]["completed"] == 2
    dup = client.post("/api/batches", json={"kind": "analysis", "study_ids": [s1["id"]]}).json()
    assert dup["status"] == "completed"


def test_active_duplicate_batch_is_returned_not_repeated(client):
    from app.core.db import session_scope
    from app.db_models import BatchItem, BatchJob

    user = register(client)
    s1 = _study(client)
    with session_scope() as db:
        b = BatchJob(owner_id=user["id"], kind="diagnosis", options={}, status="running")
        db.add(b)
        db.flush()
        db.add(BatchItem(batch_id=b.id, study_id=s1["id"], position=0, status="processing"))
        db.commit()
        bid = b.id
    again = client.post("/api/batches", json={"kind": "diagnosis", "study_ids": [s1["id"]]}).json()
    assert again["id"] == bid  # double click while running: the same batch, nothing new is queued


def test_treatment_batch_one_summary_per_study_without_inventing_conditions(client, monkeypatch):
    from app.services import treatment

    built = []

    def fake_build(brief, db):
        built.append(brief.id)
        return {"sections": [{"title": "Overview", "body": "Drainage when large [GDL-1]."}], "evidence": []}

    monkeypatch.setattr(treatment, "build", fake_build)
    user = register(client)
    sick, normal = _study(client), _study(client)
    sid = sick["series"][0]["id"]
    _current(sick, user["id"], [_finding("F1", "Pleural effusion", "suspected", series_id=sid, primary=True)])
    _current(
        normal, user["id"], [_finding("F1", "Pleural effusion", "not_detected", series_id=sid, primary=True)]
    )
    pet = client.post(
        "/api/studies",
        files={"files": ("pet.png", png_bytes(synthetic_cxr_like(128)), "image/png")},
        data={"modality": "OTHER"},
    ).json()

    b = client.post(
        "/api/batches", json={"kind": "treatment", "study_ids": [sick["id"], normal["id"], pet["id"]]}
    ).json()
    items = {it["study_id"]: it for it in b["items"]}
    assert b["status"] == "completed", b
    assert items[sick["id"]]["status"] == "completed" and len(built) == 1  # generated once, for the finding
    gen = client.get(f"/api/treatment/{items[sick['id']]['treatment_id']}").json()
    assert gen["status"] == "completed" and "effusion" in gen["condition"].lower()
    ok = client.get(f"/api/treatment/{items[normal['id']]['treatment_id']}").json()
    assert ok["content"]["no_abnormality"] and ok["content"]["sections"] == []  # nothing invented
    assert items[pet["id"]]["status"] == "skipped" and items[pet["id"]]["treatment_id"] is None
    # every summary is in Treatment History; a repeated batch reuses them instead of regenerating
    assert len(client.get("/api/treatment").json()) == 2
    again = client.post(
        "/api/batches", json={"kind": "treatment", "study_ids": [sick["id"], normal["id"]]}
    ).json()
    assert all(it["reused"] for it in again["items"]) and len(built) == 1
    assert len(client.get("/api/treatment").json()) == 2


def test_batch_depth_reaches_the_treatment_prompt_and_is_stored(client, monkeypatch):
    """Short / Balanced / Detailed chosen for a batch is stored with every summary and changes what the language
    model is asked to write (not only its token ceiling). Retrieval and the model are stubbed; the batch is real."""
    from app.rag import retrieve
    from app.schemas.evidence import GroundedAnswer
    from app.services import treatment

    prompts: dict[str, list[str]] = {}

    def fake_generate(task, *, detail, max_tokens=None, **_):
        prompts.setdefault(detail, []).append(task)
        return GroundedAnswer(
            answer="## Treatment objectives\nControl the effusion.\nMEDICATIONS: none", detail=detail
        )

    monkeypatch.setattr(treatment.retrieve, "gather", lambda *a, **k: retrieve.Retrieval([], {}, "", [], 0.0))
    monkeypatch.setattr(treatment.grounded, "generate", fake_generate)
    user = register(client)
    ids = {}
    for depth in ("short", "detailed"):
        st = _study(client)
        sid = st["series"][0]["id"]
        _current(
            st, user["id"], [_finding("F1", "Pleural effusion", "suspected", series_id=sid, primary=True)]
        )
        b = client.post(
            "/api/batches", json={"kind": "treatment", "study_ids": [st["id"]], "detail": depth}
        ).json()
        assert b["status"] == "completed" and b["options"]["detail"] == depth, b
        ids[depth] = b["items"][0]["treatment_id"]
    for depth, tid in ids.items():
        brief = client.get(f"/api/treatment/{tid}").json()
        assert brief["status"] == "completed" and brief["detail"] == depth
        listed = next(x for x in client.get("/api/treatment").json() if x["id"] == tid)
        assert listed["detail"] == depth  # what the history tables show
    assert prompts.keys() == {"short", "detailed"}
    assert all("about 40-80 words per section" in p for p in prompts["short"])
    assert all("about 150-250 words per section" in p for p in prompts["detailed"])
