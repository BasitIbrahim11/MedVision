"""End-to-end check of Disease Diagnosis region highlighting: are the regions the interface draws on the right place?

Each official TEST image is uploaded through the real API (isolated test-mode app: SQLite, temporary store), analysed
by the deployed pipeline, and every region returned by GET /api/analyses/{id}/regions is fetched exactly as the viewer
draws it (GET /overlay?value=<mask_value>, an RGBA PNG in display space). The drawn pixels are compared with the
expert outline of the same finding type resized to the same display space. This covers routing, preprocessing,
model inference, coordinate transforms back to the original frame, storage and rendering in one measurement.

Per dataset: images with a drawn region; Dice and IoU of drawn vs expert pixels (per image, same finding type);
"hit" = the drawn region overlaps the expert outline; "false regions" = drawn regions touching no expert outline of
their type; recall = expert-outlined images on which a region of that type was drawn.

Datasets (official test splits only, never used for training or model selection):
  kvasir  - Kvasir-SEG official validation set (120 colonoscopy images; polyp masks)
  chestx  - ChestX-Det official test set (553 radiographs; radiologist outlines, 6 finding types)
  cbis    - CBIS-DDSM official test set (full-field mammograms; mass / calcification outlines)
Run: PYTHONPATH=backend:scripts backend/.venv/bin/python -W ignore scripts/evaluate_localization_api.py kvasir chestx cbis
"""

from __future__ import annotations

import atexit
import base64
import csv
import io
import os
import secrets
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"
_tmp = tempfile.mkdtemp(prefix="mv-loc-eval-")
atexit.register(shutil.rmtree, _tmp, ignore_errors=True)  # isolated test database and encrypted store
os.environ.update(
    MEDVISION_ENV="test",
    MEDVISION_DATABASE_URL=f"sqlite:///{_tmp}/eval.db",
    MEDVISION_QDRANT_URL=":memory:",
    MEDVISION_DATA_DIR=f"{_tmp}/data",
    MEDVISION_MODEL_DIR=str(ROOT / "data" / "models"),
    MEDVISION_STORAGE_KEY=base64.b64encode(secrets.token_bytes(32)).decode(),
    MEDVISION_JWT_SECRET=secrets.token_urlsafe(48),
    MEDVISION_ALLOWED_ORIGINS='["http://testserver"]',
    MEDVISION_REGISTRATION_REQUIRES_APPROVAL="false",
)

from eval_common import write_result  # noqa: E402

CXR_TYPES = {  # region label keyword -> ChestX-Det outline names of that finding type
    "consolidation": ["consolidation"],
    "effusion": ["effusion"],
    "atelectasis": ["atelectasis"],
    "pneumothorax": ["pneumothorax"],
    "nodule": ["nodule", "mass"],
    "mass": ["nodule", "mass"],
    "cardiomegaly": ["cardiomegaly"],
    "heart": ["cardiomegaly"],
}


CHESTX_OTHER = ["calcification", "diffuse_nodule", "emphysema", "fibrosis", "fracture", "pleural_thickening"]


def _mask(b: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(b)).convert("L")) > 127


def kvasir():
    import pyarrow.parquet as pq

    for r in pq.read_table(DATASETS / "kvasir_seg" / "validation.parquet").to_pylist():
        yield r["name"], r["image"]["bytes"], {"modality": "ENDO"}, {"polyp": _mask(r["annotation"]["bytes"])}


def chestx():
    import pyarrow.parquet as pq

    names = sorted({n for v in CXR_TYPES.values() for n in v} | set(CHESTX_OTHER))
    for f in sorted((DATASETS / "chestx_det" / "data").glob("test-*.parquet")):
        for r in pq.read_table(f, columns=["image_id", "image"] + [f"{n}_mask" for n in names]).to_pylist():
            gt = {}
            for n in names:
                if r[f"{n}_mask"]:
                    gt[n] = _mask(r[f"{n}_mask"]["bytes"])
            if gt:  # generic "lung abnormality" regions are scored against any radiologist outline
                gt["any"] = np.any([m for m in gt.values()], axis=0)
            yield r["image_id"], r["image"]["bytes"], {"modality": "CXR", "body_part": "Chest"}, gt


def cbis():
    from specialist_data import cbis_train_patients

    root = DATASETS / "cbis_ddsm_seg"
    cases: dict[str, dict] = {}
    train_pats = (
        cbis_train_patients()
    )  # 25 patients appear in both official lists: their images are not independent
    for r in csv.DictReader(open(root / "dataset_info.csv")):
        if r["split"] != "test" or r["patient_id"] in train_pats:
            continue
        key = r["case_id"].rsplit("_", 1)[0]
        c = cases.setdefault(key, {"img": root / r["image_path"], "masks": [], "ok": True})
        c["masks"].append((r["abnormality_type"], root / r["mask_path"]))
    for key, c in sorted(cases.items()):
        try:
            img = Image.open(c["img"])
            img.load()
            gt: dict[str, np.ndarray] = {}
            for kind, mp in c["masks"]:
                m = np.array(Image.open(mp).convert("L")) > 127
                gt[kind] = gt.get(kind, np.zeros_like(m)) | m
        except Exception:  # noqa: BLE001 - not (yet) downloaded
            continue
        buf = io.BytesIO()
        img.convert("L").save(buf, "PNG")
        side = "Right" if "_RIGHT_" in key else "Left"
        yield key, buf.getvalue(), {"modality": "MG", "body_part": f"{side} breast"}, gt


SOURCES = {"kvasir": kvasir, "chestx": chestx, "cbis": cbis}
DESCRIPTIONS = {
    "kvasir": "Kvasir-SEG official validation set (Jha D et al. MMM 2020): colonoscopy frames with polyp masks.",
    "chestx": "ChestX-Det official test set (Lian J et al. IEEE TMI 2021): NIH radiographs with radiologist outlines; "
    "generic 'lung abnormality' regions are scored against the union of all 13 outlined finding types ('any').",
    "cbis": "CBIS-DDSM official test set (Lee RS et al. Sci Data 2017), patient-disjoint part (patients with any "
    "training image excluded): mammograms with mass/calcification outlines.",
}


def _type_of(dataset: str, label: str) -> list[str]:
    low = label.lower()
    if dataset == "kvasir":
        return ["polyp"] if "polyp" in low else []
    if dataset == "cbis":
        return ["mass"] if "mass" in low else ["calcification"] if "calcification" in low else []
    for k, v in CXR_TYPES.items():
        if k in low:
            return v
    return ["any"] if "abnormality" in low else []


def _resize(m: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return (
        np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)) > 127
    )


def run(dataset: str, client, limit: int | None) -> dict:
    per_type = defaultdict(lambda: {"dice": [], "iou": [], "hit": 0, "regions": 0, "false_regions": 0,
                                    "images_with_outline": 0, "images_outlined_and_drawn": 0})  # fmt: skip
    unmapped, n_images, failures = defaultdict(int), 0, 0
    for i, (name, data, form, gt) in enumerate(SOURCES[dataset]()):
        if limit and i >= limit:
            break
        st = client.post("/api/studies", files={"files": (f"{name}.png", data, "image/png")}, data=form)
        if st.status_code != 201:
            failures += 1
            continue
        a = client.post(f"/api/studies/{st.json()['id']}/analyses", json={"force": True}).json()
        a = client.get(f"/api/analyses/{a['id']}").json()
        if a["status"] != "completed":
            failures += 1
            continue
        n_images += 1
        drawn: dict[str, np.ndarray] = {}
        for reg in client.get(f"/api/analyses/{a['id']}/regions").json():
            types = _type_of(dataset, reg["label"])
            if not types:
                unmapped[reg["label"]] += 1
                continue
            key = "+".join(types)
            if reg["mask_value"] is None:  # box-only region: rasterise the box in the original frame
                h, w = next(iter(gt.values())).shape if gt else (0, 0)
                m = np.zeros((h, w), bool)
                x0, y0, x1, y1 = (int(round(v)) for v in reg["box"])
                m[y0:y1, x0:x1] = True
            else:
                png = client.get(
                    f"/api/analyses/{a['id']}/overlay/{reg['localization_id']}?value={reg['mask_value']}"
                ).content
                m = np.array(Image.open(io.BytesIO(png)))[..., 3] > 0
            truth = np.zeros(m.shape, bool)
            for t in types:
                if t in gt:
                    truth |= _resize(gt[t], m.shape)
            s = per_type[key]
            s["regions"] += 1
            if (m & truth).any():
                s["hit"] += 1
            else:
                s["false_regions"] += 1
            drawn[key] = (drawn[key] | m) if key in drawn and drawn[key].shape == m.shape else m
        types_here = {"+".join(v) for v in CXR_TYPES.values()} | {"any"} if dataset == "chestx" else set(gt)
        for key in types_here:
            truth_parts = [gt[t] for t in key.split("+") if t in gt]
            if not truth_parts:
                continue
            s = per_type[key]
            s["images_with_outline"] += 1
            if key in drawn:
                m = drawn[key]
                truth = np.any([_resize(t, m.shape) for t in truth_parts], axis=0)
                inter, union = (m & truth).sum(), (m | truth).sum()
                s["dice"].append(float(2 * inter / max(m.sum() + truth.sum(), 1)))
                s["iou"].append(float(inter / max(union, 1)))
                s["images_outlined_and_drawn"] += 1
        if (i + 1) % 25 == 0:
            print(dataset, i + 1, {k: (v["regions"], v["hit"]) for k, v in per_type.items()}, flush=True)
    out = {}
    for key, s in per_type.items():
        out[key] = {
            "regions_drawn": s["regions"],
            "regions_overlapping_expert_outline": s["hit"],
            "false_regions": s["false_regions"],
            "region_precision": round(s["hit"] / s["regions"], 4) if s["regions"] else None,
            "images_with_expert_outline": s["images_with_outline"],
            "outline_recall": round(s["images_outlined_and_drawn"] / s["images_with_outline"], 4)
            if s["images_with_outline"]
            else None,
            "dice_mean_where_drawn": round(float(np.mean(s["dice"])), 4) if s["dice"] else None,
            "dice_median_where_drawn": round(float(np.median(s["dice"])), 4) if s["dice"] else None,
            "iou_mean_where_drawn": round(float(np.mean(s["iou"])), 4) if s["iou"] else None,
        }
    return {
        "n_images": n_images,
        "failed": failures,
        "per_finding_type": out,
        "unmapped_region_labels": dict(unmapped),
    }


def main() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--limit=")), None)
    results = {}
    with TestClient(app) as c:
        c.post("/api/auth/register", json={"email": "eval@example.org", "full_name": "Eval Runner", "password": "correct-horse-1"})  # fmt: skip
        c.post("/api/auth/login", json={"email": "eval@example.org", "password": "correct-horse-1"})
        for d in args or list(SOURCES):
            results[d] = run(d, c, limit)
            print(d, results[d], flush=True)
    if limit:
        print("--limit given: results not written")
        return
    write_result(
        "localization_api_" + "_".join(sorted(results)) + ".json",
        {
            "task": "Disease Diagnosis region highlighting, measured end to end through the API on official test sets",
            "protocol": __doc__.split("Datasets")[0].strip(),
            "datasets": {d: DESCRIPTIONS[d] for d in results},
            "metrics": results,
        },
    )


if __name__ == "__main__":
    main()
