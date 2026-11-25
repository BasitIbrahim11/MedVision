"""MedVision chest radiograph disease classifier v2: trained on NIH ChestX-ray14 (official patient-level split).

Why: the v1 disease layer used public TorchXRayVision models that were NOT trained on NIH (so NIH could be its test
set). Their NIH test AUROC for consolidation/pneumonia, pneumothorax, atelectasis and nodule/mass was 0.58-0.65 - a
cross-dataset generalisation gap, not a preprocessing fault (identical scores with TorchXRayVision's own pipeline) -
so those findings were never reported and chest diagnoses were mostly "abnormal radiograph" without a disease name.

Protocol
* Data: every complete NIH archive in data/datasets/nih; labels from Data_Entry_2017_v2020.csv. Official
  train_val list -> training (90 % of its patients) and VALIDATION (10 % of its patients, held out); official
  test list -> TEST (patients disjoint from both).
* Model: DenseNet-121 (1 channel, 320 px, the deployed TorchXRayVision preprocessing) initialised from the public
  TorchXRayVision MIMIC-CXR (CheXpert labeller) weights, which contain no NIH images; 14 NIH labels, BCE.
* Selection on VALIDATION only: epoch (mean AUROC of the 7 clinical categories) and per-category thresholds
  (sensitivity-oriented: the highest threshold with validation sensitivity >= 0.70, provided specificity >= 0.75 there;
  otherwise maximum F1 with specificity >= 0.85). Reporting rule fixed in advance: a category is reported only if its
  TEST AUROC is >= 0.70 (same bar as v1).
* TEST (NIH official) evaluated once; external checks: paediatric pneumonia (PneumoniaMNIST test, consolidation),
  Shenzhen test / Montgomery (rate of any disease reported on films labelled normal).

Writes data/models/medvision/cxr_disease_v2.pt, data/models/medvision/cxr_disease_v2.json (deployed configuration)
and data/evaluations/cxr_disease_v2_nih.json. Image cache: data/datasets/_cache/nih_320_*.
Run: PYTHONPATH=backend backend/.venv/bin/python scripts/train_cxr_disease.py [--epochs 8]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from evaluate_cxr_diseases import CATEGORIES, NIH_LABELS, binary_metrics
from PIL import Image
from sklearn.metrics import roc_auc_score

from app.ai import cxr
from eval_common import DATASETS, ROOT, write_result

DEVICE = "cuda"
SIZE = 320
OUT = ROOT / "data" / "models" / "medvision"
NIH = DATASETS / "nih"
CACHE = DATASETS / "_cache"
MIN_TEST_AUROC = 0.70
SENS_TARGET, SPEC_FLOOR, SPEC_FALLBACK = 0.70, 0.75, 0.85


# ----------------------------------------------------------------------------------------------- data


def crop320(img8: np.ndarray) -> np.ndarray:
    """The deployed preprocessing (cxr.prepare: 8-bit, centre square crop) resized like cxr._resize_t, kept as uint8.
    xrv normalisation is affine, so normalising after the resize equals the deployed order."""
    inp = cxr.prepare(img8.astype(np.float32))
    t = cxr._resize_t(inp.xrv, SIZE)[0, 0].numpy()  # xrv units
    return np.clip(np.round((t / 1024 + 1) / 2 * 255), 0, 255).astype(np.uint8)


def to_xrv(x8: torch.Tensor) -> torch.Tensor:
    return (x8.float() / 255 * 2 - 1) * 1024


def complete_archives() -> list[Path]:
    out = []
    for z in sorted(NIH.glob("images_*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                zf.namelist()
            out.append(z)
        except zipfile.BadZipFile:
            print(f"skipping incomplete archive {z.name}", flush=True)
    return out


def _init_worker() -> None:
    torch.set_num_threads(1)


def _cache_chunk(chunk: list[tuple[int, str, str]]) -> None:
    mm = np.load(CACHE / "nih_320_images.npy", mmap_mode="r+")
    zips: dict[str, zipfile.ZipFile] = {}
    for i, z, n in chunk:
        zf = zips.setdefault(z, zipfile.ZipFile(z))
        mm[i] = crop320(np.array(Image.open(io.BytesIO(zf.read(n))).convert("L")))
    mm.flush()


def build_cache() -> dict:
    meta_path = CACHE / "nih_320_meta.npz"
    archives = complete_archives()
    if meta_path.exists():
        m = np.load(meta_path, allow_pickle=True)
        if list(m["archives"]) == [a.name for a in archives]:
            return {k: m[k] for k in m.files}
    rows = {r["Image Index"]: r for r in csv.DictReader(open(NIH / "Data_Entry_2017_v2020.csv"))}
    test = set((NIH / "test_list.txt").read_text().split())
    items = []
    for z in archives:
        with zipfile.ZipFile(z) as zf:
            items += [(z, n) for n in zf.namelist() if n.startswith("images/") and n.endswith(".png")]
    CACHE.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        CACHE / "nih_320_images.npy", mode="w+", dtype=np.uint8, shape=(len(items), SIZE, SIZE)
    )
    del mm  # created; worker processes fill it (threads were GIL-bound to one core)
    indexed = [(i, str(z), n) for i, (z, n) in enumerate(items)]
    chunks = [indexed[s : s + 1000] for s in range(0, len(indexed), 1000)]
    t0 = time.time()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2), initializer=_init_worker) as pool:
        for k, _ in enumerate(pool.map(_cache_chunk, chunks)):
            print(
                f"  cached {min((k + 1) * 1000, len(items))}/{len(items)} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    names = [Path(n).name for _, n in items]
    meta = {
        "archives": np.array([a.name for a in archives]),
        "names": np.array(names),
        "test": np.array([n in test for n in names]),
        "patient": np.array([int(rows[n]["Patient ID"]) for n in names]),
        "view": np.array([rows[n]["View Position"] for n in names]),
        "y": np.array(
            [[lab in rows[n]["Finding Labels"].split("|") for lab in NIH_LABELS] for n in names], np.uint8
        ),
    }
    np.savez(meta_path, **meta)
    return meta


# ----------------------------------------------------------------------------------------------- model


def build_model(pretrained: bool = True) -> torch.nn.Module:
    """torchvision DenseNet-121 with a 1-channel stem and 14 outputs; feature weights from TorchXRayVision mimic_ch."""
    net = torchvision.models.densenet121(num_classes=len(NIH_LABELS))
    net.features.conv0 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        src = xrv.models.DenseNet(
            weights="densenet121-res224-mimic_ch", cache_dir=str(ROOT / "data" / "models" / "torchxrayvision")
        )
        feats = {k: v for k, v in src.state_dict().items() if k.startswith("features.")}
        missing, unexpected = net.load_state_dict(feats, strict=False)
        assert not unexpected and all(k.startswith("classifier") for k in missing), (missing, unexpected)
    return net


def augment(x: torch.Tensor) -> torch.Tensor:
    """GPU batch augmentation on xrv-unit images: small affine (no flips: laterality matters), contrast, gamma."""
    b = x.shape[0]
    ang = (torch.rand(b, device=x.device) - 0.5) * 2 * np.deg2rad(10)
    sc = 1 + (torch.rand(b, device=x.device) - 0.5) * 0.2
    tx, ty = (torch.rand(2, b, device=x.device) - 0.5) * 0.1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    u = (x / 1024 + 1) / 2  # [0, 1]
    u = u.clamp(0, 1) ** torch.exp((torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.5)
    u = (u - 0.5) * (1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3) + 0.5
    return (u.clamp(0, 1) * 2 - 1) * 1024


def category_scores(p: np.ndarray) -> dict[str, np.ndarray]:
    """Clinical category score = max over its NIH labels (same rule as v1 and the deployed layer)."""
    return {c: p[:, [NIH_LABELS.index(lab) for lab in labs]].max(1) for c, (labs, _) in CATEGORIES.items()}


def category_truth(y: np.ndarray) -> dict[str, np.ndarray]:
    return {c: y[:, [NIH_LABELS.index(lab) for lab in labs]].max(1) for c, (labs, _) in CATEGORIES.items()}


@torch.no_grad()
def predict(net, images: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    idx = np.arange(len(images)) if idx is None else idx
    out = []
    for s in range(0, len(idx), 128):
        x = to_xrv(torch.from_numpy(np.ascontiguousarray(images[idx[s : s + 128]]))[:, None].to(DEVICE))
        with torch.autocast("cuda"):
            out.append(torch.sigmoid(net(x).float()).cpu().numpy())
    return np.concatenate(out)


def mean_auroc(y: np.ndarray, p: np.ndarray) -> float:
    st, ct = category_scores(p), category_truth(y)
    return float(np.mean([roc_auc_score(ct[c], st[c]) for c in CATEGORIES if 0 < ct[c].sum() < len(ct[c])]))


def train(images, meta, tr_idx, va_idx, epochs: int) -> tuple[torch.nn.Module, list]:
    net = build_model().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    bs = 32
    steps = epochs * (len(tr_idx) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    y = torch.from_numpy(meta["y"].astype(np.float32))
    rng = np.random.default_rng(2026)
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr_idx)
        t0, tot = time.time(), 0.0
        for s in range(0, len(perm) - bs + 1, bs):
            b = np.sort(perm[s : s + bs])  # sorted reads from the memmap
            x = augment(
                to_xrv(
                    torch.from_numpy(np.ascontiguousarray(images[b]))[:, None].to(DEVICE, non_blocking=True)
                )
            )
            with torch.autocast("cuda"):
                loss = F.binary_cross_entropy_with_logits(net(x).float(), y[b].to(DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        net.eval()
        auc = mean_auroc(meta["y"][va_idx], predict(net, images, va_idx))
        log.append({"epoch": ep + 1, "loss": round(tot / max(len(perm) // bs, 1), 4), "val_mean_category_auroc": round(auc, 4), "seconds": round(time.time() - t0)})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        if auc > best:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval(), log


# ----------------------------------------------------------------------------------------------- evaluation


def pick_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, str]:
    grid = np.unique(np.quantile(s, np.linspace(0.0, 0.999, 1000)))
    sens = np.array([(s[y == 1] >= t).mean() for t in grid])
    spec = np.array([(s[y == 0] < t).mean() for t in grid])
    ok = (sens >= SENS_TARGET) & (spec >= SPEC_FLOOR)
    if ok.any():
        return float(grid[np.where(ok)[0].max()]), f"sensitivity >= {SENS_TARGET} (validation)"
    f1 = [2 * ((s >= t) & (y == 1)).sum() / max((s >= t).sum() + y.sum(), 1) if sp >= SPEC_FALLBACK else -1 for t, sp in zip(grid, spec, strict=True)]  # fmt: skip
    return float(grid[int(np.argmax(f1))]), f"maximum F1 with specificity >= {SPEC_FALLBACK} (validation)"


def external_sets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Shenzhen test, Montgomery and PneumoniaMNIST test, preprocessed exactly like NIH (and like deployment)."""
    split = json.loads((OUT / "cxr_lesion_split.json").read_text())
    load = lambda p: crop320(np.array(Image.open(p).convert("L")))  # noqa: E731
    sz = DATASETS / "shenzhen" / "CXR_png"
    shen = [n for n in split["test"]]
    mg = sorted((DATASETS / "montgomery" / "MontgomerySet" / "CXR_png").glob("*.png"))
    pm = np.load(DATASETS / "medmnist" / "pneumoniamnist_224.npz")
    return {
        "shenzhen_test": (
            np.stack([load(sz / f"{n}.png") for n in shen]),
            np.array([int(n.split("_")[-1]) for n in shen]),
        ),
        "montgomery": (np.stack([load(p) for p in mg]), np.array([int(p.stem.split("_")[-1]) for p in mg])),
        "pneumonia_test": (np.stack([crop320(i) for i in pm["test_images"]]), pm["test_labels"].ravel()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(2026)
    t0 = time.time()
    meta = build_cache()
    images = np.load(CACHE / "nih_320_images.npy", mmap_mode="r")
    test = meta["test"]
    pats = np.unique(meta["patient"][~test])
    rng = np.random.default_rng(2026)
    val_pats = set(rng.choice(pats, size=len(pats) // 10, replace=False).tolist())
    is_val = np.isin(meta["patient"], list(val_pats)) & ~test
    tr_idx, va_idx, te_idx = np.where(~test & ~is_val)[0], np.where(is_val)[0], np.where(test)[0]
    assert not set(meta["patient"][te_idx]) & set(meta["patient"][np.concatenate([tr_idx, va_idx])])
    print(f"NIH images: train {len(tr_idx)}, validation {len(va_idx)}, test {len(te_idx)}", flush=True)

    net, log = train(images, meta, tr_idx, va_idx, args.epochs)
    pv, pt = predict(net, images, va_idx), predict(net, images, te_idx)
    sv, st = category_scores(pv), category_scores(pt)
    yv, yt = category_truth(meta["y"][va_idx]), category_truth(meta["y"][te_idx])
    thresholds, rules, per_test = {}, {}, {}
    for c in CATEGORIES:
        thresholds[c], rules[c] = pick_threshold(yv[c], sv[c])
        per_test[c] = binary_metrics(yt[c], st[c] >= thresholds[c], st[c])
        per_test[c]["validation_auroc"] = round(float(roc_auc_score(yv[c], sv[c])), 4)
    reported = [c for c in CATEGORIES if per_test[c]["auroc"] >= MIN_TEST_AUROC]

    ext = external_sets()
    external = {}
    for name, (x, y) in ext.items():
        p = predict(net, x)
        s = category_scores(p)
        rep = (
            np.stack([s[c] >= thresholds[c] for c in reported], 1)
            if reported
            else np.zeros((len(y), 1), bool)
        )
        d = {"n": int(len(y)), "any_disease_reported_on_normal_films": round(float(rep[y == 0].any(1).mean()), 4),
             "any_disease_reported_on_abnormal_films": round(float(rep[y == 1].any(1).mean()), 4)}  # fmt: skip
        if name == "pneumonia_test":
            d["consolidation_vs_pneumonia_label"] = binary_metrics(
                y, s["consolidation"] >= thresholds["consolidation"], s["consolidation"]
            )
        external[name] = d

    nf = meta["y"][te_idx].sum(1) == 0
    rep_t = (
        np.stack([st[c] >= thresholds[c] for c in reported], 1)
        if reported
        else np.zeros((len(te_idx), 1), bool)
    )
    nih_any = {
        "no_finding_films": int(nf.sum()),
        "any_disease_reported_on_no_finding": round(float(rep_t[nf].any(1).mean()), 4),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / "cxr_disease_v2.pt")
    cfg = {
        "version": "cxr_disease_v2",
        "models": {
            "medvision_v2": {
                "kind": "medvision",
                "file": "cxr_disease_v2.pt",
                "size": SIZE,
                "pathologies": NIH_LABELS,
            }
        },
        "categories": {
            c: {"classifier_labels": CATEGORIES[c][0], "threshold": round(thresholds[c], 6), "rule": rules[c]}
            for c in reported
        },
        "not_reported": {
            c: f"test AUROC {per_test[c]['auroc']:.4f} < {MIN_TEST_AUROC}"
            for c in CATEGORIES
            if c not in reported
        },
        "policy": "independent",
        "overlay": {
            c: False for c in reported
        },  # set by scripts/train_specialist.py cxr localiser evaluation
        "validation": {
            c: {
                k: per_test[c][k]
                for k in (
                    "n_pos",
                    "n_neg",
                    "sensitivity",
                    "specificity",
                    "precision",
                    "f1",
                    "false_positive_rate",
                    "false_negative_rate",
                    "sensitivity_ci95",
                    "specificity_ci95",
                    "auroc",
                )
                if k in per_test[c]
            }
            for c in reported
        },  # fmt: skip
    }
    (OUT / "cxr_disease_v2.json").write_text(json.dumps(cfg, indent=2))
    write_result(
        "cxr_disease_v2_nih.json",
        {
            "model_id": "medvision-cxr-disease",
            "task": "Disease-specific findings on frontal chest radiographs (7 clinical categories)",
            "dataset": "NIH ChestX-ray14 (Wang X et al. CVPR 2017), archives: " + ", ".join(meta["archives"].tolist()),
            "split": "Official patient-level train_val/test lists; 10% of train_val patients held out for validation.",
            "n": {"train": int(len(tr_idx)), "validation": int(len(va_idx)), "test": int(len(te_idx))},
            "independent_of_training_data": "Test patients are disjoint from training/validation patients; the "
            "initialisation weights (TorchXRayVision MIMIC-CXR) contain no NIH images.",
            "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
            "thresholds": {c: {"value": round(thresholds[c], 6), "rule": rules[c]} for c in CATEGORIES},
            "metrics": {"per_category_test": per_test, "reported_categories": reported, "nih_test_no_finding": nih_any, "external": external},
            "train_log": log,
            "label_quality_note": "NIH labels were mined from reports by NLP (estimated >90% accuracy for most labels, lower "
            "for pneumonia/infiltration); the official test split consists largely of follow-up films of chronically ill "
            "patients. Measured specificity and precision carry this label noise.",
            "training_minutes": round((time.time() - t0) / 60, 1),
        },
    )  # fmt: skip
    print(
        json.dumps(
            {
                c: {k: per_test[c][k] for k in ("auroc", "sensitivity", "specificity", "precision")}
                for c in CATEGORIES
            },
            indent=1,
        )
    )
    print("reported:", reported, "external:", json.dumps(external))


if __name__ == "__main__":
    main()
