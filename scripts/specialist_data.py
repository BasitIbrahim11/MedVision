"""Dataset adapters and task definitions for scripts/train_specialist.py.

Each adapter returns {"train"|"val"|"test": {...}, "external": {...}, "provenance": str, "split_note": str}.
Classification / segmentation splits hold images already fitted with ``app.ai.specialist.fit`` (the deployed
preprocessing); detection splits hold file paths and boxes. Splits are separated by patient, slide or lesion
wherever the dataset identifies them; where it does not, ``split_note`` says so and the evaluation inherits that
limitation. Prepared arrays are cached in data/datasets/_cache.
"""

from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from app.ai import specialist as sp
from eval_common import DATASETS

CACHE = DATASETS / "_cache"


@dataclass
class Task:
    name: str  # file stem of the deployed model, e.g. malaria_cell_v1
    model_id: str  # registry model-card id
    version: str
    kind: str  # classify | segment | detect
    description: str
    classes: list[str]
    prepare: Callable[[], dict]
    backbone: str = "convnext_tiny.fb_in22k_ft_in1k"
    size: int = 224
    resize: str = "letterbox"
    epochs: int = 20
    batch: int = 64
    lr: float = 3e-4
    augment: str = "micro"
    tta: list[str] = field(default_factory=lambda: ["hflip"])
    select: str = "macro_auroc"  # validation metric for epoch selection (classify)
    negatives: list[str] = field(default_factory=list)  # normal classes (abnormal-vs-normal metrics)
    positive_classes: list[str] = field(default_factory=list)  # detection: image-level positive classes
    min_region_fraction: float = 0.002  # segmentation: smallest reported region (share of image area)
    arch: dict = field(default_factory=dict)
    vram_mb: int = 500
    # report clinically at group level (e.g. benign / malignant) when the individual classes are not reliable enough
    groups: dict[str, list[str]] = field(default_factory=dict)
    # external test sets (other sites), evaluated without training on them: name -> loader returning {"x", "y"}
    external: dict[str, Callable[[], dict]] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- helpers


def read_rgb(path_or_bytes) -> np.ndarray:
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes | bytearray) else path_or_bytes
    with Image.open(src) as im:
        return np.array(im.convert("RGB"))


def fit_many(images: list, size: int, resize: str, workers: int = 8) -> np.ndarray:
    def one(src):
        rgb = src if isinstance(src, np.ndarray) else read_rgb(src)
        return sp.fit(sp.to_rgb8(rgb), size, resize)[0]

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, images)))


def fit_mask(mask: np.ndarray, size: int, resize: str) -> np.ndarray:
    m3 = np.repeat((mask > 0).astype(np.uint8)[..., None] * 255, 3, -1)
    import cv2

    h, w = mask.shape
    if resize == "squash":
        return cv2.resize(m3[..., 0], (size, size), interpolation=cv2.INTER_NEAREST) > 127
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.zeros((size, size), bool)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(m3[..., 0], (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
    return out


def group_split(groups: list[str], fracs=(0.7, 0.15, 0.15), seed: int = 2026) -> np.ndarray:
    """0/1/2 (train/val/test) per item; whole groups go to one split, filled to the requested image shares."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    total, assign, filled = len(groups), {}, [0, 0, 0]
    for g in uniq:
        k = int(np.argmin([filled[i] / (fracs[i] * total) for i in range(3)]))
        assign[g] = k
        filled[k] += sizes[g]
    return np.array([assign[g] for g in groups])


def cached(name: str, build: Callable[[], dict]) -> dict:
    """Arrays of a prepared dataset (np.savez, allow_pickle for the provenance strings)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["data"].item()
    data = build()
    np.savez(path, data=np.array(data, dtype=object))
    return data


def _split_arrays(x, y, split, extra: dict | None = None) -> dict:
    out = {}
    for k, name in enumerate(("train", "val", "test")):
        m = split == k
        out[name] = {"x": x[m], "y": y[m], **{kk: v[m] for kk, v in (extra or {}).items()}}
    return out


# ----------------------------------------------------------------------------------------------- malaria (cells)

MALARIA_CLASSES = ["parasitized", "uninfected"]


def malaria_cell() -> dict:
    """NIH NLM malaria cell images (Rajaraman et al. 2018): 27,558 segmented thin-smear red blood cells from 150
    P. falciparum-infected and 50 healthy patients (Chittagong Medical College Hospital), Giemsa stain."""

    def build() -> dict:
        root = DATASETS / "malaria_nih" / "cell_images"
        paths, labels, groups = [], [], []
        for k, c in enumerate(("Parasitized", "Uninfected")):
            for p in sorted((root / c).glob("*.png")):
                paths.append(p)
                labels.append(k)
                groups.append(re.split(r"_IMG|_thin|thinF|ThinF", p.name)[0].rstrip("_"))
        x = fit_many(paths, 128, "letterbox")
        split = group_split(groups)
        out = _split_arrays(x, np.array(labels), split)
        out["groups_per_split"] = {
            n: len(set(np.array(groups)[split == k])) for k, n in enumerate(("train", "val", "test"))
        }
        return out

    d = cached("malaria_cell_128", build)
    d["provenance"] = (
        "NIH/NLM Malaria Datasets - cell images (Rajaraman S et al. PeerJ 2018;6:e4568; "
        "https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)"
    )
    d["split_note"] = (
        "70/15/15 split by the patient/slide prefix of the file name (e.g. C100P61): no patient contributes cells "
        f"to two splits. Patient groups per split: {d['groups_per_split']}."
    )
    return d


# ----------------------------------------------------------------------------------------------- blood cells (WBC type)

BLOOD_CLASSES = ["basophil", "eosinophil", "erythroblast", "immature_granulocyte", "lymphocyte", "monocyte", "neutrophil", "platelet"]  # fmt: skip


def bccd_annotations(split: str) -> list[dict]:
    root = DATASETS / "bccd" / "BCCD"
    names = (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    out = []
    for n in names:
        tree = ET.parse(root / "Annotations" / f"{n}.xml")
        boxes, labels = [], []
        for obj in tree.findall("object"):
            c = obj.findtext("name").strip()
            bb = obj.find("bndbox")
            b = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                continue
            boxes.append(b)
            labels.append({"RBC": 0, "WBC": 1, "Platelets": 2}[c])
        out.append({"name": n, "path": root / "JPEGImages" / f"{n}.jpg", "boxes": np.array(boxes, np.float32).reshape(-1, 4), "labels": np.array(labels, np.int64)})  # fmt: skip
    return out


def blood_cell_type() -> dict:
    """BloodMNIST (Acevedo et al. 2020): 17,092 single peripheral-blood cell images, 8 classes."""

    def build() -> dict:
        z = np.load(DATASETS / "medmnist" / "bloodmnist_128.npz")
        return {
            k: {
                "x": fit_many(list(z[f"{k}_images"]), 224, "letterbox"),
                "y": z[f"{k}_labels"].ravel().astype(np.int64),
            }
            for k in ("train", "val", "test")
        }

    d = cached("blood_cell_type_224", build)
    d["provenance"] = (
        "BloodMNIST (MedMNIST v2, Yang J et al. Sci Data 2023;10:41; 128 px release) from Acevedo A et al. Data Brief "
        "2020;30:105474 (CellaVision DM96 single-cell images, Hospital Clinic of Barcelona, CC BY 4.0)."
    )
    d["split_note"] = (
        "BloodMNIST official train/val/test split (image-level random split by MedMNIST: cells of one individual can "
        "occur in several splits). All images come from one laboratory and analyser; accuracy on smears from other "
        "laboratories (e.g. BCCD-style 640x480 smear photographs) was not measured because no public type-labelled "
        "set from another laboratory was available."
    )
    return d


CHULA = {
    "SNE": "neutrophil",
    "BNE": "neutrophil",
    "Metamyelocyte": "immature_granulocyte",
    "Basophil": "basophil",
    "Eosinophil": "eosinophil",
    "Lymphocyte": "lymphocyte",
    "Monocyte": "monocyte",
}  # fmt: skip  (Myeloblast: no class)


def chula_wbc() -> dict:
    """Chula-WBC-8 (Clifton L et al. arXiv:2504.11438; Chulalongkorn University, Thailand; MIT licence): single white
    cells from another laboratory and microscope, used only as an external test."""

    def build() -> dict:
        root = DATASETS / "chula_wbc"
        rows = [
            r
            for r in csv.DictReader(open(root / "labels.csv"))
            if r["label"] in CHULA and (root / "images" / r["name"]).exists()
        ]
        return {"x": fit_many([root / "images" / r["name"] for r in rows], 224, "letterbox"),
                "y": np.array([BLOOD_CLASSES.index(CHULA[r["label"]]) for r in rows])}  # fmt: skip

    return cached("chula_wbc_224", build)


def blood_cell_type_multisite() -> dict:
    """v2: BloodMNIST (Barcelona) + 60 % of Chula-WBC (Bangkok) for training; held-out Chula and BloodMNIST tests."""
    base = blood_cell_type()
    ch = chula_wbc()
    rng = np.random.default_rng(2026)
    split = np.zeros(len(ch["y"]), np.int64)
    for c in np.unique(ch["y"]):  # stratified 60/20/20 by image (Chula-WBC has no patient identifiers)
        idx = rng.permutation(np.where(ch["y"] == c)[0])
        split[idx[int(0.6 * len(idx)) : int(0.8 * len(idx))]] = 1
        split[idx[int(0.8 * len(idx)) :]] = 2
    out = {k: {"x": np.concatenate([base[k]["x"], ch["x"][split == j]]), "y": np.concatenate([base[k]["y"], ch["y"][split == j]])}
           for j, k in enumerate(("train", "val"))}  # fmt: skip
    out["test"] = base["test"]
    out["external"] = {"chula_wbc_heldout": {"x": ch["x"][split == 2], "y": ch["y"][split == 2]}}
    out["provenance"] = (
        base["provenance"] + " Chula-WBC-8 (Clifton L et al. arXiv:2504.11438, MIT licence), images "
        "fetched from the authors' HuggingFace release LewisClifton/Chula-WBC-8."
    )
    out["split_note"] = (
        "BloodMNIST official split; Chula-WBC split 60/20/20 by image, stratified by class (no patient identifiers, so cells "
        "of one smear can occur in training and test). 'test' = BloodMNIST test; 'chula_wbc_heldout' = held-out Chula "
        "images. Myeloblasts (not a class) were excluded. A third laboratory (e.g. BCCD-style smear photographs) was not "
        "available with type labels, so accuracy there remains unmeasured."
    )
    return out


# ----------------------------------------------------------------------------------------------- blood smear detection


def blood_smear_detect() -> dict:
    """BCCD: 364 Giemsa/Wright blood smear images (640x480) with boxes for red cells, white cells and platelets."""
    tr, va, te = (bccd_annotations(s) for s in ("train", "val", "test"))
    return {
        "train": {"items": tr},
        "val": {"items": va},
        "test": {"items": te},
        "provenance": "BCCD Dataset (Shenggan/BCCD_Dataset on GitHub, MIT licence), VOC-format boxes.",
        "split_note": "Official BCCD ImageSets split (train 205 / val 87 / test 72 images). Images come from one "
        "laboratory; no patient identifiers are provided, so smears of one patient may occur in several splits.",
    }


# ----------------------------------------------------------------------------------------------- endoscopy: polyp


def polyp_segment() -> dict:
    """Kvasir-SEG: 1,000 colonoscopy polyp images with expert masks (Jha et al. 2020)."""
    import pyarrow.parquet as pq

    def load(split: str):
        rows = pq.read_table(DATASETS / "kvasir_seg" / f"{split}.parquet").to_pylist()
        imgs = [read_rgb(r["image"]["bytes"]) for r in rows]
        masks = [np.array(Image.open(io.BytesIO(r["annotation"]["bytes"])).convert("L")) > 127 for r in rows]
        return imgs, masks, [r["name"] for r in rows]

    def build() -> dict:
        ti, tm, tn = load("train")
        vi, vm, _ = load("validation")
        split = group_split(tn, fracs=(0.885, 0.115, 1e-9))  # 880 official train -> ~780 train / ~100 val
        x = fit_many(ti, 352, "letterbox")
        m = np.stack([fit_mask(k, 352, "letterbox") for k in tm])
        out = {
            "train": {"x": x[split == 0], "mask": m[split == 0]},
            "val": {"x": x[split == 1], "mask": m[split == 1]},
            "test": {
                "x": fit_many(vi, 352, "letterbox"),
                "mask": np.stack([fit_mask(k, 352, "letterbox") for k in vm]),
            },
        }
        return out

    d = cached("polyp_segment_352", build)
    d["provenance"] = (
        "Kvasir-SEG (Jha D et al. MMM 2020, Simula), HuggingFace mirror kowndinya23/Kvasir-SEG of the official release."
    )
    d["split_note"] = (
        "Official Kvasir-SEG split: the 120 official validation images are the TEST set; the 880 official training "
        "images were split ~780/100 for training and model selection. Kvasir-SEG has no patient identifiers, so frames "
        "of one patient may occur in training and test."
    )
    return d


# ----------------------------------------------------------------------------------------------- dermoscopy

SKIN_CLASSES = ["melanoma", "basal_cell_carcinoma", "actinic_keratosis", "melanocytic_nevus", "benign_keratosis", "dermatofibroma", "vascular_lesion"]  # fmt: skip
HAM_DX = {"mel": "melanoma", "bcc": "basal_cell_carcinoma", "akiec": "actinic_keratosis", "nv": "melanocytic_nevus", "bkl": "benign_keratosis", "df": "dermatofibroma", "vasc": "vascular_lesion"}  # fmt: skip


def _isic(split: str) -> tuple[list[bytes], list[str]]:
    import pyarrow.parquet as pq

    col = (
        pq.read_table(DATASETS / "isic2018" / f"{split}.parquet", columns=["filename"])
        .column("filename")
        .combine_chunks()
    )
    return col.field("bytes").to_pylist(), [p.rsplit(".", 1)[0] for p in col.field("path").to_pylist()]


def _ham_meta(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def skin_lesion() -> dict:
    """HAM10000 (= ISIC 2018 Task 3 training set) split by lesion; official ISIC 2018 Task 3 test set as test."""

    def build() -> dict:
        meta = _ham_meta(DATASETS / "ham10000" / "HAM10000_metadata.csv")
        imgs, ids = _isic("train")
        y = np.array([SKIN_CLASSES.index(HAM_DX[meta[i]["dx"]]) for i in ids])
        lesions = [meta[i]["lesion_id"] for i in ids]
        split = group_split(lesions, fracs=(0.85, 0.15, 1e-9))
        x = fit_many(imgs, 288, "letterbox")
        test_meta = _ham_meta(DATASETS / "ham10000" / "ISIC2018_Task3_Test_GroundTruth.csv")
        timgs, tids = _isic("test")
        return {
            "train": {"x": x[split == 0], "y": y[split == 0]},
            "val": {"x": x[split == 1], "y": y[split == 1]},
            "test": {"x": fit_many(timgs, 288, "letterbox"), "y": np.array([SKIN_CLASSES.index(HAM_DX[test_meta[i]["dx"]]) for i in tids])},
            "lesions_per_split": {"train": len(set(np.array(lesions)[split == 0])), "val": len(set(np.array(lesions)[split == 1]))},
        }  # fmt: skip

    d = cached("skin_lesion_288", build)
    d["provenance"] = (
        "HAM10000 (Tschandl P et al. Sci Data 2018;5:180161; Harvard Dataverse doi:10.7910/DVN/DBW86T, CC BY-NC 4.0) = "
        "ISIC 2018 Task 3 training images (HuggingFace mirror zs389/isic2018Task3Training, original 600x450 JPEGs, "
        "matched by ISIC id to the official metadata); official ISIC 2018 Task 3 test images (mirror zs389/"
        "isic2018Task3Test) with the official ground truth from Harvard Dataverse."
    )
    d["split_note"] = (
        f"Training/validation split by HAM10000 lesion id (85/15; no lesion in both): {d['lesions_per_split']}. Test = "
        "the official ISIC 2018 Task 3 test set (1,512 images, separate lesions), evaluated once."
    )
    return d


def skin_lesion_segment() -> dict:
    """HAM10000 lesion masks, split by lesion (validation lesions = those of the classifier's validation split)."""

    def build() -> dict:
        meta = _ham_meta(DATASETS / "ham10000" / "HAM10000_metadata.csv")
        imgs, ids = _isic("train")
        lesions = [meta[i]["lesion_id"] for i in ids]
        split = group_split(lesions, fracs=(0.75, 0.10, 0.15))
        mdir = DATASETS / "ham10000" / "masks" / "HAM10000_segmentations_lesion_tschandl"
        x = fit_many(imgs, 288, "letterbox")
        m = np.stack([fit_mask(np.array(Image.open(mdir / f"{i}_segmentation.png").convert("L")) > 127, 288, "letterbox") for i in ids])  # fmt: skip
        return {
            k: {"x": x[split == j], "mask": m[split == j]} for j, k in enumerate(("train", "val", "test"))
        }

    d = cached("skin_lesion_segment_288", build)
    d["provenance"] = (
        "HAM10000 lesion segmentation masks (Tschandl P et al., Harvard Dataverse doi:10.7910/DVN/DBW86T)."
    )
    d["split_note"] = "75/10/15 split by HAM10000 lesion id: no lesion contributes images to two splits."
    return d


# ----------------------------------------------------------------------------------------------- GI endoscopy

GI_CLASSES = ["normal_cecum", "normal_pylorus", "normal_z_line", "retroflex_rectum", "retroflex_stomach", "adequate_bowel_preparation", "inadequate_bowel_preparation", "esophagitis", "barretts", "polyp", "dyed_lifted_polyp", "dyed_resection_margin", "ulcerative_colitis"]  # fmt: skip
HYPERKVASIR = {
    "cecum": "normal_cecum",
    "pylorus": "normal_pylorus",
    "z-line": "normal_z_line",
    "retroflex-rectum": "retroflex_rectum",
    "retroflex-stomach": "retroflex_stomach",
    "bbps-2-3": "adequate_bowel_preparation",
    "bbps-0-1": "inadequate_bowel_preparation",
    "impacted-stool": "inadequate_bowel_preparation",
    "esophagitis-a": "esophagitis",
    "esophagitis-b-d": "esophagitis",
    "barretts": "barretts",
    "barretts-short-segment": "barretts",
    "polyps": "polyp",
    "dyed-lifted-polyps": "dyed_lifted_polyp",
    "dyed-resection-margins": "dyed_resection_margin",
}  # fmt: skip  (ulcerative-colitis-* -> ulcerative_colitis; hemorrhoids (6 images) and ileum (9) are excluded)


def gi_endoscopy() -> dict:
    """HyperKvasir labelled images (10,662 frames, 23 classes merged into 13)."""
    import zipfile

    def cls(folder: str) -> str | None:
        return "ulcerative_colitis" if folder.startswith("ulcerative-colitis") else HYPERKVASIR.get(folder)

    def build() -> dict:
        out = {}
        for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
            with zipfile.ZipFile(DATASETS / "hyperkvasir" / f"{split}.zip") as zf:
                names = [
                    n
                    for n in zf.namelist()
                    if n.lower().endswith((".jpg", ".jpeg", ".png")) and cls(n.split("/")[-2])
                ]
                imgs = [zf.read(n) for n in names]
            out[key] = {
                "x": fit_many(imgs, 288, "letterbox"),
                "y": np.array([GI_CLASSES.index(cls(n.split("/")[-2])) for n in names]),
            }
        return out

    d = cached("gi_endoscopy_288", build)
    d["provenance"] = (
        "HyperKvasir labelled images (Borgli H et al. Sci Data 2020;7:283, CC BY 4.0; Baerum Hospital, Norway), "
        "HuggingFace mirror sahilur/hyper-kvasir-labeled-images (train/valid/test folders of the original images)."
    )
    d["split_note"] = (
        "Train/validation/test split of the mirror (random by image). HyperKvasir has no patient or procedure "
        "identifiers, so frames from one procedure can occur in training and test: test accuracy may be optimistic. "
        "Haemorrhoids (6) and ileum (9) were excluded (too few images)."
    )
    return d


# ----------------------------------------------------------------------------------------------- lung / colon H&E

LC_CLASSES = ["lung_adenocarcinoma", "lung_squamous_cell_carcinoma", "lung_benign", "colon_adenocarcinoma", "colon_benign"]  # fmt: skip


def _augmentation_groups(x: np.ndarray, y: np.ndarray, originals_per_class: int) -> np.ndarray:
    """LC25000 holds 20 augmented copies (rotations up to 25 degrees, flips) of each original image and no mapping
    back. Group them by clustering ImageNet features averaged over the 8 flips/90-degree rotations (invariant to the
    flips, robust to small rotations) into the documented number of originals per class."""
    import timm
    import torch
    from sklearn.cluster import AgglomerativeClustering

    net = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0).cuda().eval()
    feats = []
    with torch.no_grad():
        for s in range(0, len(x), 128):
            t = sp.to_tensor(x[s : s + 128], (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).cuda()
            t = torch.nn.functional.interpolate(t, size=224, mode="bilinear", antialias=True)
            views = [torch.rot90(v, k, dims=(2, 3)) for v in (t, torch.flip(t, dims=[3])) for k in range(4)]
            with torch.autocast("cuda"):
                f = torch.stack([net(v).float() for v in views]).mean(0)
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    feats = np.concatenate(feats)
    groups = np.zeros(len(x), np.int64)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        lab = AgglomerativeClustering(
            n_clusters=originals_per_class, metric="cosine", linkage="average"
        ).fit_predict(feats[idx])
        groups[idx] = c * 10000 + lab
    return groups


def lung_colon_histology() -> dict:
    import pyarrow.parquet as pq

    def build() -> dict:
        imgs, ys = [], []
        for f in sorted((DATASETS / "lc25000").glob("train-*.parquet")):
            t = pq.read_table(f)
            col = t.column("image").combine_chunks()
            imgs += col.field("bytes").to_pylist()
            for organ, label in zip(
                t.column("organ").to_pylist(), t.column("label").to_pylist(), strict=True
            ):
                name = {(0, 1): "lung_adenocarcinoma", (0, 2): "lung_squamous_cell_carcinoma", (0, 0): "lung_benign",
                        (1, 1): "colon_adenocarcinoma", (1, 0): "colon_benign"}[(organ, label)]  # fmt: skip
                ys.append(LC_CLASSES.index(name))
        y = np.array(ys)
        groups = _augmentation_groups(fit_many(imgs, 224, "squash"), y, 250)
        sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
        split = group_split(groups.astype(str).tolist())
        # near-identical copies add little: keep <= 8 per group for training and <= 4 for validation/test (so test n is
        # not inflated by copies of one original)
        rng = np.random.default_rng(2026)
        keep = []
        for g in np.unique(groups):
            idx = rng.permutation(np.where(groups == g)[0])
            keep += list(idx[: 8 if split[idx[0]] == 0 else 4])
        keep = np.array(sorted(keep))
        out = _split_arrays(fit_many([imgs[i] for i in keep], 384, "squash"), y[keep], split[keep])
        out["group_sizes"] = {
            "min": int(sizes.min()),
            "median": float(np.median(sizes)),
            "max": int(sizes.max()),
            "n_groups": int(len(sizes)),
        }
        return out

    d = cached("lung_colon_histology_384", build)
    d["provenance"] = (
        "LC25000 (Borkowski AA et al. arXiv:1912.12142; 1,250 original H&E images of lung and colon tissue, James A. "
        "Haley Veterans' Hospital, augmented to 25,000), HuggingFace mirror 1aurent/LC25000."
    )
    d["split_note"] = (
        "70/15/15 split by recovered augmentation group: the 5,000 images of each class were clustered into 250 groups "
        f"(the dataset's 250 originals per class; group sizes {d['group_sizes']}, ideal 20), and whole groups were "
        "assigned to one split. Grouping is approximate: some augmented copies of one original may still fall into "
        "different groups, so test accuracy can be optimistic. All images come from one centre."
    )
    return d


# ----------------------------------------------------------------------------------------------- retinal OCT

OCT_CLASSES = ["cnv", "dme", "drusen", "normal"]
OCT_PER_CLASS = 6000  # training images per class drawn from the downloaded shards (balanced, memory-bounded)


def retinal_oct() -> dict:
    """Kermany 2018 OCT (Spectralis B-scans): CNV, DME, drusen, normal; official test set of 1,000 images."""
    import pyarrow.parquet as pq

    def load(files):
        imgs, ys, pats = [], [], []
        for f in files:
            t = pq.read_table(f)
            col = t.column("image").combine_chunks()
            imgs += col.field("bytes").to_pylist()
            ys += t.column("label").to_pylist()
            pats += [p.split("-")[1] for p in col.field("path").to_pylist()]
        return imgs, np.array(ys), np.array(pats)

    def build() -> dict:
        ti, ty, tp = load([DATASETS / "kermany_oct" / "test.parquet"])
        imgs, y, pats = load(sorted((DATASETS / "kermany_oct").glob("train-*.parquet")))
        keep = ~np.isin(pats, tp)  # no test patient contributes training/validation images
        rng = np.random.default_rng(2026)
        sel = np.concatenate(
            [rng.permutation(np.where(keep & (y == c))[0])[:OCT_PER_CLASS] for c in range(4)]
        )
        split = group_split(pats[sel].tolist(), fracs=(0.85, 0.15, 1e-9))
        x = fit_many([imgs[i] for i in sel], 256, "squash")
        return {
            "train": {"x": x[split == 0], "y": y[sel][split == 0]},
            "val": {"x": x[split == 1], "y": y[sel][split == 1]},
            "test": {"x": fit_many(ti, 256, "squash"), "y": ty},
            "excluded_test_patient_images": int((~keep).sum()),
        }

    d = cached("retinal_oct_256", build)
    d["provenance"] = (
        "Kermany DS et al. Cell 2018;172(5):1122-1131 (Mendeley Data rscbjbr9sj, CC BY 4.0), unmodified HuggingFace "
        "re-upload zacharielegault/Kermany2017-OCT; 8 of 16 class-sorted training shards downloaded."
    )
    d["split_note"] = (
        f"Test = the official test set (1,000 images, 250 per class). Training images of patients who also appear in the "
        f"test set were removed ({d['excluded_test_patient_images']} images); up to {OCT_PER_CLASS} images per class were "
        "drawn and split 85/15 by patient id for training and model selection."
    )
    return d


# ----------------------------------------------------------------------------------------------- breast ultrasound

US_CLASSES = ["normal", "benign", "malignant"]


def _busi() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    root = DATASETS / "busi_full" / "Dataset_BUSI_with_GT"
    imgs, masks, ys = [], [], []
    for k, c in enumerate(US_CLASSES):
        for f in sorted((root / c).glob("*.png")):
            if "_mask" in f.name:
                continue
            imgs.append(read_rgb(f))
            m = np.zeros(imgs[-1].shape[:2], bool)
            for mf in root.joinpath(c).glob(f"{f.stem}_mask*.png"):  # several lesions: one mask file each
                m |= np.array(Image.open(mf).convert("L")) > 127
            masks.append(m)
            ys.append(k)
    return imgs, masks, np.array(ys)


def _busi_split(y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(2026)
    split = np.zeros(len(y), np.int64)
    for c in np.unique(y):  # stratified 70/15/15
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx)
        split[idx[int(0.7 * n) : int(0.85 * n)]] = 1
        split[idx[int(0.85 * n) :]] = 2
    return split


BUSI_PROVENANCE = (
    "BUSI (Al-Dhabyani W et al. Data Brief 2020;28:104863, CC BY 4.0; Baheya Hospital, Cairo; 780 images of 600 women: "
    "133 normal, 437 benign, 210 malignant, with lesion masks), HuggingFace mirror gymprathap/Breast-Cancer-Ultrasound-"
    "Images-Dataset (original Dataset_BUSI_with_GT folders)."
)
BUSI_SPLIT = (
    "Stratified 70/15/15 random split by image. BUSI has no patient identifiers (600 women, 780 images), so images of "
    "one woman can occur in training and test; no external breast-ultrasound test set was available."
)


def breast_ultrasound() -> dict:
    def build() -> dict:
        imgs, _, y = _busi()
        return _split_arrays(fit_many(imgs, 288, "letterbox"), y, _busi_split(y))

    d = cached("breast_ultrasound_288", build)
    d["provenance"], d["split_note"] = BUSI_PROVENANCE, BUSI_SPLIT
    return d


def breast_ultrasound_segment() -> dict:
    def build() -> dict:
        imgs, masks, y = _busi()
        lesion = y > 0  # outlines are learnt on images with a mass
        split = _busi_split(y)
        x = fit_many([i for i, k in zip(imgs, lesion, strict=True) if k], 288, "letterbox")
        m = np.stack([fit_mask(mk, 288, "letterbox") for mk, k in zip(masks, lesion, strict=True) if k])
        sp_ = split[lesion]
        return {k: {"x": x[sp_ == j], "mask": m[sp_ == j]} for j, k in enumerate(("train", "val", "test"))}

    d = cached("breast_ultrasound_segment_288", build)
    d["provenance"], d["split_note"] = (
        BUSI_PROVENANCE,
        BUSI_SPLIT + " Same split as the classifier; masses only.",
    )
    return d


# ----------------------------------------------------------------------------------------------- breast H&E

BREAST_HISTO_CLASSES = ["adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma", "ductal_carcinoma", "lobular_carcinoma", "mucinous_carcinoma", "papillary_carcinoma"]  # fmt: skip


def breast_histology() -> dict:
    """BreakHis: 7,909 H&E images (700x460 px, 40x/100x/200x/400x) of breast tumours from 82 patients."""

    def build() -> dict:
        root = DATASETS / "breakhis" / "BreakHis"
        paths, ys, pats = [], [], []
        for k, c in enumerate(BREAST_HISTO_CLASSES):
            for f in sorted((root / c).glob("*.png")):
                paths.append(f)
                ys.append(k)
                pats.append(
                    f.name.split("_")[2].rsplit("-", 2)[0]
                )  # SOB_B_F-14-23060CD-400-002 -> F-14-23060CD
        split = group_split(pats)
        out = _split_arrays(fit_many(paths, 384, "squash"), np.array(ys), split)
        out["patients_per_split"] = {
            n: len(set(np.array(pats)[split == k])) for k, n in enumerate(("train", "val", "test"))
        }
        return out

    d = cached("breast_histology_384", build)
    d["provenance"] = (
        "BreakHis (Spanhol FA et al. IEEE TBME 2016;63(7):1455-62; P&D Laboratory, Brazil; 82 patients), HuggingFace "
        "mirror RohithNanda/BreakHis (original PNG files and names)."
    )
    d["split_note"] = (
        f"70/15/15 split by patient (from the file name): no patient contributes images to two splits. Patients per "
        f"split: {d['patients_per_split']}. With 82 patients and 8 types, several types have only 1-3 test patients: "
        "per-type estimates are imprecise."
    )
    return d


# ----------------------------------------------------------------------------------------------- chest radiograph regions

CXR_REGION_CLASSES = [
    "consolidation",
    "effusion",
    "atelectasis",
    "pneumothorax",
    "nodule_mass",
    "cardiomegaly",
]
CHESTXDET_MASKS = {"consolidation": ["consolidation"], "effusion": ["effusion"], "atelectasis": ["atelectasis"],
                   "pneumothorax": ["pneumothorax"], "nodule_mass": ["nodule", "mass"], "cardiomegaly": ["cardiomegaly"]}  # fmt: skip


def cxr_lesion_segment() -> dict:
    """ChestX-Det: 3,578 NIH radiographs with radiologist polygon outlines (13 classes; 6 used, nodule+mass merged)."""
    import pyarrow.parquet as pq

    def load(prefix: str):
        imgs, masks = [], []
        for f in sorted((DATASETS / "chestx_det" / "data").glob(f"{prefix}-*.parquet")):
            cols = ["image"] + [f"{m}_mask" for ms in CHESTXDET_MASKS.values() for m in ms]
            for r in pq.read_table(f, columns=cols).to_pylist():
                img = np.array(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"))
                imgs.append(sp.fit(sp.to_rgb8(img), 384, "letterbox")[0])
                ch = []
                for c in CXR_REGION_CLASSES:
                    m = np.zeros(img.shape, bool)
                    for name in CHESTXDET_MASKS[c]:
                        if r[f"{name}_mask"]:
                            m |= (
                                np.array(Image.open(io.BytesIO(r[f"{name}_mask"]["bytes"])).convert("L"))
                                > 127
                            )
                    ch.append(fit_mask(m, 384, "letterbox"))
                masks.append(np.stack(ch))
        return np.stack(imgs), np.stack(masks)

    def build() -> dict:
        x, m = load("train")
        rng = np.random.default_rng(2026)
        val = np.zeros(len(x), bool)
        val[rng.permutation(len(x))[: len(x) // 10]] = True
        tx, tm = load("test")
        return {
            "train": {"x": x[~val], "mask": m[~val]},
            "val": {"x": x[val], "mask": m[val]},
            "test": {"x": tx, "mask": tm},
        }

    d = cached("cxr_lesion_segment_384", build)
    d["provenance"] = (
        "ChestX-Det (Lian J et al. IEEE TMI 2021;40(8):2042-52; official release Deepwise-AILab/ChestX-Det-Dataset, "
        "Apache-2.0 annotations over NIH ChestX-ray14 images), HuggingFace mirror MedOtter/ChestX-Det."
    )
    d["split_note"] = (
        "Official ChestX-Det train (3,025) / test (553) split; 10% of the training images held out for model "
        "selection. No patient identifiers are distributed with ChestX-Det."
    )
    return d


# ----------------------------------------------------------------------------------------------- mammography lesions

MG_CLASSES = ["mass", "calcification"]
MG_SIZE = 768


def _readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()  # full decode: verify() misses truncated JPEG data
        return True
    except Exception:  # noqa: BLE001 - truncated or missing download
        return False


def cbis_train_patients() -> set[str]:
    """Patients with any image in the official CBIS-DDSM TRAINING list. CBIS-DDSM splits masses and calcifications
    separately, so 25 patients (39 test mammograms) also appear in the test list: independent test results exclude
    them (the model trained on their other images)."""
    rows = csv.DictReader(open(DATASETS / "cbis_ddsm_seg" / "dataset_info.csv"))
    return {r["patient_id"] for r in rows if r["split"] == "train"}


def mammography_cases() -> tuple[list[str], dict[str, dict]]:
    """CBIS-DDSM images (abnormalities merged per image) in cache order; an image is used only with ALL of its lesion
    masks (a missing mask would turn a lesion into background). The split is that of the image's first listed row."""
    root = DATASETS / "cbis_ddsm_seg"
    cases: dict[str, dict] = {}
    incomplete: set[str] = set()
    for r in csv.DictReader(open(root / "dataset_info.csv")):
        img, msk = root / r["image_path"], root / r["mask_path"]
        key = r["case_id"].rsplit("_", 1)[0]  # P_00005_RIGHT_MLO (abnormality ids share the image)
        if not (_readable(img) and _readable(msk)):
            incomplete.add(key)
            continue
        c = cases.setdefault(key, {"img": img, "split": r["split"], "patient": r["patient_id"], "masks": []})
        c["masks"].append((MG_CLASSES.index(r["abnormality_type"]), msk))
    return sorted(set(cases) - incomplete), cases


def mammography_lesions() -> dict:
    """CBIS-DDSM full-field mammograms with lesion outlines (mass, calcification cluster), merged per image."""

    def build() -> dict:
        keys, cases = mammography_cases()
        xs, ms = [], []
        for k in keys:
            c = cases[k]
            gray = np.array(Image.open(c["img"]).convert("L"))
            xs.append(sp.fit(sp.to_rgb8(gray), MG_SIZE, "letterbox")[0])
            ch = np.zeros((len(MG_CLASSES),) + gray.shape, bool)
            for ci, mp in c["masks"]:
                m = np.array(Image.open(mp).convert("L"))
                if m.shape == gray.shape:
                    ch[ci] |= m > 127
            ms.append(np.stack([fit_mask(c_, MG_SIZE, "letterbox") for c_ in ch]))
        x, m = np.stack(xs), np.stack(ms)
        split = np.array([cases[k]["split"] for k in keys])
        pats = np.array([cases[k]["patient"] for k in keys])
        train_pats = sorted(set(pats[split == "train"]))
        rng = np.random.default_rng(2026)
        val_pats = set(rng.choice(train_pats, size=max(1, len(train_pats) // 10), replace=False).tolist())
        is_val = (split == "train") & np.isin(pats, list(val_pats))
        is_tr = (split == "train") & ~is_val
        is_te = split == "test"
        return {"train": {"x": x[is_tr], "mask": m[is_tr]}, "val": {"x": x[is_val], "mask": m[is_val]},
                "test": {"x": x[is_te], "mask": m[is_te]},
                "counts": {"images": len(keys), "patients": len(set(pats)),
                           "train": int(is_tr.sum()), "val": int(is_val.sum()), "test": int(is_te.sum())}}  # fmt: skip

    d = cached(f"mammography_lesions_{MG_SIZE}", build)
    d["provenance"] = (
        "CBIS-DDSM (Lee RS et al. Sci Data 2017;4:170177; TCIA doi:10.7937/K9/TCIA.2016.7O02S9CY, CC BY 3.0), processed "
        "full-field JPEG mammograms with lesion masks from the HuggingFace release FLARE25-Agent-Xray/CBIS-DDSM-SEG; "
        f"images used: {d['counts']}."
    )
    d["split_note"] = (
        "Official CBIS-DDSM training / test split; 10% of training patients held out for model selection. The "
        "official mass and calcification splits overlap in 25 patients: independent test figures use only test images "
        "of patients without any training image (cbis_train_patients). Every CBIS-DDSM image contains at least one lesion: specificity on normal mammograms cannot be "
        "measured with this data (the false-region rate is measured outside the outlined lesions instead)."
    )
    return d


# ----------------------------------------------------------------------------------------------- PET (autoPET)

PET_DIR = DATASETS / "autopet3_lite"


def pet_split(patient: str) -> str:
    """Fixed patient-level split from a hash of the patient id (stable while more patients are downloaded):
    20 % test, 10 % validation, 70 % training."""
    import hashlib

    h = int(hashlib.sha1(patient.encode()).hexdigest(), 16) % 10
    return "test" if h < 2 else "val" if h == 2 else "train"


def pet_cases() -> list[dict]:
    """Downloaded FDG studies (one per patient) with their expert tumour mask: {patient, pet, mask, split}."""
    out = []
    for f in sorted((PET_DIR / "Images-PET").glob("fdg_*_0001.nii.gz")):
        mask = PET_DIR / "Masks" / f.name.replace("_0001.nii.gz", ".nii.gz")
        if mask.exists():
            pat = f.name.split("_")[1]
            out.append({"patient": pat, "pet": f, "mask": mask, "split": pet_split(pat)})
    return out


def load_pet_case(c: dict) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(PET SUV volume, tumour mask, spacing) on RAS axes, exactly as imaging.io decodes an uploaded NIfTI."""
    import nibabel as nib

    pet = nib.as_closest_canonical(nib.load(str(c["pet"])))
    mask = nib.as_closest_canonical(nib.load(str(c["mask"])))
    spacing = [float(v) for v in np.linalg.norm(pet.affine[:3, :3], axis=0)]
    return np.asarray(pet.dataobj, np.float32), np.asarray(mask.dataobj) > 0, spacing


def pet_lesions(max_neg: int = 72) -> dict:
    """2.5D axial slices of autoPET FDG PET with tumour masks: every slice containing tumour (up to 48 per patient)
    plus tumour-free slices of the body (up to ``max_neg``), so the model sees physiological uptake (brain, heart,
    kidneys, bladder) as negatives. v1 used 36 and drew ~18 false regions per scan; v2 uses 72."""
    from app.ai import pet_lesion as pl

    cases = pet_cases()

    def build() -> dict:
        rng = np.random.default_rng(2026)
        out = {k: {"x": [], "mask": []} for k in ("train", "val", "test")}
        for c in cases:
            vol, mask, spacing = load_pet_case(c)
            enc, g, _ = pl.normalise(vol, spacing)
            m = pl.to_grid(mask, g)
            pos = np.nonzero(m.any(axis=(0, 1)))[0]
            body = np.nonzero((enc > 40).mean(axis=(0, 1)) > 0.02)[0]
            neg = np.setdiff1d(body, pos)
            pos = rng.choice(pos, min(48, len(pos)), replace=False) if len(pos) else pos
            neg = rng.choice(neg, min(max_neg, len(neg)), replace=False) if len(neg) else neg
            ks = np.concatenate([pos, neg]).astype(int)
            out[c["split"]]["x"].append(pl.slice_stack(enc, ks))
            out[c["split"]]["mask"].append(m[:, :, ks].transpose(2, 0, 1))
        for k in out:
            out[k] = {
                "x": np.concatenate(out[k]["x"]),
                "mask": np.concatenate(out[k]["mask"]).astype(np.uint8),
            }
        out["counts"] = {k: sum(c["split"] == k for c in cases) for k in ("train", "val", "test")}
        return out

    d = cached(f"pet_lesions_{len(cases)}_neg{max_neg}", build)
    d["provenance"] = (
        "autoPET-III FDG PET/CT training data (Gatidis S et al. Sci Data 2022;9:601; TCIA FDG-PET-CT-Lesions, "
        "doi:10.7937/gkr0-xv29; CC BY-NC 4.0) via the unchanged HuggingFace re-packaging YongchengYAO/autoPET-III-Lite "
        f"(studies with at least one tumour voxel only), one FDG study per patient; PET only; patients: {d['counts']}."
    )
    d["split_note"] = (
        "Patient-level split fixed by a hash of the patient id (20 % test, 10 % validation, 70 % training); one study "
        "per patient, so no patient is in two splits. Slice-level figures here are for training only; the clinical "
        "evaluation is per scan in 3D (scripts/evaluate_pet_lesions.py). Every study contains tumour: false regions are "
        "measured outside the expert outlines, not on tumour-free patients."
    )
    return d


# ----------------------------------------------------------------------------------------------- task registry

TASKS: dict[str, Task] = {
    t.name: t
    for t in [
        Task(
            name="malaria_cell_v1",
            model_id="medvision-malaria-cell",
            version="1.0",
            kind="classify",
            description="Plasmodium-infected vs uninfected red blood cell (single segmented cell, Giemsa thin smear)",
            classes=MALARIA_CLASSES,
            prepare=malaria_cell,
            size=128,
            epochs=12,
            batch=128,
            augment="micro",
            tta=["hflip", "vflip"],
            negatives=["uninfected"],
        ),
        Task(
            name="blood_cell_type_v1",
            model_id="medvision-blood-cell-type",
            version="1.0",
            kind="classify",
            description="Peripheral blood cell type (8 classes) of a single cell or a detected white cell",
            classes=BLOOD_CLASSES,
            prepare=blood_cell_type,
            external={"chula_wbc_external": chula_wbc},
            size=224,
            epochs=15,
            batch=64,
            augment="micro",
            tta=["hflip", "vflip"],
            select="balanced_accuracy",
        ),
        Task(
            name="blood_smear_detect_v1",
            model_id="medvision-blood-smear-detect",
            version="1.0",
            kind="detect",
            description="Detection and counting of red cells, white cells and platelets on a blood smear field",
            classes=["red_cell", "white_cell", "platelet"],
            prepare=blood_smear_detect,
            backbone="fasterrcnn_resnet50_fpn_v2",
            epochs=24,
            batch=4,
            lr=0.01,
            arch={"min_size": 800, "max_size": 1333, "max_detections": 300},
            vram_mb=900,
        ),
        Task(
            name="polyp_segment_v1",
            model_id="medvision-polyp-segment",
            version="1.0",
            kind="segment",
            description="Colorectal polyp segmentation on a colonoscopy frame",
            classes=["polyp"],
            prepare=polyp_segment,
            backbone="convnext_tiny.fb_in22k_ft_in1k",
            size=352,
            epochs=40,
            batch=16,
            lr=3e-4,
            augment="endo",
            tta=["hflip"],
            min_region_fraction=0.003,
        ),
        Task(
            name="skin_lesion_v1",
            model_id="medvision-skin-lesion",
            version="1.0",
            kind="classify",
            description="Dermoscopic skin lesion type (7 HAM10000 / ISIC 2018 categories)",
            classes=SKIN_CLASSES,
            prepare=skin_lesion,
            size=288,
            epochs=25,
            batch=48,
            augment="derm",
            tta=["hflip", "vflip"],
            select="balanced_accuracy",
            negatives=["melanocytic_nevus", "benign_keratosis", "dermatofibroma", "vascular_lesion"],
        ),
        Task(
            name="skin_lesion_segment_v1",
            model_id="medvision-skin-lesion-segment",
            version="1.0",
            kind="segment",
            description="Dermoscopic skin lesion outline",
            classes=["lesion"],
            prepare=skin_lesion_segment,
            size=288,
            epochs=20,
            batch=24,
            augment="derm",
            tta=["hflip"],
            min_region_fraction=0.005,
        ),
        Task(
            name="gi_endoscopy_v1",
            model_id="medvision-gi-endoscopy",
            version="1.0",
            kind="classify",
            description="GI endoscopy frame: landmark, bowel preparation or finding (13 HyperKvasir classes)",
            classes=GI_CLASSES,
            prepare=gi_endoscopy,
            size=288,
            epochs=20,
            batch=48,
            augment="endo",
            tta=["hflip"],
            select="balanced_accuracy",
            negatives=[
                "normal_cecum",
                "normal_pylorus",
                "normal_z_line",
                "retroflex_rectum",
                "retroflex_stomach",
                "adequate_bowel_preparation",
            ],
        ),
        Task(
            name="lung_colon_histology_v1",
            model_id="medvision-lung-colon-histology",
            version="1.0",
            kind="classify",
            description="Lung / colon H&E tissue type (LC25000 classes)",
            classes=LC_CLASSES,
            prepare=lung_colon_histology,
            size=384,
            resize="squash",
            epochs=8,
            batch=32,
            augment="histo",
            tta=["hflip", "vflip"],
            negatives=["lung_benign", "colon_benign"],
        ),
        Task(
            name="retinal_oct_v1",
            model_id="medvision-retinal-oct",
            version="1.0",
            kind="classify",
            description="Retinal OCT B-scan: CNV, DME, drusen or normal",
            classes=OCT_CLASSES,
            prepare=retinal_oct,
            size=256,
            resize="squash",
            epochs=10,
            batch=64,
            augment="gray",
            tta=["hflip"],
            negatives=["normal"],
        ),
        Task(
            name="breast_ultrasound_v1",
            model_id="medvision-breast-ultrasound",
            version="1.0",
            kind="classify",
            description="Breast ultrasound: normal, benign mass or mass suspicious for malignancy",
            classes=US_CLASSES,
            prepare=breast_ultrasound,
            size=288,
            epochs=30,
            batch=32,
            lr=2e-4,
            augment="gray",
            tta=["hflip"],
            negatives=["normal"],
        ),
        Task(
            name="breast_ultrasound_segment_v1",
            model_id="medvision-breast-ultrasound-segment",
            version="1.0",
            kind="segment",
            description="Breast ultrasound mass outline",
            classes=["lesion"],
            prepare=breast_ultrasound_segment,
            size=288,
            epochs=40,
            batch=16,
            augment="gray",
            tta=["hflip"],
            min_region_fraction=0.003,
        ),
        Task(
            name="breast_histology_v1",
            model_id="medvision-breast-histology",
            version="1.0",
            kind="classify",
            description="Breast tumour histological type on an H&E field (BreakHis 8 types)",
            classes=BREAST_HISTO_CLASSES,
            prepare=breast_histology,
            size=384,
            resize="squash",
            epochs=20,
            batch=32,
            augment="histo",
            tta=["hflip", "vflip"],
            select="balanced_accuracy",
            negatives=["adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma"],
            # 8-type accuracy across patients was 44% (balanced 29%, macro AUROC 0.61): only benign vs malignant is reported
            groups={
                "benign": ["adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma"],
                "malignant": [
                    "ductal_carcinoma",
                    "lobular_carcinoma",
                    "mucinous_carcinoma",
                    "papillary_carcinoma",
                ],
            },  # fmt: skip
        ),
        Task(
            name="cxr_lesion_segment_v1",
            model_id="medvision-cxr-lesion-segment",
            version="1.0",
            kind="segment",
            description="Regions of chest radiograph findings (consolidation, effusion, atelectasis, pneumothorax, "
            "nodule/mass, cardiomegaly)",
            classes=CXR_REGION_CLASSES,
            prepare=cxr_lesion_segment,
            size=384,
            epochs=40,
            batch=12,
            augment="cxr",
            tta=[],
            min_region_fraction=0.002,
        ),
        Task(
            name="blood_cell_type_v2",
            model_id="medvision-blood-cell-type",
            version="2.0",
            kind="classify",
            description="Peripheral blood cell type (8 classes), trained on two laboratories",
            classes=BLOOD_CLASSES,
            prepare=blood_cell_type_multisite,
            size=224,
            epochs=15,
            batch=32,
            augment="micro",
            tta=["hflip", "vflip"],
            select="balanced_accuracy",
        ),
        Task(
            name="mammography_lesion_segment_v1",
            model_id="medvision-mammography-lesion",
            version="1.0",
            kind="segment",
            description="Mass and calcification-cluster outlines on a full-field mammogram",
            classes=MG_CLASSES,
            prepare=mammography_lesions,
            size=MG_SIZE,
            epochs=30,
            batch=6,
            lr=3e-4,
            augment="gray",
            tta=["hflip"],
            min_region_fraction=0.0005,
        ),
        Task(
            name="pet_lesion_segment_v2",
            model_id="medvision-pet-lesion",
            version="2.0",
            kind="segment",
            description="FDG-avid tumour outlines on whole-body PET (2.5D: each axial slice with its two neighbours)",
            classes=["lesion"],
            prepare=pet_lesions,
            backbone="resnet34.a1_in1k",
            size=256,
            resize="none",
            epochs=25,
            batch=24,
            lr=4e-4,
            augment="pet",
            tta=["hflip"],
            min_region_fraction=0.0,
        ),
    ]
}
