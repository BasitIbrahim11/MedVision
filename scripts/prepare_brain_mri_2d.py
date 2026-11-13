"""Build the 2D brain-MRI slice cache used to train and evaluate the single-image brain tumour model.

Sources (all public):
* Figshare brain tumour dataset (Cheng et al. 2015, CC BY 4.0): 3064 contrast-enhanced T1 slices from 233
  patients with a radiologist-drawn tumour mask and the tumour type (meningioma, glioma, pituitary tumour).
* MSD Task01 BrainTumour (BraTS 2016/17 gliomas): 2D slices in axial, coronal and sagittal planes from all four
  sequences (FLAIR, T1, T1-Gd, T2) - slices through the tumour core (type: glioma) and tumour-free slices.
  They stop the model learning "contrast-enhanced T1 = tumour".
* IXI (CC BY-SA 3.0): normal adult brains, T1 and T2, slices in all three planes (no tumour).

Splits are by patient/subject (70 / 15 / 15, fixed seed). Images are stored as 256x256 uint8 after the same
intensity normalisation used at inference (``app.ai.mri_tumor_2d.normalise``); masks are tumour core.
Output: data/datasets/brain_mri_2d_cache.npz

Usage: cd scripts && PYTHONPATH=../backend:. ../backend/.venv/bin/python prepare_brain_mri_2d.py
"""

from __future__ import annotations

import json

import cv2
import h5py
import nibabel as nib
import numpy as np

from app.ai import mri_tumor_2d as mt
from eval_common import DATASETS

SEED = 2026
OUT = DATASETS / "brain_mri_2d_cache.npz"
FIG = DATASETS / "figshare_brain_tumor" / "mat"
MSD = DATASETS / "msd" / "Task01_BrainTumour"
IXI = DATASETS / "ixi"
TYPE = {1: 1, 2: 2, 3: 3}  # figshare label -> class (1 meningioma, 2 glioma, 3 pituitary); 0 = no tumour
MSD_SEQ = ["FLAIR", "T1", "T1-Gd", "T2"]


def square(img: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = img.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    out = np.zeros((s, s), img.dtype)
    out[top : top + h, left : left + w] = img
    if mask is None:
        return out, None
    m = np.zeros((s, s), bool)
    m[top : top + h, left : left + w] = mask
    return out, m


def finish(img: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    img, mask = square(img.astype(np.float32), mask)
    x = mt.normalise(img)
    m = (
        np.zeros(x.shape, bool)
        if mask is None
        else cv2.resize(mask.astype(np.uint8), (mt.SIZE, mt.SIZE), interpolation=cv2.INTER_NEAREST) > 0
    )
    return x, m


def split_ids(ids: list[str], rng: np.random.Generator) -> dict[str, str]:
    ids = sorted(set(ids))
    rng.shuffle(ids)
    n = len(ids)
    a, b = round(0.7 * n), round(0.85 * n)
    return {i: ("train" if k < a else "val" if k < b else "test") for k, i in enumerate(ids)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows: dict[str, list] = {
        k: [] for k in ("image", "mask", "cls", "source", "subject", "sequence", "plane")
    }

    def add(img, mask, cls, source, subject, sequence, plane):
        x, m = finish(img, mask)
        for k, v in zip(rows, (x, m, cls, source, subject, sequence, plane), strict=True):
            rows[k].append(v)

    # ---- figshare (all slices; plane is not recorded in the files)
    for i, f in enumerate(sorted(FIG.glob("*.mat"), key=lambda p: int(p.stem))):
        with h5py.File(f, "r") as h:
            c = h["cjdata"]
            img = np.array(c["image"]).T.astype(np.float32)
            mask = np.array(c["tumorMask"]).T > 0
            pid = "".join(chr(int(v)) for v in np.array(c["PID"]).ravel())
            add(
                img,
                mask,
                TYPE[int(np.array(c["label"]).ravel()[0])],
                "figshare",
                f"fig-{pid}",
                "T1-CE",
                "unknown",
            )
        if i % 500 == 0:
            print(f"figshare {i}", flush=True)

    # ---- MSD BraTS: 6 slices per subject (4 through tumour core, 2 tumour-free), random sequence and plane
    for i, f in enumerate(sorted((MSD / "imagesTr").glob("BRATS_*.nii.gz"))):
        if f.name.startswith("._"):
            continue
        vol = np.asarray(nib.load(f).dataobj, dtype=np.float32)  # (240, 240, 155, 4)
        lab = np.asarray(nib.load(MSD / "labelsTr" / f.name).dataobj)
        tc = (lab == 2) | (lab == 3)
        brain = vol[..., 0] > 0
        for want_tumour, n in ((True, 4), (False, 2)):
            for _ in range(n):
                plane = rng.choice(["axial", "coronal", "sagittal"])
                ax = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
                area_t = tc.sum(axis=tuple(a for a in range(3) if a != ax))
                area_b = brain.sum(axis=tuple(a for a in range(3) if a != ax))
                wt = (lab > 0).sum(axis=tuple(a for a in range(3) if a != ax))
                if want_tumour:
                    cand = np.where(area_t > 150)[0]
                else:
                    cand = np.where((wt == 0) & (area_b > 0.5 * area_b.max()))[0]
                if not len(cand):
                    continue
                k = int(rng.choice(cand))
                seq = int(rng.integers(4))
                take = lambda a: np.rot90(np.take(a, k, axis=ax))  # noqa: E731,B023
                add(
                    take(vol[..., seq]),
                    take(tc) if want_tumour else None,
                    2 if want_tumour else 0,
                    "brats",
                    f"brats-{f.name[:-7]}",
                    MSD_SEQ[seq],
                    str(plane),
                )
        if i % 50 == 0:
            print(f"brats {i}", flush=True)

    # ---- IXI normals: 8 slices per subject across planes, central part of the head
    for seq in ("T1", "T2"):
        for i, f in enumerate(sorted((IXI / seq).glob("IXI*.nii.gz"))):
            try:
                img = nib.as_closest_canonical(nib.load(f))
                vol = np.asarray(img.dataobj, dtype=np.float32)
            except Exception as exc:  # partially downloaded last file of the stream
                print(f"skip {f.name}: {exc}")
                continue
            sid = "ixi-" + f.name.split("-")[0]
            head = vol > np.percentile(vol, 60)
            for _ in range(8):
                plane = rng.choice(["axial", "coronal", "sagittal"])
                ax = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
                area = head.sum(axis=tuple(a for a in range(3) if a != ax))
                cand = np.where(area > 0.6 * area.max())[0]
                k = int(rng.choice(cand))
                add(np.rot90(np.take(vol, k, axis=ax)), None, 0, "ixi", sid, seq, str(plane))
            if i % 50 == 0:
                print(f"ixi {seq} {i}", flush=True)

    subjects = np.array(rows["subject"])
    split = np.empty(len(subjects), dtype="<U5")
    for src in ("figshare", "brats", "ixi"):
        sel = np.array(rows["source"]) == src
        assign = split_ids(list(subjects[sel]), rng)
        split[sel] = [assign[s] for s in subjects[sel]]
    np.savez_compressed(
        OUT,
        image=np.stack(rows["image"]),
        mask=np.packbits(np.stack(rows["mask"]), axis=-1),
        cls=np.array(rows["cls"], np.int8),
        source=np.array(rows["source"]),
        subject=subjects,
        sequence=np.array(rows["sequence"]),
        plane=np.array(rows["plane"]),
        split=split,
    )
    summary = {
        f"{src}/{sp}": int(((np.array(rows["source"]) == src) & (split == sp)).sum())
        for src in ("figshare", "brats", "ixi")
        for sp in ("train", "val", "test")
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
