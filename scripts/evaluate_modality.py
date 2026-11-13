"""Evaluate BiomedCLIP zero-shot modality recognition with MedVision's prompts.

Test images (all public; up to 200 per modality, fixed seed):
  CXR    Montgomery County set (full-resolution PNG) + PneumoniaMNIST test
  CT     LUNA16 subset0 axial slices (soft-tissue window) + OrganAMNIST test (abdominal CT)
  MR     MSD Task01 BrainTumour FLAIR axial slices
  US     BreastMNIST test (breast ultrasound)
  FUNDUS RetinaMNIST test        DERM  DermaMNIST test       MICRO  BloodMNIST test
  PATH   PathMNIST test (64 px)  OCT   OCTMNIST test (64 px)  MG    breast-density bundle samples

Reports top-1 accuracy, the 'agrees' rule the app uses (declared modality within the top-2,
with CXR/XR and PATH/MICRO treated as compatible), and how often a modality would be
wrongly accepted as CXR or CT (the two modalities with the most consequential models).
"""

from __future__ import annotations

import glob

import nibabel as nib
import numpy as np
from PIL import Image

from app.ai import modality
from app.core.config import get_settings
from app.imaging import render
from eval_common import DATASETS, write_result
from evaluate_ct_nodules import load_mhd

N = 200
rng = np.random.default_rng(0)


def medmnist(name: str, n: int = N) -> list[np.ndarray]:
    path = DATASETS / "medmnist" / f"{name}.npz"
    if not path.exists():
        return []
    x = np.load(path)["test_images"]
    return list(x[rng.choice(len(x), size=min(n, len(x)), replace=False)])


def sources() -> dict[str, list[np.ndarray]]:
    data: dict[str, list[np.ndarray]] = {}
    mont = sorted((DATASETS / "montgomery" / "MontgomerySet" / "CXR_png").glob("*.png"))[:100]
    data["CXR"] = [np.asarray(Image.open(p)) for p in mont] + medmnist("pneumoniamnist_224", 100)
    ct = []
    for p in sorted((DATASETS / "luna16" / "subset0").glob("*.mhd"))[:25]:
        vol, aff = load_mhd(p)
        for frac in (0.35, 0.5, 0.65, 0.8):
            view = render.plane_slice(vol, [1, 1, 1], "axial", int(vol.shape[2] * frac))
            ct.append(render.apply_window(view.data, 40, 400))
    data["CT"] = ct + medmnist("organamnist_128", 100)
    mr = []
    for p in sorted(glob.glob(str(DATASETS / "msd" / "Task01_BrainTumour" / "imagesTr" / "BRATS_*.nii.gz")))[
        :50
    ]:
        vol = np.asarray(nib.load(p).dataobj)[..., 0]  # MSD channel 0 = FLAIR
        for frac in (0.4, 0.55, 0.7, 0.85):
            mr.append(vol[:, :, int(vol.shape[2] * frac)].T[::-1])
    data["MR"] = mr
    data["US"] = medmnist("breastmnist_224")
    data["FUNDUS"] = medmnist("retinamnist_224")
    data["DERM"] = medmnist("dermamnist_128")
    data["MICRO"] = medmnist("bloodmnist_128")
    data["PATH"] = medmnist("pathmnist_64")
    data["OCT"] = medmnist("octmnist_64")
    mg = get_settings().model_dir / "monai" / "breast_density_classification" / "sample_data"
    data["MG"] = [np.asarray(Image.open(p).convert("L")) for p in sorted(mg.glob("*/*"))]
    return {k: v for k, v in data.items() if v}


THRESHOLDS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def accepts(declared: str, ranking, min_prob: float) -> bool:
    ok = modality.COMPATIBLE.get(declared, {declared})
    return ranking[0][0] in ok or any(c in ok and p >= min_prob for c, p in ranking[:2])


def main() -> None:
    per, confusion, all_rankings = {}, {}, {}
    for code, imgs in sources().items():
        preds, agree, as_cxr, as_ct = [], 0, 0, 0
        for start in range(0, len(imgs), 32):
            batch = [
                modality.to_rgb8(i.astype(np.float32) if i.ndim == 2 else i) for i in imgs[start : start + 32]
            ]
            rankings, _ = modality.classify(batch)
            all_rankings.setdefault(code, []).extend(rankings)
            for r in rankings:
                preds.append(r[0][0])
                agree += modality.agrees(code, r)
                as_cxr += code not in ("CXR", "XR") and modality.agrees("CXR", r)
                as_ct += code != "CT" and modality.agrees("CT", r)
        n = len(preds)
        per[code] = {
            "n": n,
            "top1_accuracy": round(sum(p == code for p in preds) / n, 4),
            "agreement_rule_pass_rate": round(agree / n, 4),
            "wrongly_accepted_as_CXR": round(as_cxr / n, 4) if code not in ("CXR", "XR") else None,
            "wrongly_accepted_as_CT": round(as_ct / n, 4) if code != "CT" else None,
        }
        confusion[code] = {p: preds.count(p) for p in sorted(set(preds))}
        print(code, per[code], confusion[code], flush=True)
    total = sum(v["n"] for v in per.values())
    # acceptance-rule sweep: true acceptance of the correct declaration vs false acceptance as CXR / CT
    sweep = {}
    for t in THRESHOLDS:
        true_acc = {
            c: round(float(np.mean([accepts(c, r, t) for r in rs])), 4) for c, rs in all_rankings.items()
        }
        false_cxr = [
            accepts("CXR", r, t) for c, rs in all_rankings.items() if c not in ("CXR", "XR") for r in rs
        ]
        false_ct = [accepts("CT", r, t) for c, rs in all_rankings.items() if c != "CT" for r in rs]
        sweep[str(t)] = {
            "true_acceptance": true_acc,
            "false_acceptance_as_CXR": round(float(np.mean(false_cxr)), 4),
            "false_acceptance_as_CT": round(float(np.mean(false_ct)), 4),
        }
        print("min_prob", t, sweep[str(t)], flush=True)
    write_result(
        "modality_biomedclip.json",
        {
            "model_id": "biomedclip-modality",
            "task": "Zero-shot modality recognition (14 prompt classes)",
            "dataset": "Public images from Montgomery, LUNA16, MSD BrainTumour, MedMNIST v2 and bundle samples",
            "independent_of_training_data": False,
            "n": total,
            "metrics": {
                "macro_top1_accuracy": round(float(np.mean([v["top1_accuracy"] for v in per.values()])), 4),
                "macro_agreement_rule_pass_rate": round(
                    float(np.mean([v["agreement_rule_pass_rate"] for v in per.values()])), 4
                ),
                **{f"top1_{k}": v["top1_accuracy"] for k, v in per.items()},
            },
            "notes": [
                "BiomedCLIP was trained on PubMed Central figures; some public datasets' images may appear in "
                "publications, so this is not guaranteed to be held-out data.",
                "MedMNIST images are low resolution (64-224 px); MR slices are from the BraTS-derived MSD set only.",
                "In the app the CLIP result only validates the declared/DICOM modality; it never selects a model.",
            ],
            "acceptance_rule_sweep": sweep,
            "deployed_min_prob_for_second_rank": modality.SECOND_RANK_MIN_PROB,
            "per_modality": per,
            "confusion": confusion,
        },
    )


if __name__ == "__main__":
    main()
