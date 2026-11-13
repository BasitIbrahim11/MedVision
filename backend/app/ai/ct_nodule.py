"""Chest CT lung nodule detection - MONAI ``lung_nodule_ct_detection`` (3D RetinaNet, LUNA16).

Preprocessing reproduces the bundle exactly: RAS orientation, resampling to
0.703125 x 0.703125 x 1.25 mm, intensity window [-1024, 300] HU -> [0, 1].
Boxes are mapped back into the voxel space of the stored (RAS canonical) volume
through the affines, so overlays line up with the displayed image.
"""

from __future__ import annotations

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import ScaleIntensityRange, Spacing

from app.ai.bundles import bundle_dir, parser
from app.ai.manager import get_manager, track_inference

BUNDLE = "lung_nodule_ct_detection"
MODEL_ID = "monai-lung-nodule-retinanet"
PIXDIM = (0.703125, 0.703125, 1.25)
# Sliding-window patch. Evaluated on LUNA16 subset0 (data/evaluations/ct_nodule_luna16_subset0*.json):
#   bundle default (512, 512, 192): CPM 0.818, ~9 GB peak VRAM
#   reduced        (256, 256, 128): CPM 0.772, ~2 GB peak VRAM
# The full window is used whenever the GPU has room (the LLM is asked to yield first); the reduced window is
# the fallback on CUDA OOM or a busy card, and the window used is recorded with every result.
PATCH_FULL = (512, 512, 192)
PATCH_REDUCED = (256, 256, 128)
FULL_WINDOW_FREE_MB = 9800
DETECT_SCORE = 0.5  # displayed as "suspected"; see docs/EVALUATION.md for the operating point
CANDIDATE_SCORE = 0.3  # 0.3-0.5 displayed as low-confidence candidates


class _Detector:
    def __init__(self, device: str):
        p = parser(BUNDLE, device)
        self.detector = p.get_parsed_content("detector")
        state = torch.load(bundle_dir(BUNDLE) / "models" / "model.pt", map_location=device, weights_only=True)
        self.detector.network.load_state_dict(state)
        self.detector.set_target_keys(box_key="box", label_key="label")  # as in the bundle's detector_ops
        self.detector.set_box_selector_parameters(
            score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
        )
        self.detector.eval()
        self.device = device


def _load(device: str) -> _Detector:
    return _Detector(device)


def lung_volume_ml(vol: np.ndarray, spacing: list[float]) -> float:
    """Voxels in the aerated-lung HU range [-950, -500]: a gate that the CT covers the chest."""
    lung = (vol > -950) & (vol < -500)
    return float(lung.sum() * np.prod(spacing) / 1000.0)


def _run(det: _Detector, img: MetaTensor, device: str, patch: tuple[int, int, int]) -> dict:
    det.detector.set_sliding_window_inferer(
        roi_size=list(patch), overlap=0.25, sw_batch_size=1, mode="constant", device="cpu"
    )
    use_sw = img[0].numel() >= int(np.prod(patch))
    with torch.no_grad(), torch.autocast("cuda", enabled=device == "cuda"):
        return det.detector([img.as_tensor().to(device)], use_inferer=use_sw)[0]


def detect(
    vol: np.ndarray,
    affine: np.ndarray,
    force_cpu: bool = False,
    min_score: float = CANDIDATE_SCORE,
    patch: tuple[int, int, int] | None = None,
) -> tuple[list[dict], dict]:
    """vol: canonical RAS HU volume (I, J, K). Returns boxes in *its* voxel coordinates.
    ``patch`` forces a sliding window (evaluation); otherwise it is chosen from free VRAM."""
    mgr = get_manager()
    det, device, warns = mgr.get(MODEL_ID, _load, 2500, force_cpu=force_cpu)
    img = MetaTensor(torch.from_numpy(vol[None].astype(np.float32)), affine=torch.as_tensor(affine))
    img = Spacing(pixdim=PIXDIM, mode="bilinear")(img)
    img = ScaleIntensityRange(-1024.0, 300.0, 0.0, 1.0, clip=True)(img)
    res_affine = img.affine.numpy().astype(np.float64)
    if patch is None:
        patch = PATCH_FULL
        if device == "cuda" and torch.cuda.mem_get_info()[0] / 2**20 < FULL_WINDOW_FREE_MB:
            if not mgr.reclaim_from_llm(FULL_WINDOW_FREE_MB):
                patch = PATCH_REDUCED
    with track_inference(device) as stats:
        try:
            out = _run(det, img, device, patch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            patch = PATCH_REDUCED
            out = _run(det, img, device, patch)
    if patch == PATCH_REDUCED and device == "cuda":
        warns = [
            *warns,
            "GPU memory was limited: the reduced 256x256x128 sliding window was used "
            "(evaluated CPM 0.772 vs 0.818 for the full window).",
        ]
    stats.update(device=device, warnings=warns, patch=list(patch))
    if device == "cuda":
        torch.cuda.empty_cache()  # hand cached blocks back so the LLM process can use them
    boxes = out["box"].float().cpu().numpy()  # xyzxyz in resampled voxel coordinates
    scores = out["label_scores"].float().cpu().numpy()
    to_ours = np.linalg.inv(affine) @ res_affine
    results = []
    for box, score in zip(boxes, scores, strict=True):
        if score < min_score:
            continue
        corners = np.array(
            [[x, y, z, 1.0] for x in (box[0], box[3]) for y in (box[1], box[4]) for z in (box[2], box[5])]
        )
        mapped = (to_ours @ corners.T).T[:, :3]
        lo, hi = mapped.min(0), mapped.max(0)
        world_center = (res_affine @ np.array([*(box[:3] + box[3:]) / 2, 1.0]))[:3]
        extent_mm = (box[3:] - box[:3]) * np.array(PIXDIM)
        results.append(
            {
                "box": [float(v) for v in (*lo, *hi)],
                "score": float(score),
                "center_ras_mm": [float(v) for v in world_center],
                "extent_mm": [float(v) for v in extent_mm],
            }
        )
    results.sort(key=lambda r: -r["score"])
    stats["resampled_shape"] = list(img.shape[1:])
    return results, stats


def describe_location(center_ras: list[float], vol: np.ndarray, affine: np.ndarray) -> tuple[str, str]:
    """Side (relative to the body midline) and cranio-caudal third of the aerated lung.
    Heuristic: no lobar segmentation is performed."""
    lung = (vol > -950) & (vol < -500)
    idx = np.argwhere(lung[::2, ::2, ::2]) * 2
    if len(idx) < 100:
        return "", "insufficient lung voxels for localisation"
    world = (affine[:3, :3] @ idx.T).T + affine[:3, 3]
    body = vol > -500
    bidx = np.argwhere(body[::4, ::4, ::4]) * 4
    mid_x = (
        float(((affine[:3, :3] @ bidx.T).T + affine[:3, 3])[:, 0].mean())
        if len(bidx)
        else float(world[:, 0].mean())
    )
    side = "right" if center_ras[0] > mid_x else "left"  # RAS: +x points to patient right
    zmin, zmax = world[:, 2].min(), world[:, 2].max()
    frac = (center_ras[2] - zmin) / max(zmax - zmin, 1e-6)
    zone = "upper" if frac > 2 / 3 else "middle" if frac > 1 / 3 else "lower"
    return (
        f"{side} hemithorax, {zone} third of the aerated lung",
        "Heuristic: side from body-mask midline, zone from cranio-caudal lung extent (HU thresholds); "
        "not a lobar segmentation.",
    )
