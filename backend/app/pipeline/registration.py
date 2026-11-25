"""Image registration with SimpleITK (Mattes mutual information).

* 2D radiographs: affine, multi-resolution, on images resampled to <= 512 px.
* 3D volumes: rigid (Euler3D) on downsampled volumes; used to map positions
  (nodule centres, slice correspondence) between studies, not to warp anatomy.
Quality is reported as normalised cross-correlation (NCC) before/after.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def _ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        a, b = a[mask], b[mask]
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


def as_gray_2d(img: np.ndarray) -> np.ndarray:
    """A single 2D grayscale plane from a stored 2D image: H x W, H x W x 1 or colour H x W x 3/4 (RGB(A) photographs
    and screenshots of radiographs). Anything else (a volume) is rejected instead of being misread as colour."""
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[-1] == 1:
        return img[..., 0]
    if img.ndim == 3 and img.shape[-1] in (3, 4):
        return img[..., :3].mean(-1)
    raise ValueError(
        f"2D registration needs a 2D image (H x W or H x W x RGB); got an array of shape {img.shape}"
    )


def _norm(img: np.ndarray) -> np.ndarray:
    g = as_gray_2d(img).astype(np.float32)
    lo, hi = np.percentile(g, [1, 99])
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def register_2d(fixed: np.ndarray, moving: np.ndarray) -> dict:
    """Returns aligned moving image (in fixed grid), |difference| map and quality metrics."""
    f, m = _norm(fixed), _norm(moving)
    scale = 512 / max(f.shape)
    fs = sitk.GetImageFromArray(f)
    ms = sitk.GetImageFromArray(m)
    # put both on a common physical frame where 1 unit == one fixed pixel
    ms.SetSpacing((f.shape[1] / m.shape[1], f.shape[0] / m.shape[0]))
    small = [max(1, int(round(1 / scale)))] * 2
    f_small = sitk.Shrink(fs, small) if scale < 1 else fs
    m_small = sitk.Shrink(ms, small) if scale < 1 else ms
    init = sitk.CenteredTransformInitializer(
        f_small, m_small, sitk.AffineTransform(2), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, seed=7)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(init, inPlace=False)
    tx = reg.Execute(f_small, m_small)
    aligned = sitk.GetArrayFromImage(sitk.Resample(ms, fs, tx, sitk.sitkLinear, 0.0)).astype(np.float32)
    identity = sitk.GetArrayFromImage(sitk.Resample(ms, fs, sitk.Transform(), sitk.sitkLinear, 0.0))
    valid = aligned > 0
    before, after = _ncc(f, identity), _ncc(f, aligned, valid)
    diff = np.abs(f - aligned) * valid
    hi = np.percentile(diff[valid], 99) if valid.any() else 1.0
    return {
        "aligned": aligned,
        "difference": np.clip(diff / max(hi, 1e-6), 0, 1),
        "metrics": {
            "method": "SimpleITK affine, Mattes MI, 3-level pyramid",
            "ncc_before": round(before, 3),
            "ncc_after": round(after, 3),
            "final_metric": round(reg.GetMetricValue(), 4),
            "iterations": reg.GetOptimizerIteration(),
            "success": after >= 0.5 and after >= before - 0.02,
        },
    }


def to_sitk(vol: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """Canonical RAS (I,J,K) array + RAS affine -> SimpleITK image in LPS physical space."""
    if vol.ndim != 3 or affine.shape != (4, 4):
        # a single 2D image (e.g. one MRI slice) cannot be rigidly registered in 3D: callers route 2D studies to
        # register_2d; this guard turns a wrong route into a clear error instead of numpy's "axes don't match array"
        raise ValueError(
            f"3D registration needs a volume with a 4x4 affine; got an array of shape {vol.shape}"
        )
    img = sitk.GetImageFromArray(np.ascontiguousarray(vol.transpose(2, 1, 0)).astype(np.float32))
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    img.SetSpacing(tuple(float(s) for s in spacing))
    img.SetDirection(tuple((lps[:3, :3] / spacing).flatten().tolist()))
    img.SetOrigin(tuple(float(v) for v in lps[:3, 3]))
    return img


def register_rigid_3d(
    fixed: np.ndarray,
    fixed_aff: np.ndarray,
    moving: np.ndarray,
    moving_aff: np.ndarray,
    clip: tuple[float, float] | None = None,
) -> dict:
    f = fixed.astype(np.float32)
    m = moving.astype(np.float32)
    if clip:
        f, m = np.clip(f, *clip), np.clip(m, *clip)
    fs, ms = to_sitk(f, fixed_aff), to_sitk(m, moving_aff)
    init = sitk.CenteredTransformInitializer(
        fs, ms, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.02, seed=7)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=150)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([8, 4, 2])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(init, inPlace=False)
    tx = reg.Execute(fs, ms)
    small = sitk.Shrink(fs, [4, 4, 2])
    warped = sitk.Resample(ms, small, tx, sitk.sitkLinear, float(m.min()))
    ident = sitk.Resample(ms, small, sitk.Transform(), sitk.sitkLinear, float(m.min()))
    fa = sitk.GetArrayFromImage(small)
    before, after = _ncc(fa, sitk.GetArrayFromImage(ident)), _ncc(fa, sitk.GetArrayFromImage(warped))
    composite = sitk.CompositeTransform(tx) if not isinstance(tx, sitk.CompositeTransform) else tx
    params = composite.GetNthTransform(0).GetParameters() if composite.GetNumberOfTransforms() else ()
    return {
        "transform": tx,
        "metrics": {
            "method": "SimpleITK rigid (Euler3D), Mattes MI, 3-level pyramid",
            "ncc_before": round(before, 3),
            "ncc_after": round(after, 3),
            "final_metric": round(reg.GetMetricValue(), 4),
            "rotation_deg": [round(float(np.degrees(p)), 2) for p in params[:3]],
            "translation_mm": [round(float(p), 1) for p in params[3:6]],
            "success": after >= 0.5 and after >= before - 0.02,
        },
    }


def map_point(tx: sitk.Transform, ras_point: list[float]) -> list[float]:
    """Map a point from the *moving* (prior) RAS space into the fixed (current) RAS space."""
    lps = (-ras_point[0], -ras_point[1], ras_point[2])
    fixed_lps = tx.GetInverse().TransformPoint(lps)
    return [-fixed_lps[0], -fixed_lps[1], fixed_lps[2]]


def slice_correspondence(tx: sitk.Transform, fixed_shape, fixed_aff, moving_shape, moving_aff) -> list[int]:
    """For every axial slice of the fixed (current) volume, the matching moving (prior) slice index."""
    inv_m = np.linalg.inv(moving_aff)
    ci, cj = fixed_shape[0] / 2, fixed_shape[1] / 2
    out = []
    for k in range(fixed_shape[2]):
        ras = (fixed_aff @ np.array([ci, cj, k, 1.0]))[:3]
        lps = (-ras[0], -ras[1], ras[2])
        mov = tx.TransformPoint(lps)
        vox = inv_m @ np.array([-mov[0], -mov[1], mov[2], 1.0])
        out.append(int(np.clip(round(vox[2]), 0, moving_shape[2] - 1)))
    return out
