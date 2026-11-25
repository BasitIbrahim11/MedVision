"""Rendering of canonical images to display PNGs, plus overlay rasterisation.

Display convention (radiological): for RAS-canonical volumes, axial and coronal
slices show patient right on image left; axial top is anterior; coronal/sagittal
top is superior; sagittal left is anterior. Non-square pixels are resampled so the
displayed aspect ratio is physically correct, and every overlay/box returned by
this module is expressed in the same display pixel space.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

PLANES = ("axial", "coronal", "sagittal")
DISPLAY_MAX_2D = 2048  # large radiographs are downsampled for display (analysis uses full resolution)

WINDOW_PRESETS = {
    "CT": {
        "lung": (-600, 1500),
        "mediastinum": (40, 400),
        "bone": (400, 1800),
        "brain": (40, 80),
        "abdomen": (50, 350),
    },
}


@dataclass
class PlaneView:
    data: np.ndarray  # 2D (rows, cols) or RGB
    row_mm: float
    col_mm: float

    @property
    def display_shape(self) -> tuple[int, int]:
        rows, cols = self.data.shape[:2]
        if self.row_mm > 0 and self.col_mm > 0 and abs(self.row_mm - self.col_mm) > 1e-3:
            rows = max(1, round(rows * self.row_mm / self.col_mm))
        return rows, cols


def display_shape_2d(shape: tuple[int, ...] | list[int]) -> tuple[int, int]:
    h, w = int(shape[0]), int(shape[1])
    f = min(1.0, DISPLAY_MAX_2D / max(h, w))
    return max(1, round(h * f)), max(1, round(w * f))


def view_2d(img: np.ndarray) -> PlaneView:
    """PlaneView whose display_shape is capped at DISPLAY_MAX_2D."""
    h, w = img.shape[:2]
    dh, dw = display_shape_2d(img.shape)
    return _Fixed2D(img, 1.0, 1.0, (dh, dw)) if (dh, dw) != (h, w) else PlaneView(img, 1.0, 1.0)


class _Fixed2D(PlaneView):
    def __init__(self, data, row_mm, col_mm, shape):
        super().__init__(data, row_mm, col_mm)
        self._shape = shape

    @property
    def display_shape(self) -> tuple[int, int]:
        return self._shape


def n_slices(shape: list[int] | tuple[int, ...], plane: str) -> int:
    return {"axial": shape[2], "coronal": shape[1], "sagittal": shape[0]}[plane]


def plane_slice(vol: np.ndarray, spacing: list[float], plane: str, index: int) -> PlaneView:
    sx, sy, sz = spacing
    index = int(np.clip(index, 0, n_slices(vol.shape, plane) - 1))
    if plane == "axial":
        return PlaneView(vol[::-1, ::-1, index].T, sy, sx)
    if plane == "coronal":
        return PlaneView(vol[::-1, index, ::-1].T, sz, sx)
    if plane == "sagittal":
        return PlaneView(vol[index, ::-1, ::-1].T, sz, sy)
    raise ValueError(f"unknown plane {plane}")


def default_window(image: np.ndarray, modality: str, meta: dict | None = None) -> tuple[float, float]:
    meta = meta or {}
    if modality == "CT":
        return WINDOW_PRESETS["CT"]["lung"] if image.ndim == 3 else WINDOW_PRESETS["CT"]["mediastinum"]
    wc, ww = meta.get("WindowCenter"), meta.get("WindowWidth")
    if wc is not None and ww is not None:
        wc = wc[0] if isinstance(wc, list) else wc
        ww = ww[0] if isinstance(ww, list) else ww
        return float(wc), float(ww)
    sample = image[::4, ::4, ::4] if image.ndim == 3 else image
    nz = sample[sample > sample.min()] if modality == "MR" else sample
    if nz.size == 0:
        nz = sample
    if modality == "PT":  # uptake images: window from zero uptake to the near-maximum of tissue with tracer
        pos = sample[sample > 0]
        hi = float(np.percentile(pos, 99.5)) if pos.size else float(sample.max())
        return hi / 2, float(max(hi, 1e-6))
    lo, hi = np.percentile(nz, [0.5, 99.5])
    return float((lo + hi) / 2), float(max(hi - lo, 1e-6))


def apply_window(arr: np.ndarray, center: float, width: float) -> np.ndarray:
    lo = center - width / 2
    out = (arr.astype(np.float32) - lo) / max(width, 1e-6)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def _resize(arr: np.ndarray, shape: tuple[int, int], nearest: bool = False) -> np.ndarray:
    if arr.shape[:2] == shape:
        return arr
    img = Image.fromarray(arr)
    return np.asarray(img.resize((shape[1], shape[0]), Image.NEAREST if nearest else Image.BILINEAR))


def to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def render_view(view: PlaneView, center: float | None, width: float | None) -> bytes:
    if view.data.ndim == 3:  # RGB
        return to_png(_resize(view.data.astype(np.uint8), view.display_shape))
    return to_png(_resize(apply_window(view.data, center or 0.0, width or 1.0), view.display_shape))


def thumbnail(img2d: np.ndarray, center: float, width: float, size: int = 256) -> bytes:
    arr = img2d.astype(np.uint8) if img2d.ndim == 3 else apply_window(img2d, center, width)
    im = Image.fromarray(arr)
    im.thumbnail((size, size))
    return to_png(np.asarray(im))


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def mask_overlay(
    mask: np.ndarray, colors: dict[str, str], shape: tuple[int, int], style: str = "fill", alpha: int = 110
) -> bytes:
    """mask: 2D integer labels in plane orientation; returns RGBA PNG in display space."""
    mask = _resize(mask.astype(np.uint8), shape, nearest=True)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    for value, color in colors.items():
        region = mask == int(value)
        if not region.any():
            continue
        if style == "contour":
            region = region & ~ndimage.binary_erosion(region, iterations=max(1, shape[0] // 256))
        rgba[region, :3] = _hex(color)
        rgba[region, 3] = 255 if style == "contour" else alpha
    return to_png(rgba)


_TURBO = np.array(
    [
        [48, 18, 59],
        [70, 107, 227],
        [41, 187, 236],
        [49, 241, 152],
        [163, 253, 61],
        [237, 208, 58],
        [251, 128, 34],
        [208, 47, 5],
        [122, 4, 3],
    ],
    np.float32,
)


def heatmap_overlay(heat: np.ndarray, shape: tuple[int, int], floor: float = 0.2) -> bytes:
    """heat: 2D in [0, 1]. Values under ``floor`` are transparent."""
    heat = np.clip(_resize((heat * 255).astype(np.uint8), shape).astype(np.float32) / 255, 0, 1)
    pos = heat * (len(_TURBO) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_TURBO) - 1)
    frac = (pos - lo)[..., None]
    rgb = _TURBO[lo] * (1 - frac) + _TURBO[hi] * frac
    alpha = np.where(heat < floor, 0, 70 + 130 * (heat - floor) / (1 - floor))
    return to_png(np.dstack([rgb, alpha]).astype(np.uint8))


def box3d_to_display(
    box: list[float], shape: list[int], spacing: list[float], plane: str, index: int
) -> list[float] | None:
    """Project a voxel-space box [i0,j0,k0,i1,j1,k1] (edge coordinates) onto a display slice."""
    i0, j0, k0, i1, j1, k1 = box
    big_i, big_j, big_k = shape
    sx, sy, sz = spacing
    if plane == "axial":
        if not (k0 <= index + 0.5 and index + 0.5 <= k1):
            return None
        x0, x1, y0, y1, scale = big_i - i1, big_i - i0, big_j - j1, big_j - j0, 1.0
        row_scale = sy / sx
    elif plane == "coronal":
        if not (j0 <= index + 0.5 <= j1):
            return None
        x0, x1, y0, y1 = big_i - i1, big_i - i0, big_k - k1, big_k - k0
        row_scale = sz / sx
    else:
        if not (i0 <= index + 0.5 <= i1):
            return None
        x0, x1, y0, y1 = big_j - j1, big_j - j0, big_k - k1, big_k - k0
        row_scale = sz / sy
    scale = row_scale if abs(row_scale - 1) > 1e-3 else 1.0
    return [float(x0), float(y0 * scale), float(x1), float(y1 * scale)]
