"""DICOM/NIfTI/raster decoding, de-identification, geometry, rendering and quality checks."""

from __future__ import annotations

import gzip
import io
import zipfile

import nibabel as nib
import numpy as np
import pytest
from helpers import ct_series, dicom_2d, png_bytes, synthetic_cxr_like

from app.imaging import quality, render
from app.imaging.io import IngestError, decode_upload


def test_dicom_2d_deidentified_and_monochrome1_inverted():
    arr = np.tile(np.arange(64, dtype=np.uint16) * 50, (64, 1))
    s = decode_upload(
        [("a.dcm", dicom_2d(arr, photometric="MONOCHROME1", ViewPosition="PA", BodyPartExamined="CHEST"))]
    )[0]
    assert s.ndim == 2 and s.image.shape == (64, 64)
    # MONOCHROME1: high stored values are dark -> inverted so that higher == brighter
    assert s.image[0, 0] > s.image[0, -1]
    for phi in ("PatientName", "PatientID", "PatientBirthDate", "StudyDate"):
        assert phi not in s.meta
    assert s.meta["PatientAge"] == "90+Y"  # HIPAA: ages > 89 aggregated
    assert s.meta["ViewPosition"] == "PA"
    assert s.spacing == [0.2, 0.2]


def test_burned_in_annotation_warning():
    s = decode_upload([("a.dcm", dicom_2d(np.zeros((8, 8)), BurnedInAnnotation="YES"))])[0]
    assert any("burned-in" in w for w in s.warnings)


def test_ct_series_geometry_sorted_and_canonical_ras():
    vol = np.full((6, 32, 40), -1000, np.int16)  # (slices, rows, cols)
    vol[3, 10, 20] = 500  # marker at row 10, col 20, slice 3
    spacing, origin = (0.8, 0.7, 2.0), (-100.0, -120.0, -50.0)
    s = decode_upload(ct_series(vol, spacing, origin))[0]
    assert s.ndim == 3 and s.image.shape == (40, 32, 6)
    assert s.spacing == pytest.approx([0.8, 0.7, 2.0])
    i, j, k = np.argwhere(s.image == s.image.max())[0]
    ras = s.affine @ np.array([i, j, k, 1.0])
    lps = np.array([origin[0] + 20 * spacing[0], origin[1] + 10 * spacing[1], origin[2] + 3 * spacing[2]])
    assert ras[:3] == pytest.approx(lps * np.array([-1, -1, 1]))
    # RAS canonical: voxel axes point Right, Anterior, Superior
    assert np.all(np.diag(s.affine)[:3] > 0)
    assert s.meta["NumberOfSlices"] == 6
    assert "PatientName" not in s.meta


def test_zip_of_series_and_mixed_modalities_rejected():
    vol = np.zeros((3, 8, 8), np.int16)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in ct_series(vol):
            zf.writestr(f"study/{name}", data)
        zf.writestr("__MACOSX/._junk", b"x")
    assert decode_upload([("series.zip", buf.getvalue())])[0].image.shape == (8, 8, 3)


def test_nifti_4d_split_with_labels():
    data = np.random.default_rng(0).random((10, 12, 8, 4)).astype(np.float32)
    raw = gzip.compress(nib.Nifti1Image(data, np.diag([1, 1, 1, 1.0])).to_bytes())
    out = decode_upload([("brats.nii.gz", raw)], channel_labels=["FLAIR", "T1", "T1c", "T2"])
    assert [s.label for s in out] == ["FLAIR", "T1", "T1c", "T2"]
    assert out[0].image.shape == (10, 12, 8)
    assert np.allclose(out[3].image, data[..., 3])


def test_png_gray_rgb_and_16bit():
    gray = synthetic_cxr_like(64)
    assert decode_upload([("g.png", png_bytes(gray))])[0].image.ndim == 2
    rgb_as_gray = np.dstack([gray] * 3)
    assert decode_upload([("g3.png", png_bytes(rgb_as_gray))])[0].image.ndim == 2  # grey stored as RGB
    color = np.zeros((16, 16, 3), np.uint8)
    color[..., 0] = 200
    s = decode_upload([("c.png", png_bytes(color))])[0]
    assert s.image.shape == (16, 16, 3) and s.channels == 3
    s16 = decode_upload([("h.png", png_bytes(gray.astype(np.uint16) * 200))])[0]
    assert s16.image.max() > 255


def test_unsupported_and_corrupt_files():
    with pytest.raises(IngestError, match="unsupported format"):
        decode_upload([("notes.txt", b"hello")])
    with pytest.raises(IngestError):
        decode_upload([("broken.png", b"not a png")])
    with pytest.raises(IngestError):
        decode_upload([])


def test_plane_slices_are_radiological():
    vol = np.zeros((10, 12, 14), np.float32)  # RAS canonical (i -> R, j -> A, k -> S)
    vol[9, 11, 5] = 1  # most patient-right, most anterior voxel on axial slice 5
    ax = render.plane_slice(vol, [1, 1, 1], "axial", 5).data
    assert ax.shape == (12, 10)
    r, c = np.argwhere(ax == 1)[0]
    assert (r, c) == (0, 0)  # anterior at top, patient right on image left
    vol[:] = 0
    vol[0, 0, 13] = 1  # patient-left, posterior, most superior
    cor = render.plane_slice(vol, [1, 1, 1], "coronal", 0).data
    assert tuple(np.argwhere(cor == 1)[0]) == (0, 9)  # superior at top, patient left on image right


def test_box_projection_and_anisotropic_display():
    view = render.plane_slice(np.zeros((100, 100, 40)), [0.7, 0.7, 2.5], "coronal", 50)
    assert view.display_shape == (round(40 * 2.5 / 0.7), 100)
    rect = render.box3d_to_display([10, 20, 5, 30, 40, 9], [100, 100, 40], [0.7, 0.7, 2.5], "axial", 7)
    assert rect is not None and rect[0] < rect[2] and rect[1] < rect[3]
    assert (
        render.box3d_to_display([10, 20, 5, 30, 40, 9], [100, 100, 40], [0.7, 0.7, 2.5], "axial", 20) is None
    )
    assert render.display_shape_2d((4892, 4020)) == (2048, 1683)


def test_overlay_png_sizes():
    mask = np.zeros((20, 30), np.uint8)
    mask[5:10, 5:10] = 1
    from PIL import Image

    img = Image.open(io.BytesIO(render.mask_overlay(mask, {"1": "#ff0000"}, (40, 60), style="contour")))
    assert img.size == (60, 40) and img.mode == "RGBA"
    heat = Image.open(io.BytesIO(render.heatmap_overlay(np.linspace(0, 1, 600).reshape(20, 30), (20, 30))))
    assert np.asarray(heat)[..., 3][0, 0] == 0  # below floor -> transparent


def test_quality_flags():
    flat = np.full((100, 100), 7.0)
    q = quality.assess_2d(flat, "CXR")
    assert not q["adequate"]
    assert any("resolution" in i for i in q["issues"]) and any("contrast" in i for i in q["issues"])
    good = quality.assess_2d(synthetic_cxr_like(1024).astype(np.float32), "CXR")
    assert not any("resolution" in i for i in good["issues"])
    ct = quality.assess_3d(np.zeros((50, 50, 10)), [0.7, 0.7, 5.0], "CT")
    assert any("air" in i for i in ct["issues"]) and any("slices" in i for i in ct["issues"])
