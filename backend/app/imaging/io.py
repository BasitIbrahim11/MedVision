"""Decoding of uploaded medical images into MedVision's canonical representation.

Canonical forms
---------------
* 2D grayscale: float32 array (H, W) in stored intensity units (DICOM: after
  Rescale Slope/Intercept, MONOCHROME1 inverted so that higher == brighter).
* 2D colour:    uint8 array (H, W, 3).
* 3D volume:    float32 array (I, J, K) reoriented to RAS+ voxel axes (nibabel
  ``as_closest_canonical``) plus its 4x4 affine (voxel -> RAS mm).

Privacy: DICOM headers are *not* stored. Only the whitelisted technical attributes
in ``SAFE_DICOM_TAGS`` are kept (see docs/SECURITY.md).
"""

from __future__ import annotations

import gzip
import io
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
import pydicom
import tifffile
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut

from app.core.config import get_settings

MAX_2D_PIXELS = 12000 * 12000

SAFE_DICOM_TAGS = [
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "Laterality",
    "ImageLaterality",
    "StudyDescription",
    "SeriesDescription",
    "ProtocolName",
    "Manufacturer",
    "ManufacturerModelName",
    "PixelSpacing",
    "ImagerPixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "KVP",
    "ConvolutionKernel",
    "MagneticFieldStrength",
    "RepetitionTime",
    "EchoTime",
    "SequenceName",
    "ScanningSequence",
    "ContrastBolusAgent",
    "PhotometricInterpretation",
    "BitsStored",
    "PatientSex",
    "PatientAge",
    "WindowCenter",
    "WindowWidth",
    "BurnedInAnnotation",
    "NumberOfFrames",
]
DATE_TAGS = ["StudyDate", "SeriesDate", "AcquisitionDate"]


class IngestError(ValueError):
    """Raised for files MedVision cannot decode safely; message is shown to the user."""


@dataclass
class DecodedSeries:
    image: np.ndarray
    ndim: int
    source_format: str
    affine: np.ndarray = field(default_factory=lambda: np.eye(4))
    spacing: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    label: str = ""
    warnings: list[str] = field(default_factory=list)
    display_image: np.ndarray | None = None  # 2D DICOM after VOI LUT, for model input

    @property
    def channels(self) -> int:
        return 3 if (self.ndim == 2 and self.image.ndim == 3) else 1


# ----------------------------------------------------------------------------- helpers


def _jsonable(value):
    if isinstance(value, pydicom.multival.MultiValue | list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, pydicom.valuerep.DSfloat | pydicom.valuerep.IS | float | int):
        return float(value)
    return str(value)


def _safe_meta(ds: pydicom.Dataset) -> dict:
    meta = {}
    for tag in SAFE_DICOM_TAGS + (DATE_TAGS if get_settings().keep_study_dates else []):
        if tag in ds and ds.data_element(tag).value not in (None, ""):
            meta[tag] = _jsonable(ds.data_element(tag).value)
    age = str(meta.get("PatientAge", ""))
    if age.endswith("Y") and age[:-1].isdigit() and int(age[:-1]) > 89:
        meta["PatientAge"] = "90+Y"  # HIPAA Safe Harbor: ages over 89 are aggregated
    return meta


def _seconds(t) -> float | None:
    """DICOM TM ('HHMMSS.frac', possibly truncated) -> seconds since midnight."""
    t = str(t or "").strip().split("+")[0].split("-")[0]
    if len(t) < 4 or not t.split(".")[0].isdigit():
        return None
    hh, mm = int(t[:2]), int(t[2:4])
    ss = float(t[4:]) if len(t) > 4 else 0.0
    return hh * 3600 + mm * 60 + ss


def _suv_meta(datasets: list[pydicom.Dataset]) -> dict:
    """SUVbw scale for a PET series, computed only from complete calibration headers (QIBA-style rules).

    SUVbw = activity concentration [Bq/mL] x body weight [g] / injected dose decay-corrected to the series reference
    time [Bq]. Only the resulting factor is stored (never the weight or dose). Any missing or inconsistent item ->
    no factor, and the reason is recorded so the interface can say why SUV is not shown.
    """
    first = datasets[0]
    corrected = {str(v).upper() for v in (getattr(first, "CorrectedImage", None) or [])}
    rp = getattr(first, "RadiopharmaceuticalInformationSequence", None)
    rp = rp[0] if rp else None
    weight = float(getattr(first, "PatientWeight", 0) or 0)
    dose = float(getattr(rp, "RadionuclideTotalDose", 0) or 0) if rp else 0.0
    half = float(getattr(rp, "RadionuclideHalfLife", 0) or 0) if rp else 0.0
    start = getattr(rp, "RadiopharmaceuticalStartTime", None) if rp else None
    if start is None and rp is not None and getattr(rp, "RadiopharmaceuticalStartDateTime", None):
        start = str(rp.RadiopharmaceuticalStartDateTime)[8:]
    start_s, series_s = _seconds(start), _seconds(getattr(first, "SeriesTime", None))
    acq = [_seconds(getattr(d, "AcquisitionTime", None)) for d in datasets]
    problems = []
    if str(getattr(first, "Units", "")).upper() != "BQML":
        problems.append(f"pixel units are '{getattr(first, 'Units', 'not stated')}', not Bq/mL")
    if str(getattr(first, "DecayCorrection", "")).upper() != "START":
        problems.append("decay correction is not to the series start")
    if not {"ATTN", "DECY"} <= corrected:
        problems.append("attenuation and decay correction are not both declared")
    if not weight > 0:
        problems.append("patient weight is missing")
    if not (dose > 0 and half > 0):
        problems.append("injected dose or radionuclide half-life is missing")
    if start_s is None or series_s is None:
        problems.append("injection or series time is missing")
    elif series_s < start_s:
        problems.append(
            "series time precedes injection time (possible date change); not resolved automatically"
        )
    elif any(a is not None and a < series_s for a in acq):
        problems.append(
            "acquisition times precede the series time (vendor-specific timing); not resolved automatically"
        )
    if problems:
        return {"SUVUnavailableReason": "; ".join(problems)}
    decayed = dose * 2.0 ** (-(series_s - start_s) / half)
    return {"SUVbwScale": weight * 1000.0 / decayed}


def _is_dicom(name: str, data: bytes) -> bool:
    return data[128:132] == b"DICM" or name.lower().endswith((".dcm", ".dicom"))


def _rescaled(ds: pydicom.Dataset, arr: np.ndarray) -> np.ndarray:
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    return arr.astype(np.float32) * slope + intercept


def _to_canonical(arr_ijk: np.ndarray, affine_ras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = nib.as_closest_canonical(nib.Nifti1Image(arr_ijk.astype(np.float32), affine_ras))
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def _spacing_from_affine(affine: np.ndarray) -> list[float]:
    return [float(v) for v in np.linalg.norm(affine[:3, :3], axis=0)]


# ----------------------------------------------------------------------------- DICOM


def _decode_dicom_group(datasets: list[pydicom.Dataset]) -> DecodedSeries:
    first = datasets[0]
    meta = _safe_meta(first)
    if str(meta.get("Modality", "")).upper() == "PT":
        meta.update(_suv_meta(datasets))
    warnings: list[str] = []
    if str(meta.get("BurnedInAnnotation", "")).upper() == "YES":
        warnings.append("DICOM declares burned-in annotations; pixel text is not removed by MedVision.")
    photometric = str(getattr(first, "PhotometricInterpretation", "MONOCHROME2"))
    frames = int(getattr(first, "NumberOfFrames", 1) or 1)

    if len(datasets) == 1 and frames == 1:
        arr = first.pixel_array
        if photometric in ("RGB", "YBR_FULL", "YBR_FULL_422") or arr.ndim == 3:
            if photometric.startswith("YBR"):
                from pydicom.pixels import convert_color_space

                arr = convert_color_space(arr, photometric, "RGB")
            return DecodedSeries(
                arr.astype(np.uint8), 2, "dicom", meta=meta, warnings=warnings, spacing=_pixel_spacing(first)
            )
        stored = _rescaled(first, arr)
        display = apply_voi_lut(apply_modality_lut(arr, first), first).astype(np.float32)
        if photometric == "MONOCHROME1":
            stored = stored.max() - stored
            display = display.max() - display
        return DecodedSeries(
            stored,
            2,
            "dicom",
            meta=meta,
            warnings=warnings,
            spacing=_pixel_spacing(first),
            display_image=display,
        )

    if len(datasets) == 1 and frames > 1:
        if str(meta.get("Modality")) in ("US", "XA", "RF", "ES"):
            arr = first.pixel_array[0]
            warnings.append(
                f"Multi-frame {meta.get('Modality')} cine: only the first of {frames} frames is analysed."
            )
            if arr.ndim == 3:
                return DecodedSeries(arr.astype(np.uint8), 2, "dicom", meta=meta, warnings=warnings)
            return DecodedSeries(_rescaled(first, arr), 2, "dicom", meta=meta, warnings=warnings)
        vol = _rescaled(first, first.pixel_array)  # (frames, rows, cols)
        ps = _pixel_spacing(first) or [1.0, 1.0]
        dz = float(getattr(first, "SpacingBetweenSlices", 0) or getattr(first, "SliceThickness", 1) or 1)
        affine = np.diag([-ps[1], -ps[0], dz, 1.0])  # LPS->RAS flip of an axis-aligned grid
        warnings.append("Enhanced multi-frame DICOM: geometry approximated as an axis-aligned stack.")
        data, aff = _to_canonical(np.transpose(vol, (2, 1, 0)), affine)
        return DecodedSeries(
            data,
            3,
            "dicom-multiframe",
            affine=aff,
            spacing=_spacing_from_affine(aff),
            meta=meta,
            warnings=warnings,
        )

    # multi-file series -> 3D volume with full geometry
    try:
        iop = np.array([float(v) for v in first.ImageOrientationPatient])
    except AttributeError as exc:
        raise IngestError("DICOM series lacks ImageOrientationPatient; cannot build a volume") from exc
    row, col = iop[:3], iop[3:]
    normal = np.cross(row, col)
    datasets = sorted(
        datasets, key=lambda d: float(np.dot(normal, [float(v) for v in d.ImagePositionPatient]))
    )
    positions = np.array([[float(v) for v in d.ImagePositionPatient] for d in datasets])
    dists = positions @ normal
    gaps = np.diff(dists)
    if len(gaps) and (gaps.min() <= 0 or gaps.max() - gaps.min() > 0.1 * max(abs(np.median(gaps)), 1e-3)):
        warnings.append(
            "Non-uniform or duplicated slice positions detected; volume geometry may be unreliable."
        )
    dz = float(np.median(gaps)) if len(gaps) else float(getattr(first, "SliceThickness", 1) or 1)
    ps = _pixel_spacing(first) or [1.0, 1.0]
    vol = np.stack([_rescaled(d, d.pixel_array) for d in datasets], axis=-1)  # (rows, cols, slices)
    vol = np.transpose(vol, (1, 0, 2))  # (cols=i, rows=j, slices=k)
    affine_lps = np.eye(4)
    affine_lps[:3, 0] = row * ps[1]
    affine_lps[:3, 1] = col * ps[0]
    affine_lps[:3, 2] = normal * dz
    affine_lps[:3, 3] = positions[0]
    affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps
    data, aff = _to_canonical(vol, affine_ras)
    meta["NumberOfSlices"] = len(datasets)
    return DecodedSeries(
        data, 3, "dicom-series", affine=aff, spacing=_spacing_from_affine(aff), meta=meta, warnings=warnings
    )


def _pixel_spacing(ds: pydicom.Dataset) -> list[float]:
    for tag in ("PixelSpacing", "ImagerPixelSpacing"):
        if tag in ds:
            return [float(v) for v in ds.data_element(tag).value]
    return []


def _decode_dicoms(files: list[tuple[str, bytes]]) -> list[DecodedSeries]:
    groups: dict[str, list[pydicom.Dataset]] = defaultdict(list)
    for name, data in files:
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=True)
            _ = ds.PixelData
        except Exception as exc:
            raise IngestError(f"{name}: not a readable DICOM image ({exc.__class__.__name__})") from exc
        groups[str(getattr(ds, "SeriesInstanceUID", name))].append(ds)
    out = []
    for i, dss in enumerate(groups.values()):
        try:
            series = _decode_dicom_group(dss)
        except IngestError:
            raise
        except Exception as exc:
            raise IngestError(f"DICOM pixel decoding failed: {exc}") from exc
        series.label = str(series.meta.get("SeriesDescription", "")) or f"series {i + 1}"
        out.append(series)
    return out


# ----------------------------------------------------------------------------- other formats


def _decode_nifti(name: str, data: bytes, channel_labels: list[str]) -> list[DecodedSeries]:
    raw = gzip.decompress(data) if name.lower().endswith(".gz") else data
    try:
        img = nib.Nifti1Image.from_bytes(raw)
    except Exception as exc:
        raise IngestError(f"{name}: invalid NIfTI file ({exc})") from exc
    arr = np.asarray(img.dataobj, dtype=np.float32)
    vols = [arr] if arr.ndim == 3 else [arr[..., c] for c in range(arr.shape[3])] if arr.ndim == 4 else None
    if vols is None:
        raise IngestError(f"{name}: expected a 3D or 4D NIfTI volume, got {arr.ndim}D")
    out = []
    for c, vol in enumerate(vols):
        data_c, aff = _to_canonical(vol, img.affine)
        label = (
            channel_labels[c]
            if c < len(channel_labels)
            else (name.split(".")[0] if len(vols) == 1 else f"{name.split('.')[0]} channel {c}")
        )
        out.append(
            DecodedSeries(
                data_c,
                3,
                "nifti",
                affine=aff,
                spacing=_spacing_from_affine(aff),
                label=label,
                meta={"SourceFile": name},
            )
        )
    return out


def _decode_raster(name: str, data: bytes) -> DecodedSeries:
    lower = name.lower()
    if lower.endswith((".tif", ".tiff")):
        arr = tifffile.imread(io.BytesIO(data))
        fmt = "tiff"
    else:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                fmt = (im.format or "raster").lower()
                if im.mode in ("I;16", "I;16B", "I"):
                    arr = np.asarray(im, dtype=np.float32)
                elif im.mode in ("L", "LA", "P"):
                    arr = np.asarray(im.convert("L"))
                else:
                    arr = np.asarray(im.convert("RGB"))
        except Exception as exc:
            raise IngestError(f"{name}: unsupported or corrupt image file") from exc
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] not in (3,):
        raise IngestError(f"{name}: multi-page/stacked TIFF volumes are not supported; upload NIfTI or DICOM")
    if arr.shape[0] * arr.shape[1] > MAX_2D_PIXELS:
        raise IngestError(
            f"{name}: image too large ({arr.shape[1]}x{arr.shape[0]}); whole-slide images are "
            "not supported - upload tiles/patches instead"
        )
    if (
        arr.ndim == 3
        and np.array_equal(arr[..., 0], arr[..., 1])
        and np.array_equal(arr[..., 1], arr[..., 2])
    ):
        arr = arr[..., 0]  # grayscale stored as RGB
    if arr.ndim == 3:
        return DecodedSeries(arr.astype(np.uint8), 2, fmt, label=name)
    return DecodedSeries(arr.astype(np.float32), 2, fmt, label=name)


# ----------------------------------------------------------------------------- entrypoint


def _expand(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    out = []
    for name, data in files:
        if name.lower().endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile as exc:
                raise IngestError(f"{name}: corrupt ZIP archive") from exc
            total = sum(i.file_size for i in zf.infolist())
            if total > get_settings().max_upload_mb * 1024 * 1024:
                raise IngestError(f"{name}: archive expands beyond the upload limit")
            for info in zf.infolist():
                if (
                    info.is_dir()
                    or "__MACOSX" in info.filename
                    or info.filename.split("/")[-1].startswith(".")
                ):
                    continue
                out.append((info.filename.split("/")[-1], zf.read(info)))
        else:
            out.append((name, data))
    return out


def decode_upload(
    files: list[tuple[str, bytes]], channel_labels: list[str] | None = None
) -> list[DecodedSeries]:
    files = _expand(files)
    if not files:
        raise IngestError("No files received")
    dicoms = [(n, d) for n, d in files if _is_dicom(n, d)]
    others = [(n, d) for n, d in files if not _is_dicom(n, d)]
    series: list[DecodedSeries] = _decode_dicoms(dicoms) if dicoms else []
    for name, data in others:
        lower = name.lower()
        if lower.endswith((".nii", ".nii.gz")):
            series.extend(_decode_nifti(name, data, channel_labels or []))
        elif lower.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
            series.append(_decode_raster(name, data))
        else:
            raise IngestError(
                f"{name}: unsupported format. Supported: DICOM (.dcm, series or .zip), "
                "NIfTI (.nii/.nii.gz), PNG, JPEG, TIFF, BMP"
            )
    if channel_labels:
        for s, lab in zip(series, channel_labels, strict=False):
            if lab and s.source_format != "nifti":
                s.label = lab
    return series
