"""Synthetic test data generators (no patient data)."""

from __future__ import annotations

import io

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def _base(sop_class, modality: str) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "SECRET-123"
    ds.PatientBirthDate = "19700101"
    ds.StudyDate = "20240102"
    ds.PatientAge = "093Y"
    ds.PatientSex = "F"
    return ds


def _bytes(ds: FileDataset) -> bytes:
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def dicom_2d(arr: np.ndarray, modality="DX", photometric="MONOCHROME2", **tags) -> bytes:
    ds = _base(SecondaryCaptureImageStorage, modality)
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelSpacing = [0.2, 0.2]
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.PixelData = arr.astype(np.uint16).tobytes()
    return _bytes(ds)


def ct_series(
    vol_kji: np.ndarray, spacing=(0.8, 0.8, 2.0), origin=(-100.0, -120.0, -50.0)
) -> list[tuple[str, bytes]]:
    """vol_kji: (slices, rows, cols) in HU. Axial, LPS orientation identity (standard supine CT).
    Slices are returned in shuffled order to exercise sorting."""
    series_uid = generate_uid()
    files = []
    order = np.random.default_rng(0).permutation(vol_kji.shape[0])
    for k in order:
        ds = _base(CTImageStorage, "CT")
        ds.SeriesInstanceUID = series_uid
        ds.Rows, ds.Columns = vol_kji.shape[1:]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelSpacing = [spacing[1], spacing[0]]  # [row spacing, column spacing]
        ds.SliceThickness = spacing[2]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [origin[0], origin[1], origin[2] + k * spacing[2]]
        ds.BodyPartExamined = "CHEST"
        ds.PixelData = (vol_kji[k] + 1024).astype(np.int16).tobytes()
        files.append((f"slice{k:03d}.dcm", _bytes(ds)))
    return files


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def synthetic_cxr_like(size=512) -> np.ndarray:
    """A smooth grayscale test pattern (NOT a radiograph)."""
    y, x = np.mgrid[0:size, 0:size] / size
    return (np.clip(0.5 + 0.4 * np.sin(6 * x) * np.cos(4 * y), 0, 1) * 255).astype(np.uint8)


def read_dicom(data: bytes) -> pydicom.Dataset:
    return pydicom.dcmread(io.BytesIO(data))
