"""Structured output of the imaging pipeline. Everything the UI shows about an image
analysis (findings, overlays, measurements, report sections) is derived from this."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.schemas.evidence import EvidenceItem

FindingStatus = Literal["suspected", "indeterminate", "not_detected", "present"]
LocalizationSource = Literal["detection", "segmentation", "patch_classification", "attribution"]


class Localization(BaseModel):
    id: str
    series_id: str
    kind: Literal["bbox", "bbox3d", "mask", "heatmap"]
    # detection/segmentation/patch_classification are genuine model outputs;
    # attribution == explanatory heatmap (Grad-CAM), NOT a detection
    source: LocalizationSource
    label: str
    model_id: str
    score: float | None = None
    # bbox: [x0, y0, x1, y1] pixel coords of the stored 2D image
    # bbox3d: [i0, j0, k0, i1, j1, k1] voxel coords of the stored RAS volume
    box: list[float] | None = None
    # mask / heatmap: encrypted array in the object store
    storage_key: str | None = None
    labels: dict[str, str] | None = None  # mask value -> structure name
    colors: dict[str, str] | None = None  # mask value -> hex colour
    slices: list[int] | None = None  # axial slices where the object is present
    description: str = ""


class Measurement(BaseModel):
    name: str
    value: float
    unit: str
    method: str
    finding_id: str | None = None
    model_id: str


class Finding(BaseModel):
    id: str
    label: str
    category: Literal["pathology", "anatomy", "density", "tissue", "cell"]
    status: FindingStatus
    score: float | None = None
    threshold: float | None = None
    score_semantics: str = ""  # how to read the number
    calibrated: bool = False
    model_id: str
    series_id: str
    localization_ids: list[str] = []
    location: str = ""  # anatomical description where derivable
    location_basis: str = ""  # what the location statement is derived from
    description: str = ""
    urgency: Literal["urgent", "follow_up", "routine"] | None = None
    urgency_basis: str = ""
    evidence_ids: list[str] = []
    # Diagnosis view: the abnormalities (model-localised regions) that support this finding
    abnormality_ids: list[str] = []
    localization_note: str = ""  # why no region can be shown, when abnormality_ids is empty
    validation: str = ""  # one-line summary of MedVision's measured performance for this output
    info_key: str | None = None  # services/abnormality_info entry describing this finding type
    primary: bool = False  # validated diagnosis-level output (vs secondary/exploratory label scores)
    exploratory: bool = False  # raw per-label model output kept for the technical view; never a finding


class Abnormality(BaseModel):
    """One localised abnormality from a genuine detection/segmentation/tile-classification output."""

    id: str
    finding_id: str
    label: str
    series_id: str
    model_id: str
    source: LocalizationSource
    localization_id: str
    mask_value: int | None = None  # label value inside a mask localisation (None = whole mask / box)
    box: list[float] | None = None  # bbox: [x0, y0, x1, y1] image px; bbox3d: voxel box
    slices: list[int] | None = None
    location: str = ""
    location_basis: str = ""
    size: str = ""
    score: float | None = None
    metrics: dict[str, float] = {}  # numeric size measures (area_cm2, lung_fraction, diameter_mm, volume_ml)
    characteristics: str = ""  # visual features measured from the image pixels inside the region
    description: str = ""
    info_key: str | None = None


class ModelRun(BaseModel):
    model_id: str
    name: str
    version: str
    task: str
    device: str
    runtime_ms: float
    peak_vram_mb: float | None = None
    series_ids: list[str]
    config: dict = {}  # inference settings that affect results (e.g. sliding-window size)
    warnings: list[str] = []


class ModalityAssessment(BaseModel):
    resolved: str
    source: str  # dicom | user | model
    clip_ranking: list[tuple[str, float]] = []
    clip_agrees: bool | None = None
    notes: list[str] = []


class Assessment(BaseModel):
    """Overall result of the study: what every section reports first."""

    category: Literal["normal", "indeterminate", "abnormal", "not_assessed"]
    summary: str
    basis: str = ""  # measured performance of the component that decided it
    probability: float | None = None
    model_id: str | None = None


class Structure(BaseModel):
    """An identifiable anatomical structure with a genuine outline (Image Analysis evidence)."""

    id: str
    name: str
    series_id: str
    localization_id: str
    mask_value: int | None = None
    box: list[float] | None = None
    slices: list[int] | None = None
    description: str = ""


class AnalysisResult(BaseModel):
    pipeline_version: str
    route: str = ""  # diagnostic workflow (pipeline.routing): modality, body part and specimen decide it
    modality: ModalityAssessment
    supported: bool
    unsupported_reason: str = ""
    quality: dict = {}
    models: list[ModelRun] = []
    findings: list[Finding] = []
    localizations: list[Localization] = []
    abnormalities: list[Abnormality] = []
    measurements: list[Measurement] = []
    evidence: list[EvidenceItem] = []
    limitations: list[str] = []
    warnings: list[str] = []
    assessment: Assessment | None = None
    structures: list[Structure] = []
    structures_note: str = (
        ""  # why no structure is outlined for this image (no reliable method / nothing found)
    )
    observations: list[str] = []  # plain-language imaging observations derived from measured outputs
    quality_report: list[dict] = []  # [{aspect, rating: good|acceptable|limited, text}] for this image
    description: str = ""  # general visual description (vision-language model; non-diagnostic)
