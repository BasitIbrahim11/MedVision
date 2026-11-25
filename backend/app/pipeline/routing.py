"""Which diagnostic workflow analyses a study: modality + body part + specimen type -> workflow.

The workflow key is stored with every analysis (``AnalysisResult.route``); when a study's modality, body part or
specimen is corrected the key changes, earlier analyses stop being current and the study is analysed again. The same
table produces the capability matrix (``capabilities()``) shown to administrators and written to
docs/CAPABILITIES.md, so what the interface claims is what the router does. This module is imported by the API, so
it must stay free of the ML stack: the workflows themselves live in ``pipeline.workflows`` (vision worker only).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import get_settings

SINGLE_CELL_MAX_PX = 400  # images no larger than this (longest side) are single-cell crops, not smear fields


@dataclass(frozen=True)
class Workflow:
    key: str
    title: str  # what is analysed (shown in the capability matrix)
    models: tuple[str, ...]  # specialist model stems or registry model ids it uses (primary first)
    localization: str  # how findings are localised: "segmentation", "detection", "classification only", ...
    note: str = ""


def _has(text: str, *words: str) -> bool:
    t = text.lower()
    return any(w in t for w in words)


RADIOLOGY = {"CXR", "CT", "MR", "MG", "PT"}  # handled by pipeline.handlers

WORKFLOWS: dict[str, Workflow] = {
    w.key: w
    for w in [
        Workflow("CXR", "Frontal chest radiographs", ("medvision-cxr-disease", "medvision-cxr-lesion", "medvision-cxr-triage", "xrv-chestxdet-pspnet"), "segmentation (lesions, heart); classification only (other findings)"),
        Workflow("CT", "Chest CT volumes (lung nodules)", ("monai-lung-nodule-retinanet",), "3D detection"),
        Workflow("MR", "Brain MRI (single images; four-sequence BraTS volumes)", ("medvision-brain-mri-2d", "monai-brats-segresnet"), "segmentation"),
        Workflow("PT", "Whole-body FDG PET volumes: tracer-avid lesions", ("pet_lesion_segment_v2",), "3D segmentation (lesion outlines)"),
        Workflow("MG", "Mammography: breast density and breast masses", ("monai-breast-density-inceptionv3", "mammography_lesion_segment_v1"), "segmentation (masses); none for density"),
        Workflow("MICRO:malaria", "Malaria: single red-cell images and thin-film fields", ("malaria_cell_v1", "malaria_smear_detect_v1"), "detection (film fields); classification only (single cells)"),
        Workflow("MICRO:blood", "Peripheral blood film: cell detection, counts and white-cell type", ("blood_smear_detect_v1", "blood_cell_type_v2"), "detection"),
        Workflow("PATH:breast", "Breast histopathology (H&E, 40-400x fields)", ("breast_histology_v1",), "classification only"),
        Workflow("PATH:lung_colon", "Lung and colon histopathology (H&E fields)", ("lung_colon_histology_v1",), "classification only"),
        Workflow("PATH:lymph_node", "Lymph-node histopathology tiles (metastasis)", ("monai-pathology-tumor-resnet18",), "tile classification"),
        Workflow("ENDO:gi", "Gastrointestinal endoscopy frames", ("gi_endoscopy_v1", "polyp_segment_v1"), "segmentation (polyps); classification only (other findings)"),
        Workflow("DERM:lesion", "Dermoscopic skin-lesion images", ("skin_lesion_v1", "skin_lesion_segment_v1"), "segmentation (lesion outline)"),
        Workflow("OCT:retina", "Retinal OCT B-scans (macula)", ("retinal_oct_v1",), "classification only"),
        Workflow("US:breast", "Breast ultrasound images", ("breast_ultrasound_v1", "breast_ultrasound_segment_v1"), "segmentation (mass outline)"),
    ]
}  # fmt: skip

UNSUPPORTED = {
    "PATH": "Histopathology is analysed for breast, lung, colon and lymph-node tissue. Set the body part or specimen "
    "to the tissue shown to enable analysis.",
    "MICRO": "Microscopy is analysed for peripheral blood films and malaria (blood smear or single red-cell images). "
    "Set the specimen type accordingly; other specimens (bone marrow, urine, cytology) have no validated model.",
    "US": "Ultrasound is analysed for breast imaging only; no validated model covers other ultrasound examinations.",
}


def resolve(modality: str, body_part: str = "", specimen: str = "") -> tuple[str, str]:
    """(workflow key, reason when nothing diagnostic applies)."""
    text = f"{body_part} {specimen}"
    if modality in RADIOLOGY:
        return modality, ""
    if modality == "MICRO":
        # red-cell images: the validated red-cell model is the malaria one (parasitised / uninfected single cells,
        # parasite detection on thin films); checked before "blood" so "Red blood cells" does not reach the
        # white-cell typing model
        if _has(text, "malaria", "plasmodium", "red blood", "red cell", "erythrocyte"):
            return "MICRO:malaria", ""
        if _has(text, "blood", "white", "red", "platelet", "leuko", "erythro"):
            return "MICRO:blood", ""
    elif modality == "PATH":
        if _has(text, "breast"):
            return "PATH:breast", ""
        if _has(text, "lung", "colon", "bowel", "rect"):
            return "PATH:lung_colon", ""
        if _has(text, "lymph", "node"):
            return "PATH:lymph_node", ""
    elif modality == "ENDO":
        return "ENDO:gi", ""
    elif modality == "DERM":
        return "DERM:lesion", ""
    elif modality == "OCT":
        return "OCT:retina", ""
    elif modality == "US" and _has(text, "breast"):
        return "US:breast", ""
    return f"{modality}:none", UNSUPPORTED.get(modality, "")


def model_installed(model: str) -> bool:
    """A specialist stem (config + weights in data/models/medvision) or a registry model id with known files."""
    root = get_settings().model_dir
    if "_v" in model:
        return (root / "medvision" / f"{model}.json").exists() and (
            root / "medvision" / f"{model}.pt"
        ).exists()
    from app.ai.registry import MODEL_WEIGHTS

    files = MODEL_WEIGHTS.get(model, [])
    return bool(files) and all((root / f).exists() for f in files)


def support(modality: str, body_part: str = "", specimen: str = "") -> dict:
    """What a study gets: its workflow and whether at least its primary model is installed."""
    key, reason = resolve(modality, body_part, specimen)
    w = WORKFLOWS.get(key)
    ok = bool(w) and model_installed(w.models[0])
    if w and not ok and key == "MICRO:malaria":  # either malaria model serves its own input type
        ok = any(model_installed(m) for m in w.models)
    return {
        "workflow": key,
        "title": w.title if w else "",
        "supported": ok,
        "reason": ""
        if ok
        else (
            reason
            or (
                "The diagnostic model for this image type is not installed."
                if w
                else "No validated diagnostic model covers this image type."
            )
        ),
    }


def runner(key: str) -> Callable | None:
    if key in RADIOLOGY:
        from app.pipeline.handlers import HANDLERS

        return HANDLERS[key]
    from app.pipeline.workflows import RUN

    return RUN.get(key)


# ------------------------------------------------------------------------------------------------ capability matrix

COMPARISON = {
    "CXR": ("yes", "Registered comparison of findings, regions and measurements"),
    "CT": ("yes", "3D rigid registration, nodule matching"),
    "MR": ("yes", "Volume registration (BraTS) or 2D slice comparison"),
    "PT": (
        "partial",
        "Whole-scan uptake measurements (SUVmax only when both scans are calibrated); no registration",
    ),
}
PARTIAL_BY_DESIGN = {  # every model installed and the finding model evaluated, but with a stated gap
    "MG": "Breast masses are outlined (60 % found, a false mass region on 25 % of mass-free CBIS-DDSM test mammograms) "
    "and density is graded (sanity check only); calcification clusters are not assessed (below the reporting standard); false alarms on "
    "normal screening mammograms are not measured; benign or malignant nature is not decided.",
    "PT": "Tracer-avid lesions are outlined on whole-body FDG PET volumes (autoPET test patients: 73 % of drawn regions "
    "on an expert lesion, 2.4 false regions per scan, a lesion found on 83 % of scans, but only 33 % of all lesions and "
    "54 % of lesions of 1 mL or more outlined); tumour-free scans are not tested; 2D PET images, PET/CT fusion, "
    "malignancy and staging are not assessed.",
}
# workflows whose other outputs are descriptors (breast density): treatable findings come only from this model
TREATABLE_FINDINGS_FROM = {"MG": "mammography_lesion_segment_v1"}
FEATURES = ("image_analysis", "diagnosis", "localization", "reports", "ask", "comparison", "treatment")


def _evaluated(model: str) -> bool:
    from app.ai.registry import CARDS_BY_ID, MODEL_CARDS

    card = CARDS_BY_ID.get(model) or next((c for c in MODEL_CARDS if c.get("artefact") == model), None)
    if not card or not card.get("evaluation_file"):
        return False
    return (get_settings().data_dir / "evaluations" / card["evaluation_file"]).exists()


def _withheld(model: str) -> bool:
    """A specialist whose evaluation set ``deployed: false`` (it failed its reporting rule): findings are withheld."""
    if "_v" not in model:
        return False
    path = get_settings().model_dir / "medvision" / f"{model}.json"
    import json

    return path.exists() and json.loads(path.read_text()).get("deployed") is False


def _model_name(model: str) -> str:
    from app.ai.registry import CARDS_BY_ID, MODEL_CARDS

    card = CARDS_BY_ID.get(model) or next((c for c in MODEL_CARDS if c.get("artefact") == model), None)
    return card["name"] if card else model


def capabilities() -> list[dict]:
    """One row per modality and diagnostic workflow, with the status of every MedVision feature. A feature is "yes"
    only when its models are installed and independently evaluated; "partial" states what is missing."""
    from app.ai.registry import MODALITY_SUPPORT

    rows = []
    for code, info in MODALITY_SUPPORT.items():
        flows = [w for w in WORKFLOWS.values() if w.key.split(":")[0] == code] or [None]
        for w in flows:
            models = [
                {"id": m, "name": _model_name(m), "installed": model_installed(m), "evaluated": _evaluated(m)}
                for m in (w.models if w else ())
            ]
            ready = [m for m in models if m["installed"] and m["evaluated"]]
            missing = [m["name"] for m in models if not (m["installed"] and m["evaluated"])]
            withheld = [m["name"] for m in models if m["installed"] and _withheld(m["id"])]
            if not w:
                diag = ("no", UNSUPPORTED.get(code) or "No validated diagnostic model for this image type.")
            elif withheld:  # installed and evaluated, but below its pre-specified reporting rule
                diag = ("no", f"{'; '.join(withheld)}: below MedVision's reporting standard on its test data, so no "
                        "disease findings are reported (see the model card).")  # fmt: skip
            elif code in PARTIAL_BY_DESIGN and all(m["installed"] for m in models) and models[-1] in ready:
                diag = ("partial", PARTIAL_BY_DESIGN[code])
            elif models and len(ready) == len(models):
                diag = ("yes", "Disease findings from evaluated models (see the model cards).")
            elif models and models[0] in ready:
                diag = ("partial", "Not installed or not evaluated: " + "; ".join(missing) + ".")
            elif models and models[0]["installed"]:
                diag = (
                    "partial",
                    "Installed but not independently evaluated by MedVision: " + "; ".join(missing) + ".",
                )
            else:
                diag = ("no", "Model not installed or not evaluated in this deployment.")
            loc = (w.localization if w else "none").lower()
            located = "segmentation" in loc or "detection" in loc or "tile" in loc
            localization = (
                ("partial" if "classification only" in loc else "yes")
                if located and diag[0] != "no"
                else "no",
                w.localization if w else "No diagnostic findings to localise.",
            )
            needs = TREATABLE_FINDINGS_FROM.get(code)
            has_findings = diag[0] != "no" and (not needs or any(m["id"] == needs for m in ready))
            comparison = COMPARISON.get(code) or (
                ("partial", "Finding status and measurement changes; image alignment is not meaningful for different microscopy fields")
                if has_findings
                else ("partial", "Side-by-side images and image-level alignment; no findings to compare")
            )  # fmt: skip
            rows.append(
                {
                    "code": code,
                    "modality": info["name"],
                    "workflow": w.key if w else f"{code}:none",
                    "scope": w.title if w else "",
                    "models": models,
                    "features": {
                        "image_analysis": ("yes", "Image type, quality, measured properties"),
                        "diagnosis": diag,
                        "localization": localization,
                        "reports": ("yes", "Findings-based report") if has_findings else ("partial", "Descriptive report without diagnostic findings"),
                        "ask": ("yes", "Grounded in this study's findings") if has_findings else ("partial", "Grounded in the image description only"),
                        "comparison": comparison,
                        "treatment": ("yes", "Finding-driven, evidence-cited summary") if has_findings else ("no", "No finding to base treatment on"),
                    },
                }
            )  # fmt: skip
    return rows
