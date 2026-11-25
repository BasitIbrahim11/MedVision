"""Diagnostic workflows run by the vision worker (see ``pipeline.routing`` for which study gets which).

Each workflow combines specialist steps (``pipeline.specialist``): classify the image, outline the lesion when the
result names one, or detect and count cells and type each detected white cell.
"""

from __future__ import annotations

from collections.abc import Callable

from app.ai import specialist as sp
from app.pipeline import specialist as steps
from app.pipeline.context import Context
from app.pipeline.routing import SINGLE_CELL_MAX_PX
from app.schemas.analysis import Abnormality, Measurement


def _need(ctx: Context, *stems: str) -> bool:
    missing = [s for s in stems if not sp.available(s)]
    if missing:
        ctx.unsupported_reason = (
            "The diagnostic model for this image type is not installed in this deployment "
            f"({', '.join(missing)}); no diagnostic findings are reported."
        )
    return not missing


def _images(ctx: Context):
    for s in ctx.series:
        if s.ndim != 2:
            ctx.warnings.append(f"Series '{s.label}' is not a 2D image; this model analyses 2D images only.")
            continue
        yield s


# ------------------------------------------------------------------------------------------------ workflows


def classify_only(stem: str) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        if _need(ctx, stem):
            for s in _images(ctx):
                steps.classify(ctx, s, stem)

    return run


def classify_and_outline(
    stem: str, seg: str, outline_classes: set[str] | None, region: str
) -> Callable[[Context], None]:
    """Classify the image; outline the lesion with the segmentation model when the result names a lesion."""

    def run(ctx: Context) -> None:
        if not _need(ctx, stem):
            return
        for s in _images(ctx):
            top, decided, fid = steps.classify(ctx, s, stem)
            label = steps.SPECS[stem].labels[top]
            wanted = outline_classes is None or top in outline_classes
            if decided and fid and wanted and label.kind != "normal" and sp.available(seg):
                steps.outline(ctx, s, seg, fid, region, label.info_key)

    return run


def malaria(ctx: Context) -> None:
    for s in _images(ctx):
        if max(s.image.shape[:2]) <= SINGLE_CELL_MAX_PX:
            if _need(ctx, "malaria_cell_v1"):
                steps.classify(ctx, s, "malaria_cell_v1")
            continue
        if not _need(ctx, "malaria_smear_detect_v1"):
            continue
        dets = steps.detect(ctx, s, "malaria_smear_detect_v1")
        infected = [d for d in dets if d["label"] == "infected_cell"]
        cells = sum(d["label"] in ("red_cell", "infected_cell") for d in dets)
        if infected:
            steps.boxes_to_finding(
                ctx, s, "malaria_smear_detect_v1", infected, "infected_cell",
                f"Malaria parasite-infected red blood cells ({len(infected)} in this field)",
                "micro:malaria_infected", "suspected", "urgent",
            )  # fmt: skip
            steps.assess(
                ctx, "abnormal",
                f"Parasite-infected red blood cells detected ({len(infected)} of {cells} red cells in this field).",
                "malaria_smear_detect_v1",
            )  # fmt: skip
        else:
            steps.assess(ctx, "normal", f"No parasite-infected red blood cell detected among {cells} red cells in this field.", "malaria_smear_detect_v1")  # fmt: skip
        if cells:
            ctx.measurements.append(
                Measurement(
                    name="Infected red cells in this field",
                    value=round(100 * len(infected) / cells, 2),
                    unit="%",
                    method="infected / (infected + uninfected) red-cell detections in this field (not a validated "
                    "parasitaemia)",
                    model_id=steps.model_id("malaria_smear_detect_v1"),
                )
            )


def blood(ctx: Context) -> None:
    """Blood film: detect and count cells, then type every detected white cell; a single-cell image is typed whole."""
    if not _need(ctx, "blood_cell_type_v2"):
        return
    for s in _images(ctx):
        wbc = []
        if sp.available("blood_smear_detect_v1"):
            dets = steps.detect(ctx, s, "blood_smear_detect_v1")
            wbc = sorted((d for d in dets if d["label"] == "white_cell"), key=lambda d: -d["score"])[:10]
        if not wbc:  # no white cell found by the detector: a single-cell image (or none detectable)
            steps.classify(ctx, s, "blood_cell_type_v2")
            continue
        for d in wbc:
            crop = wbc_crop(sp.to_rgb8(s.image), d["box"])
            top, decided, fid = steps.classify(ctx, s, "blood_cell_type_v2", image=crop)
            if fid:
                f = next(x for x in ctx.findings if x.id == fid)
                aid = ctx.next_id("A")
                ctx.abnormalities.append(
                    Abnormality(
                        id=aid,
                        finding_id=fid,
                        label=f.label if decided else "White blood cell (type indeterminate)",
                        series_id=s.id,
                        model_id=steps.model_id("blood_smear_detect_v1"),
                        source="detection",
                        localization_id=d["id"],
                        box=d["box"],
                        location=d["where"],
                        location_basis="Position of the detected white cell within the image",
                        score=round(d["score"], 3),
                        description="White cell detected on the film; its type comes from the cell-type model.",
                        info_key=f.info_key,
                    )
                )
                f.abnormality_ids.append(aid)
                f.localization_ids.append(d["id"])
                f.location, f.location_basis, f.localization_note = d["where"], "Detected on the image", ""


def wbc_crop(rgb, box: list[float]):
    """Square crop around a detected white cell framed like the single-cell training images (box side x 1.6)."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * 1.6
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = rgb.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return rgb[b:d, a:c]


def lymph_node(ctx: Context) -> None:
    from app.pipeline.handlers import handle_path

    handle_path(ctx)


RUN: dict[str, Callable[[Context], None]] = {
    "MICRO:malaria": malaria,
    "MICRO:blood": blood,
    "PATH:breast": classify_only("breast_histology_v1"),
    "PATH:lung_colon": classify_only("lung_colon_histology_v1"),
    "PATH:lymph_node": lymph_node,
    "ENDO:gi": classify_and_outline(
        "gi_endoscopy_v1", "polyp_segment_v1", {"polyp", "dyed_lifted_polyp"}, "Polyp"
    ),
    "DERM:lesion": classify_and_outline("skin_lesion_v1", "skin_lesion_segment_v1", None, "Skin lesion"),
    "OCT:retina": classify_only("retinal_oct_v1"),
    "US:breast": classify_and_outline(
        "breast_ultrasound_v1", "breast_ultrasound_segment_v1", {"benign", "malignant"}, "Breast lesion"
    ),
}
