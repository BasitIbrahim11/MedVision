"""Shared state for one analysis run: loaded series, ID allocation, artefact storage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.ai import registry
from app.schemas.analysis import (
    Abnormality,
    Assessment,
    Finding,
    Localization,
    Measurement,
    ModelRun,
    Structure,
)
from app.schemas.evidence import EvidenceItem, ImageLocator
from app.services import storage


@dataclass
class SeriesData:
    id: str
    label: str
    ndim: int
    image: np.ndarray
    affine: np.ndarray
    spacing: list[float]
    meta: dict
    display: np.ndarray | None = None


@dataclass
class Context:
    analysis_id: str
    owner_id: str
    study_id: str
    modality: str
    series: list[SeriesData]
    body_part: str = ""
    specimen: str = ""
    force: bool = False
    findings: list[Finding] = field(default_factory=list)
    localizations: list[Localization] = field(default_factory=list)
    abnormalities: list[Abnormality] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    models: list[ModelRun] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unsupported_reason: str = ""
    assessment: Assessment | None = None
    structures: list[Structure] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    positioning: list[tuple[str, str]] = field(default_factory=list)  # (rating, plain-language note)
    on_progress: Callable[[str], None] | None = None
    # per-run intermediate results shared between findings (not stored)
    cache: dict = field(default_factory=dict)
    structures_note: str = ""  # why no anatomical structure could be outlined (Image Analysis)
    _n: dict[str, int] = field(default_factory=dict)

    def progress(self, stage: str) -> None:
        """Publish the current processing stage (shown live in Image Analysis)."""
        if self.on_progress:
            self.on_progress(stage)

    def next_id(self, prefix: str) -> str:
        self._n[prefix] = self._n.get(prefix, 0) + 1
        return f"{prefix}{self._n[prefix]}"

    def store_array(self, name: str, **arrays: np.ndarray) -> str:
        key = storage.artifact_key(self.owner_id, self.study_id, self.analysis_id, name)
        storage.save_arrays(key, **arrays)
        return key

    def record_model(self, model_id: str, stats: dict, series_ids: list[str], extra_warnings=()) -> None:
        c = registry.card(model_id)
        self.models.append(
            ModelRun(
                model_id=model_id,
                name=c["name"],
                version=c["version"],
                task=c["task"],
                device=stats.get("device", "cpu"),
                runtime_ms=stats.get("runtime_ms", 0.0),
                peak_vram_mb=stats.get("peak_vram_mb"),
                series_ids=series_ids,
                config={k: stats[k] for k in ("patch",) if k in stats},
                warnings=[*stats.get("warnings", []), *extra_warnings],
            )
        )
        for w in [*stats.get("warnings", []), *extra_warnings]:
            if w not in self.warnings:
                self.warnings.append(w)

    def add_limitations(self, model_id: str) -> None:
        for lim in registry.card(model_id)["limitations"]:
            if lim not in self.limitations:
                self.limitations.append(lim)

    # ------------------------------------------------------------------ evidence
    def build_image_evidence(self) -> None:
        """One image-evidence item per positive finding; attribution maps become 'unverified'."""
        locs = {loc.id: loc for loc in self.localizations}
        for f in self.findings:
            if f.status == "not_detected":
                continue
            card = registry.card(f.model_id)
            genuine = [lid for lid in f.localization_ids if locs[lid].source != "attribution"]
            explanatory = [lid for lid in f.localization_ids if locs[lid].source == "attribution"]
            evaluated = registry.evaluation(f.model_id) is not None
            if genuine:
                strength, basis = "moderate", "Localised output of a specialised model"
            else:
                strength, basis = "low", "Image-level classifier score without localisation"
            basis += (
                "; independently evaluated by MedVision" if evaluated else "; not independently evaluated"
            )
            score_txt = f" - score {f.score:.2f}" if f.score is not None else ""
            ev = EvidenceItem(
                id=self.next_id("IMG-"),
                kind="image",
                title=f"{f.label} ({f.status}){score_txt}",
                source=card["name"],
                source_type="model",
                excerpt=f.description,
                locator=ImageLocator(
                    analysis_id=self.analysis_id,
                    series_id=f.series_id,
                    finding_id=f.id,
                    localization_ids=genuine,
                ),
                score=f.score,
                strength=strength,
                strength_basis=basis,
                limitations=card["limitations"][:3],
            )
            self.evidence.append(ev)
            f.evidence_ids.append(ev.id)
            if explanatory:
                ex = EvidenceItem(
                    id=self.next_id("IMG-"),
                    kind="unverified",
                    title=f"Grad-CAM attribution for {f.label}",
                    source=card["name"],
                    source_type="heatmap",
                    excerpt=f"Regions that most influenced the classifier score ({f.location or 'n/a'}). "
                    "An explanation of model behaviour, not a detection of the abnormality.",
                    locator=ImageLocator(
                        analysis_id=self.analysis_id,
                        series_id=f.series_id,
                        finding_id=f.id,
                        localization_ids=explanatory,
                    ),
                    strength="insufficient",
                    strength_basis="Saliency maps are known to be unreliable localisers "
                    "(Saporta et al., Nat Mach Intell 2022).",
                )
                self.evidence.append(ex)
                f.evidence_ids.append(ex.id)
