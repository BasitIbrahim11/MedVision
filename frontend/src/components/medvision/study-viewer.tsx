"use client";

import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { Analysis, Region } from "@/lib/types";
import { type Annotation, ImageViewer } from "./image-viewer";

export function toAnnotations(regions: Region[], activeKey?: string | null): Annotation[] {
  return regions.map((r) => ({
    key: r.key,
    label: r.label,
    localizationId: r.localization_id,
    maskValue: r.mask_value,
    box: r.box,
    slices: r.slices,
    active: r.key === activeKey,
  }));
}

/**
 * The selected study's image with every supported abnormality outlined and labelled with its disease name. Regions
 * come from the analysis's real segmentation / detection outputs; with none, the original image is shown unannotated.
 */
export function StudyViewer({
  analysis,
  height = 600,
  activeKey,
  title,
}: {
  analysis: Analysis;
  height?: number;
  activeKey?: string | null;
  title?: React.ReactNode;
}) {
  const { data: regions } = useApi<Region[]>(`/analyses/${analysis.id}/regions`);
  const r = analysis.result;
  if (!r || !regions) return <Skeleton className="rounded-xl" style={{ height }} />;
  const seriesId =
    (regions.find((x) => x.key === activeKey) ?? regions[0])?.series_id ??
    r.findings[0]?.series_id ??
    Object.keys(r.quality ?? {})[0];
  if (!seriesId) return null;
  const shown = regions.filter((x) => x.series_id === seriesId);
  return (
    <ImageViewer
      key={`${analysis.id}-${seriesId}`}
      seriesId={seriesId}
      analysisId={analysis.id}
      layers={r.localizations.filter((l) => l.series_id === seriesId && l.source !== "attribution")}
      defaultVisible={[]}
      annotations={toAnnotations(shown, activeKey ?? shown[0]?.key)}
      title={title}
      height={height}
    />
  );
}
