"use client";

import { SrCell, SrHead } from "@/components/medvision/data-table";
import { Gauge, History, Info, ListChecks, MapPinOff, Ruler, ScanSearch, Shapes, SlidersHorizontal } from "lucide-react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { Suspense, useReducer, useState } from "react";
import { type Highlight, ImageViewer } from "@/components/medvision/image-viewer";
import { BatchPanel } from "@/components/medvision/batch-panel";
import { SectionHistory } from "@/components/medvision/section-history";
import { EmptyState, fmtDate, ModalityBadge, Notice, PageHeader } from "@/components/medvision/primitives";
import { useCan } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/lib/hooks";
import type { Analysis, ImageDescription, Structure, Study } from "@/lib/types";
import { cn } from "@/lib/utils";

const RATING: Record<string, string> = {
  good: "border-st-confirmed/30 text-st-confirmed",
  acceptable: "border-st-suspected/35 text-st-suspected",
  limited: "border-st-rejected/35 text-st-rejected",
};

function toHighlight(s: Structure): Highlight {
  return {
    key: s.id,
    localizationId: s.localization_id,
    maskValue: s.mask_value,
    box: s.box && s.box.length === 4 ? s.box : null,
    slices: s.slices,
    label: s.name,
  };
}

function Section({ icon: Icon, title, children }: { icon: React.ComponentType<{ className?: string }>; title: string; children: React.ReactNode }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm">
          <Icon className="size-4 text-primary" /> {title}
        </CardTitle>
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  );
}

/** Image Analysis describes the image and its anatomy. Disease names, abnormality outlines and assessments are
 * deliberately absent: they belong to Disease Diagnosis. */
function Workspace({ analysis, study }: { analysis: Analysis; study: Study }) {
  const { data: d, error } = useApi<ImageDescription>(`/analyses/${analysis.id}/description`);
  const [selected, setSelected] = useState<Structure | null>(null);
  if (error) return <p className="text-sm text-st-rejected">{error}</p>;
  if (!d) return <Skeleton className="h-[640px] rounded-2xl" />;
  const r = analysis.result!;
  const seriesId = selected?.series_id ?? d.structures[0]?.series_id ?? study.series[0]?.id;
  const anatomy = new Set(d.anatomy_localization_ids);
  const layers = r.localizations.filter((l) => l.series_id === seriesId && anatomy.has(l.id));
  const [technique, ...observations] = d.observations;

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_440px]">
      <div className="min-w-0 space-y-3 xl:sticky xl:top-20 xl:self-start">
        {seriesId && (
          <ImageViewer
            key={seriesId}
            seriesId={seriesId}
            analysisId={analysis.id}
            layers={layers}
            defaultVisible={[]}
            highlight={selected ? toHighlight(selected) : null}
            title={selected ? `Highlighted: ${selected.name}` : study.title}
            height={640}
          />
        )}
        <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
          <Info className="mt-0.5 size-3.5 shrink-0" />
          {d.scope}{" "}
          <Link href={`/diagnosis?study=${study.id}`} className="text-primary hover:underline">
            Open Disease Diagnosis
          </Link>
        </p>
      </div>
      <div className="min-w-0 space-y-3">
        <Section icon={ScanSearch} title="Imaging modality">
          <div className="space-y-2 text-sm">
            <p className="flex flex-wrap items-center gap-2">
              <ModalityBadge code={d.modality.code} /> <span className="font-medium">{d.modality.name}</span>
            </p>
            {technique && <p className="text-foreground/85">{technique}</p>}
            <p className="text-xs text-muted-foreground">
              Modality from the {d.modality.source}
              {d.modality.content_check && `; ${d.modality.content_check}`}.
            </p>
          </div>
        </Section>
        <Section icon={SlidersHorizontal} title="Image characteristics">
          <dl className="grid grid-cols-[minmax(0,150px)_1fr] gap-x-3 gap-y-1.5 text-xs">
            {d.characteristics.map((c) => (
              <div key={c.label} className="contents">
                <dt className="text-muted-foreground">{c.label}</dt>
                <dd>{c.value}</dd>
              </div>
            ))}
          </dl>
        </Section>
        <Section icon={ListChecks} title="Anatomical observations">
          {observations.length || d.general_description ? (
            <div className="space-y-3">
              {observations.length > 0 && (
                <ul className="list-disc space-y-1.5 pl-4 text-sm leading-relaxed text-foreground/90">
                  {observations.map((o) => (
                    <li key={o}>{o}</li>
                  ))}
                </ul>
              )}
              {d.general_description && (
                <div className="rounded-lg bg-muted/50 p-3">
                  <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">Visual description</p>
                  <p className="text-sm leading-relaxed">{d.general_description}</p>
                </div>
              )}
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">No further anatomical observation could be measured on this image.</p>
          )}
        </Section>
        <Section icon={Shapes} title="Anatomical structures and localization">
          {d.structures.length ? (
            <>
              <ul className="grid gap-1 sm:grid-cols-2" role="listbox" aria-label="Anatomical structures">
                {d.structures.map((s) => (
                  <li key={s.id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={selected?.id === s.id}
                      onClick={() => setSelected(selected?.id === s.id ? null : s)}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-sm transition-colors hover:bg-muted",
                        selected?.id === s.id && "border-primary bg-primary/10",
                      )}
                    >
                      <Shapes className={cn("size-3.5 shrink-0", selected?.id === s.id ? "text-primary" : "text-muted-foreground")} />
                      <span className="truncate">{s.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-xs text-muted-foreground">
                {selected ? selected.description || "Outlined on the image." : "Select a structure to outline it on the image."}{" "}
                <Link href={`/anatomy?study=${study.id}`} className="text-primary hover:underline">
                  Compare several structures in Anatomical Structures
                </Link>
              </p>
            </>
          ) : (
            <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
              <MapPinOff className="mt-0.5 size-3.5 shrink-0" /> {d.structures_note || "No anatomical structure could be outlined on this image."}
            </p>
          )}
        </Section>
        {d.measurements.length > 0 && (
          <Section icon={Ruler} title="Measurements">
            <div className="overflow-x-auto rounded-lg border">
              <Table>
                <TableHeader>
                  <TableRow>
                    <SrHead />
                    <TableHead>Measurement</TableHead>
                    <TableHead className="text-right">Value</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {d.measurements.map((m, i) => (
                    <TableRow key={m.name} title={m.method}>
                      <SrCell n={i + 1} />
                      <TableCell className="text-xs">{m.name}</TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {Number.isInteger(m.value) ? m.value : m.value.toFixed(2)} {m.unit === "ratio" ? "" : m.unit}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </Section>
        )}
        {d.quality.length > 0 && (
          <Section icon={Gauge} title="Image quality">
            <dl className="divide-y">
              {d.quality.map((q, i) => (
                <div key={`${q.aspect}-${i}`} className="grid grid-cols-[110px_1fr] gap-x-3 py-2 first:pt-0 last:pb-0">
                  <dt className="text-xs font-medium">{q.aspect}</dt>
                  <dd className="space-y-1 text-xs leading-relaxed text-foreground/85">
                    <span className={cn("inline-block rounded-full border px-1.5 text-[10.5px] font-medium capitalize", RATING[q.rating])}>{q.rating}</span>
                    <p>{q.text}</p>
                  </dd>
                </div>
              ))}
            </dl>
          </Section>
        )}
      </div>
    </div>
  );
}

function AnalysisSection() {
  const can = useCan();
  const [studyId, setStudyId] = useSelectedStudy();
  const params = useSearchParams();
  // ?analysis=<id>: a stored analysis opened from the history, shown as saved (never re-run)
  const pinned = params.get("analysis");
  const { data: stored } = useApi<Analysis>(pinned && studyId ? `/analyses/${pinned}` : null);
  const viewingStored = !!pinned && !!stored && stored.study_id === studyId && stored.status === "completed";
  const state = useStudyAnalysis(pinned ? "" : studyId);
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  const analysis = viewingStored ? stored : state.analysis;
  const [historyKey, refreshHistory] = useReducer((n: number) => n + 1, 0);
  return (
    <>
      <PageHeader
        back={viewingStored ? { href: "/analysis/history", label: "Analysis History" } : undefined}
        icon={ScanSearch}
        title="Image Analysis"
        description="What the selected image shows: modality, image characteristics and quality, anatomical structures, measurements and their location. Disease findings are reported in Disease Diagnosis."
        actions={
          <>
            {can("analysis.run") && (
              <BatchPanel
                kind="analysis"
                label="Run All Analyses"
                description="Analyse the selected studies one after another in the background, each with the models for its own image type. Studies that already have a current analysis are not analysed again."
                review={(it) => `/analysis?study=${it.study_id}`}
                onProgress={refreshHistory}
              />
            )}
            <Button variant="outline" render={<Link href="/analysis/history" />}>
              <History /> Analysis History
            </Button>
            <StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />
          </>
        }
      />
      {viewingStored && (
        <Notice className="mb-4" title={`Stored analysis of ${fmtDate(stored.completed_at ?? stored.created_at)}`}>
          Shown as it was saved.{" "}
          <Link className="text-primary hover:underline" href={`/analysis?study=${studyId}`}>
            Open the study&apos;s current analysis
          </Link>
        </Notice>
      )}
      {!studyId ? (
        <EmptyState icon={ScanSearch} title="Select a study">
          Choose any study from the Image Library above to describe it.
        </EmptyState>
      ) : analysis && study ? (
        <Workspace key={analysis.id} analysis={analysis} study={study} />
      ) : pinned ? (
        <Skeleton className="h-[640px] rounded-2xl" />
      ) : (
        <AnalysisProgress state={state} />
      )}
      <SectionHistory section="analysis" refreshKey={historyKey} studyId={studyId || undefined} />
    </>
  );
}

export default function AnalysisPage() {
  return (
    <Suspense>
      <AnalysisSection />
    </Suspense>
  );
}
