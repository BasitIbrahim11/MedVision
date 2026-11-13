"use client";

import { Crosshair, Cpu, Gauge, ListChecks, MapPinOff, ScanSearch, Shapes } from "lucide-react";
import Link from "next/link";
import { Suspense, useState } from "react";
import { type Highlight, ImageViewer } from "@/components/medvision/image-viewer";
import { EmptyState, PageHeader } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { toAnnotations } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useApi } from "@/lib/hooks";
import type { Abnormality, Analysis, Region, Study, Structure } from "@/lib/types";
import { cn } from "@/lib/utils";

const ASSESSMENT_STYLE: Record<string, string> = {
  normal: "border-st-confirmed/30 bg-st-confirmed/8 text-st-confirmed",
  indeterminate: "border-st-indeterminate/30 bg-st-indeterminate/8 text-st-indeterminate",
  abnormal: "border-st-suspected/35 bg-st-suspected/8 text-st-suspected",
  not_assessed: "border-border bg-muted/40 text-muted-foreground",
};

type Item =
  | { kind: "structure"; key: string; label: string; detail: string; s: Structure }
  | { kind: "abnormality"; key: string; label: string; detail: string; a: Abnormality };

function toHighlight(it: Item): Highlight {
  const x = it.kind === "structure" ? it.s : it.a;
  return {
    key: it.key,
    localizationId: x.localization_id,
    maskValue: x.mask_value,
    box: x.box && x.box.length === 4 ? x.box : null,
    slices: x.slices,
    label: it.label,
  };
}

function EvidencePanel({ items, selected, onSelect }: { items: Item[]; selected: string | null; onSelect: (it: Item | null) => void }) {
  const groups: [string, Item[]][] = [
    ["Abnormalities", items.filter((i) => i.kind === "abnormality")],
    ["Anatomical structures", items.filter((i) => i.kind === "structure")],
  ];
  const current = items.find((i) => i.key === selected);
  if (!items.length)
    return (
      <p className="flex items-start gap-1.5 rounded-lg bg-muted/50 p-2.5 text-xs text-muted-foreground">
        <MapPinOff className="mt-0.5 size-3.5 shrink-0" />
        No structure or abnormality could be outlined on this image, so nothing is highlighted.
      </p>
    );
  return (
    <div className="space-y-3">
      {groups.map(([title, list]) =>
        list.length ? (
          <div key={title}>
            <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">{title}</p>
            <ul className="grid gap-1 sm:grid-cols-2 xl:grid-cols-1" role="listbox" aria-label={title}>
              {list.map((it) => (
                <li key={it.key}>
                  <button
                    type="button"
                    role="option"
                    aria-selected={it.key === selected}
                    onClick={() => onSelect(it.key === selected ? null : it)}
                    className={cn(
                      "flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-sm transition-colors hover:bg-muted",
                      it.key === selected && "border-primary bg-primary/8",
                    )}
                  >
                    {it.kind === "abnormality" ? (
                      <Crosshair className={cn("size-4 shrink-0", it.key === selected ? "text-primary" : "text-st-suspected")} />
                    ) : (
                      <Shapes className={cn("size-4 shrink-0", it.key === selected ? "text-primary" : "text-muted-foreground")} />
                    )}
                    <span className="min-w-0 flex-1 truncate">{it.label}</span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null,
      )}
      {current && (
        <div className="rounded-lg border border-primary/30 bg-primary/5 p-3 text-sm">
          <p className="font-semibold">{current.label}</p>
          <p className="mt-1 text-xs leading-relaxed text-foreground/85">{current.detail}</p>
        </div>
      )}
    </div>
  );
}

const RATING: Record<string, string> = {
  good: "border-st-confirmed/30 text-st-confirmed",
  acceptable: "border-st-suspected/35 text-st-suspected",
  limited: "border-st-rejected/35 text-st-rejected",
};

function QualityCard({ items }: { items: NonNullable<Analysis["result"]>["quality_report"] }) {
  if (!items?.length) return null;
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm">
          <Gauge className="size-4 text-primary" /> Image quality
        </CardTitle>
      </CardHeader>
      <CardContent>
        <dl className="divide-y">
          {items.map((q, i) => (
            <div key={`${q.aspect}-${i}`} className="grid grid-cols-[110px_1fr] gap-x-3 py-2 first:pt-0 last:pb-0">
              <dt className="text-xs font-medium">{q.aspect}</dt>
              <dd className="space-y-1 text-xs leading-relaxed text-foreground/85">
                <span className={cn("inline-block rounded-full border px-1.5 text-[10.5px] font-medium capitalize", RATING[q.rating])}>
                  {q.rating}
                </span>
                <p>{q.text}</p>
              </dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  );
}

function Workspace({ analysis, study }: { analysis: Analysis; study: Study }) {
  const { user } = useAuth();
  const { data: regions } = useApi<Region[]>(`/analyses/${analysis.id}/regions`);
  const r = analysis.result!;
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState<Item | null>(null);
  const items: Item[] = [
    ...(r.abnormalities ?? []).map(
      (a): Item => ({
        kind: "abnormality",
        key: a.id,
        label: a.location ? `${a.label} · ${a.location}` : a.label,
        detail: [a.size && `Size: ${a.size}.`, a.characteristics && `Appearance: ${a.characteristics}.`]
          .filter(Boolean)
          .join(" ") || "Outlined abnormal region.",
        a,
      }),
    ),
    ...(r.structures ?? []).map((s): Item => ({ kind: "structure", key: s.id, label: s.name, detail: s.description, s })),
  ];
  const seriesId = (selected?.kind === "structure" ? selected.s.series_id : selected?.a.series_id) ?? r.findings[0]?.series_id ?? study.series[0]?.id;
  const layers = r.localizations.filter((l) => l.series_id === seriesId && l.source !== "attribution");
  const category = r.assessment?.category ?? (r.supported ? "normal" : "not_assessed");

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_420px]">
      <div className="min-w-0">
        {seriesId && (
          <ImageViewer
            key={seriesId}
            seriesId={seriesId}
            analysisId={analysis.id}
            layers={layers}
            defaultVisible={[]}
            highlight={open && selected ? toHighlight(selected) : null}
            annotations={toAnnotations((regions ?? []).filter((x) => x.series_id === seriesId))}
            title={open && selected ? `Highlighted: ${selected.label}` : study.title}
            height={640}
          />
        )}
      </div>
      <div className="min-w-0 space-y-3">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <ListChecks className="size-4 text-primary" /> Imaging observations
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {r.assessment && (
              <p className={cn("rounded-lg border px-3 py-2 text-sm font-medium", ASSESSMENT_STYLE[category])}>
                {r.assessment.summary}
              </p>
            )}
            <ul className="list-disc space-y-1.5 pl-4 text-sm leading-relaxed text-foreground/90">
              {(r.observations ?? []).map((o) => (
                <li key={o}>{o}</li>
              ))}
            </ul>
            {r.description && (
              <div className="rounded-lg bg-muted/50 p-3">
                <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
                  General description
                </p>
                <p className="text-sm leading-relaxed">{r.description}</p>
                <p className="mt-1 text-[11px] text-muted-foreground">Automated visual description, not a diagnostic reading.</p>
              </div>
            )}
            <div className="flex flex-wrap gap-2">
              <Button
                variant={open ? "secondary" : "default"}
                aria-expanded={open}
                onClick={() => {
                  setOpen((o) => !o);
                  if (!open && !selected && items.length) setSelected(items[0]);
                }}
              >
                <Crosshair /> Evidence {items.length > 0 && `(${items.length})`}
              </Button>
              {user?.role === "admin" && (
                <Button variant="ghost" size="sm" render={<Link href={`/technical/${analysis.id}`} />}>
                  <Cpu /> Technical details
                </Button>
              )}
            </div>
            {open && <EvidencePanel items={items} selected={selected?.key ?? null} onSelect={setSelected} />}
          </CardContent>
        </Card>
        <QualityCard items={r.quality_report} />
      </div>
    </div>
  );
}

function AnalysisSection() {
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  return (
    <>
      <PageHeader
        icon={ScanSearch}
        title="Image Analysis"
        description="A description of the selected image: what is shown, the structures that can be identified and any outlined abnormality."
        actions={<StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />}
      />
      {!studyId ? (
        <EmptyState icon={ScanSearch} title="Select a study">
          Choose any study from the Image Library above to describe it.
        </EmptyState>
      ) : state.analysis && study ? (
        <Workspace key={state.analysis.id} analysis={state.analysis} study={study} />
      ) : (
        <AnalysisProgress state={state} />
      )}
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
