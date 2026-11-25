"use client";

import { BadgeCheck, ChevronDown, Crosshair, ExternalLink, FileText, History, MapPinOff, MessagesSquare, Siren, Stethoscope } from "lucide-react";
import Link from "next/link";
import { Suspense, useReducer, useState } from "react";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { EmptyState, Notice, PageHeader, Pill, UrgencyBadge } from "@/components/medvision/primitives";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { BatchPanel } from "@/components/medvision/batch-panel";
import { SectionHistory } from "@/components/medvision/section-history";
import { useCan } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { Analysis, DiagnosisAbnormality, DiagnosisCard, DiagnosisView } from "@/lib/types";
import { cn } from "@/lib/utils";

const BANNER: Record<string, string> = {
  normal: "border-st-confirmed/30 bg-st-confirmed/8 text-st-confirmed",
  indeterminate: "border-st-indeterminate/30 bg-st-indeterminate/8 text-st-indeterminate",
  abnormal: "border-st-suspected/35 bg-st-suspected/8 text-st-suspected",
  not_assessed: "border-border bg-muted/40 text-muted-foreground",
};

function FindingCard({
  d,
  active,
  selected,
  onSelect,
}: {
  d: DiagnosisCard;
  active: boolean;
  selected: string | null;
  onSelect: (card: DiagnosisCard, a: DiagnosisAbnormality | null) => void;
}) {
  const [open, setOpen] = useState(false);
  const main = d.abnormalities.find((a) => a.id === d.main_abnormality_id) ?? d.abnormalities[0];
  const explanation = d.explanation || d.info?.definition || "";
  return (
    <Card className={cn(d.urgency === "urgent" && "border-st-urgent/40", active && "ring-2 ring-primary/40")}>
      <CardContent className="space-y-3">
        <button type="button" className="flex w-full flex-wrap items-center gap-1.5 text-left" onClick={() => onSelect(d, main ?? null)}>
          <h3 className="mr-auto text-[15px] font-semibold">{d.label}</h3>
          {d.status === "indeterminate" && <Pill className="text-st-indeterminate">indeterminate</Pill>}
          {d.confirmed && (
            <Pill className="border-st-confirmed/35 text-st-confirmed">
              <BadgeCheck className="size-3" /> clinician-confirmed
            </Pill>
          )}
          <UrgencyBadge urgency={d.urgency} basis={d.urgency_basis} />
        </button>
        {explanation && (
          <div>
            <p className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">Clinical interpretation</p>
            <p className="text-sm leading-relaxed text-foreground/85">{explanation}</p>
          </div>
        )}
        {d.characteristics.length > 0 && (
          <div>
            <p className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
              {main ? "Imaging characteristics (measured on this image)" : "Location"}
            </p>
            <ul className="space-y-0.5 text-xs text-foreground/80">
              {d.characteristics.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </div>
        )}
        {d.typical_appearance && (
          <div>
            <p className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">Typical appearance</p>
            <p className="text-xs leading-relaxed text-foreground/80">
              {d.typical_appearance} <span className="text-muted-foreground">(general description of this finding type, not measured on this image)</span>
            </p>
          </div>
        )}
        {!main && (
          <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
            <MapPinOff className="mt-0.5 size-3.5 shrink-0" /> {d.localization_note}
          </p>
        )}
        <Button size="sm" variant={open ? "secondary" : "outline"} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          <Crosshair /> Evidence {d.abnormalities.length > 1 && `(${d.abnormalities.length} regions)`}
          <ChevronDown className={cn("transition-transform", open && "rotate-180")} />
        </Button>
        {open && (
          <div className="space-y-3">
            {d.abnormalities.length > 0 && (
              <ul className="space-y-1" role="listbox" aria-label={`Regions of ${d.label}`}>
                {d.abnormalities.map((a) => (
                  <li key={a.id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={a.id === selected}
                      onClick={() => onSelect(d, a)}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-sm transition-colors hover:bg-muted",
                        a.id === selected && "border-primary bg-primary/8",
                      )}
                    >
                      <Crosshair className={cn("size-4 shrink-0", a.id === selected ? "text-primary" : "text-muted-foreground")} />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-medium">{a.label}</span>
                        <span className="block truncate text-[11px] text-muted-foreground">
                          {[a.location, a.size].filter(Boolean).join(" · ")}
                        </span>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {d.info && (
              <div className="space-y-1.5 text-xs leading-relaxed">
                <p>
                  <span className="font-medium">How it looks on imaging. </span>
                  {d.info.appearance}
                </p>
                <p>
                  <span className="font-medium">Clinical significance. </span>
                  {d.info.significance}
                </p>
                <ul className="space-y-0.5 text-[11px] text-muted-foreground">
                  {d.info.references.map((r) => (
                    <li key={r.url}>
                      <a href={r.url} target="_blank" rel="noreferrer" className="hover:text-primary">
                        {r.citation}
                        <ExternalLink className="ml-1 inline size-3 -translate-y-px" />
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function Workspace({ analysis, studyId }: { analysis: Analysis; studyId: string }) {
  const can = useCan();
  const { data: view, error } = useApi<DiagnosisView>(`/analyses/${analysis.id}/diagnosis`);
  const [choice, setChoice] = useState<{ card: string; region: string | null } | null>(null);
  if (error) return <Notice tone="danger" title="Could not load the findings">{error}</Notice>;
  if (!view) return <Skeleton className="h-[600px] rounded-xl" />;
  const first = view.diagnoses[0];
  const activeCard = view.diagnoses.find((d) => d.id === choice?.card) ?? first;
  const regionId = choice ? choice.region : (first?.main_abnormality_id ?? null);
  const region = activeCard?.abnormalities.find((a) => a.id === regionId) ?? null;
  const category = view.assessment.category;

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_460px]">
      <div className="min-w-0 space-y-3">
        <StudyViewer
          analysis={analysis}
          activeKey={region?.id ?? null}
          title={region ? `${activeCard?.label}: ${region.label}${region.location ? ` · ${region.location}` : ""}` : view.study.title}
          height={620}
        />
        {view.warnings.length > 0 && <Notice tone="warn">{view.warnings.join(" ")}</Notice>}
      </div>
      <div className="min-w-0 space-y-3">
        {!view.supported ? (
          <Notice tone="info" title="No disease assessment for this type of image">
            {view.unsupported_reason} The image is described in Image Analysis.
          </Notice>
        ) : (
          <p className={cn("rounded-lg border px-3 py-2 text-sm font-medium", BANNER[category])}>
            {view.no_abnormality
              ? `${view.assessment.summary || "No abnormality identified by the available analysis."} This does not rule out disease; clinical assessment remains essential.`
              : view.assessment.summary || "Abnormality identified."}
          </p>
        )}
        {view.diagnoses.map((d) => (
          <FindingCard
            key={d.id}
            d={d}
            active={view.diagnoses.length > 1 && d.id === activeCard?.id}
            selected={d.id === activeCard?.id ? regionId : null}
            onSelect={(card, a) => setChoice({ card: card.id, region: a?.id ?? null })}
          />
        ))}
        {view.supported && view.negatives.length > 0 && (
          <p className="text-xs text-muted-foreground">
            Not identified: {view.negatives.map((n) => n.label.toLowerCase()).join(", ")}.
          </p>
        )}
        {view.supported && view.not_assessed && (
          <p className="text-xs text-muted-foreground">
            <span className="font-medium text-foreground/80">Not assessed:</span> {view.not_assessed}. Their validated accuracy was below MedVision&apos;s
            reporting standard, so the absence of these findings here is not a negative result.
          </p>
        )}
        <div className="flex flex-wrap gap-2 pt-1">
          {can("reports.view") && (
            <Button size="sm" variant="outline" render={<Link href={`/reports?study=${studyId}`} />}>
              <FileText /> Report
            </Button>
          )}
          {can("assistant.use") && (
            <Button size="sm" variant="outline" render={<Link href={`/ask?study=${studyId}`} />}>
              <MessagesSquare /> Ask about this image
            </Button>
          )}
          {can("treatment.view") && (
            <Button size="sm" variant="outline" render={<Link href={`/treatment?study=${studyId}`} />}>
              <Stethoscope /> Clinical management
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

function Diagnosis() {
  const can = useCan();
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const [historyKey, refreshHistory] = useReducer((n: number) => n + 1, 0);
  return (
    <>
      <PageHeader
        icon={Crosshair}
        title="Disease Diagnosis"
        description="Diseases and abnormalities supported by the selected image, each with a short explanation, its visible characteristics and the affected region highlighted."
        actions={
          <>
            {can("analysis.run") && (
              <BatchPanel
                kind="diagnosis"
                label="Run Disease Diagnosis for Selected Studies"
                description="Each selected study is analysed by the diagnostic workflow for its own modality, body part and specimen. Studies without a validated diagnostic model are skipped with the reason; current results are reused."
                review={(it) => `/diagnosis?study=${it.study_id}`}
                onProgress={refreshHistory}
              />
            )}
            <Button variant="outline" render={<Link href="/diagnosis/history" />}>
              <History /> Diagnosis History
            </Button>
            <StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />
            <Button variant="outline" render={<Link href="/urgent-studies" />}>
              <Siren /> Urgent Studies
            </Button>
          </>
        }
      />
      {!studyId ? (
        <EmptyState icon={Crosshair} title="Select a study">
          Choose any study from the Image Library above.
        </EmptyState>
      ) : state.analysis ? (
        <Workspace key={state.analysis.id} analysis={state.analysis} studyId={studyId} />
      ) : (
        <AnalysisProgress state={state} />
      )}
      <SectionHistory section="diagnosis" refreshKey={historyKey} studyId={studyId || undefined} />
    </>
  );
}

export default function DiagnosisPage() {
  return (
    <Suspense>
      <Diagnosis />
    </Suspense>
  );
}
