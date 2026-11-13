"use client";

import { CircleCheck, CircleHelp, CircleX, Cpu, LoaderCircle, RotateCcw } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { EvidenceViewer } from "@/components/medvision/evidence-viewer";
import { ImageViewer, type ViewerHandle } from "@/components/medvision/image-viewer";
import { fmtDate, JobStatus, ModalityBadge, Notice, PageHeader, Pill } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { useApi, usePolling } from "@/lib/hooks";
import type { Analysis, EvidenceItem, Finding, Study } from "@/lib/types";

function ReviewButtons({ analysisId, f, onDone }: { analysisId: string; f: Finding; onDone: () => void }) {
  async function decide(decision: "confirmed" | "rejected" | "uncertain") {
    try {
      await api(`/analyses/${analysisId}/reviews`, { method: "POST", json: { finding_id: f.id, decision, note: "" } });
      toast.success(`Recorded: ${decision}`);
      onDone();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  return (
    <div className="flex gap-1">
      <Button size="icon-xs" variant="ghost" aria-label="Confirm" title="Confirm" onClick={() => void decide("confirmed")}>
        <CircleCheck className="text-st-confirmed" />
      </Button>
      <Button size="icon-xs" variant="ghost" aria-label="Reject" title="Reject" onClick={() => void decide("rejected")}>
        <CircleX className="text-st-rejected" />
      </Button>
      <Button size="icon-xs" variant="ghost" aria-label="Uncertain" title="Uncertain" onClick={() => void decide("uncertain")}>
        <CircleHelp />
      </Button>
    </div>
  );
}

function RawOutputs({ analysis, onReviewed }: { analysis: Analysis; onReviewed: () => void }) {
  const r = analysis.result!;
  return (
    <div className="space-y-3">
      {r.assessment && (
        <div className="rounded-lg border p-3 text-xs">
          <p className="font-medium">
            Overall assessment: {r.assessment.category}
            {r.assessment.probability != null && ` (p = ${r.assessment.probability.toFixed(3)})`}
          </p>
          <p className="mt-1 text-muted-foreground">{r.assessment.basis}</p>
        </div>
      )}
      <div className="divide-y rounded-lg border">
        {r.findings.map((f) => {
          const rv = analysis.reviews?.[f.id];
          return (
            <div key={f.id} className="flex items-start gap-2 px-3 py-2 text-xs">
              <div className="min-w-0 flex-1">
                <p className="font-medium">
                  {f.label} <span className="font-normal text-muted-foreground">· {f.status}</span>
                  {f.exploratory && <span className="font-normal text-muted-foreground"> · raw label score (not shown to users)</span>}
                </p>
                <p className="font-mono text-[11px] text-muted-foreground">
                  {f.model_id}
                  {f.score != null && ` · score ${f.score.toFixed(3)}`}
                  {f.threshold != null && ` / thr ${f.threshold.toFixed(3)}`}
                </p>
                {f.validation && <p className="text-[11px] text-muted-foreground">{f.validation}</p>}
                {rv && (
                  <p className="text-[11px]">
                    Review: {rv.decision} by {rv.reviewer} ({fmtDate(rv.at)})
                  </p>
                )}
              </div>
              {f.primary && f.status !== "not_detected" && <ReviewButtons analysisId={analysis.id} f={f} onDone={onReviewed} />}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function TechnicalPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { user } = useAuth();
  const { data: polled, reload } = usePolling<Analysis>(`/analyses/${id}`);
  const analysis = polled;
  const { data: study } = useApi<Study>(analysis ? `/studies/${analysis.study_id}` : null);
  const [tab, setTab] = useState("raw");

  const viewer = useRef<ViewerHandle>(null);
  const [pendingFocus, setPendingFocus] = useState<string | null>(null);
  const [seriesIdx, setSeriesIdx] = useState<string | null>(null);

  const r = analysis?.result;
  const seriesWithLocs = useMemo(() => {
    if (!study || !r) return [];
    const ids = new Set([...(r.localizations ?? []).map((l) => l.series_id), ...(r.findings ?? []).map((f) => f.series_id)]);
    const withData = study.series.filter((s) => ids.has(s.id));
    return withData.length ? withData : study.series;
  }, [study, r]);
  const series = seriesWithLocs.find((s) => s.id === seriesIdx) ?? seriesWithLocs[0];

  if (user && user.role !== "admin")
    return (
      <Notice tone="warn" title="Administrators only">
        Technical diagnostics are available to administrators.
      </Notice>
    );
  if (!analysis) return <Skeleton className="h-[640px] rounded-xl" />;

  const focusLoc = (locId: string) => {
    const loc = r?.localizations.find((l) => l.id === locId);
    if (loc && loc.series_id !== series?.id) {
      setPendingFocus(locId); // the new series' viewer mounts focused on it
      setSeriesIdx(loc.series_id);
    } else viewer.current?.focus(locId);
  };
  const showOnImage = (item: EvidenceItem) => item.locator?.localization_ids[0] && focusLoc(item.locator.localization_ids[0]);

  async function rerun(force: boolean) {
    try {
      const a = await api<Analysis>(`/studies/${analysis!.study_id}/analyses`, { method: "POST", json: { force } });
      router.push(`/analysis/${a.id}`);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  const urgent = r?.findings?.filter((f) => f.urgency === "urgent" && f.status !== "not_detected") ?? [];
  const done = analysis.status === "completed";

  return (
    <>
      <PageHeader
        icon={Cpu}
        title={`Technical diagnostics · ${study?.title ?? "analysis"}`}
        description={
          <span className="flex flex-wrap items-center gap-2">
            {study && <ModalityBadge code={study.modality} />}
            <JobStatus status={analysis.status} progress={analysis.progress} />
            <span>started {fmtDate(analysis.created_at)}</span>
            {analysis.runtime_ms > 0 && <span>· {(analysis.runtime_ms / 1000).toFixed(1)} s</span>}
          </span>
        }
      />

      {analysis.status === "failed" && (
        <Notice tone="danger" title="Analysis failed" className="mb-4">
          {analysis.error}
          <div className="mt-2">
            <Button size="sm" variant="outline" onClick={() => void rerun(false)}>
              <RotateCcw /> Retry
            </Button>
          </div>
        </Notice>
      )}
      {!done && analysis.status !== "failed" && (
        <Card className="mb-4">
          <CardContent className="flex items-center gap-3 py-2 text-sm">
            <LoaderCircle className="size-5 animate-spin text-primary" />
            <div>
              <p className="font-medium" aria-live="polite">
                {analysis.status === "queued" ? "Queued — waiting for the imaging worker…" : `Running: ${analysis.progress || "starting"}…`}
              </p>
              <p className="text-xs text-muted-foreground">
                Modality validation → {study?.modality ?? ""} model(s) → evidence assembly. The page updates by itself;
                volumes can take a minute.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
      {done && r && !r.supported && (
        <Notice tone="warn" title="No diagnostic output for this study" className="mb-4">
          <p>{r.unsupported_reason}</p>
          <div className="mt-2 flex gap-2">
            <Button size="sm" variant="outline" render={<Link href={`/library/${analysis.study_id}`} />}>
              Review study
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                if (
                  confirm(
                    "Force analysis despite the validation failure? Results will be flagged as outside the validated scope.",
                  )
                )
                  void rerun(true);
              }}
            >
              Force run anyway
            </Button>
          </div>
        </Notice>
      )}
      {urgent.length > 0 && (
        <Notice tone="danger" title="Potentially urgent finding — immediate clinician review recommended" className="mb-4">
          {urgent.map((f) => (
            <p key={f.id}>
              <b>{f.label}</b>: {f.urgency_basis}
            </p>
          ))}
        </Notice>
      )}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_440px]">
        <div className="min-w-0 space-y-3">
          {seriesWithLocs.length > 1 && (
            <div className="flex flex-wrap gap-1.5">
              {seriesWithLocs.map((s) => (
                <Button
                  key={s.id}
                  size="sm"
                  variant={s.id === series?.id ? "secondary" : "ghost"}
                  onClick={() => setSeriesIdx(s.id)}
                >
                  {s.label}
                </Button>
              ))}
            </div>
          )}
          {series && (
            <ImageViewer
              key={series.id}
              seriesId={series.id}
              analysisId={done ? analysis.id : undefined}
              layers={done ? (r?.localizations ?? []).filter((l) => l.series_id === series.id) : []}
              ref={viewer}
              initialFocus={pendingFocus}
              title={series.label}
              height={640}
            />
          )}
          {done && r && r.warnings.length > 0 && (
            <Notice tone="warn" title="Warnings">
              <ul className="list-disc space-y-0.5 pl-4">
                {r.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </Notice>
          )}
        </div>

        <Card className="min-w-0 self-start">
          <CardContent className="pt-0">
            <Tabs value={tab} onValueChange={(v) => setTab(String(v))}>
              <TabsList className="w-full">
                <TabsTrigger value="raw">Outputs &amp; review</TabsTrigger>
                <TabsTrigger value="quality">Image quality</TabsTrigger>
                <TabsTrigger value="models">Models &amp; evidence</TabsTrigger>
              </TabsList>
              <TabsContent value="raw" className="pt-3">
                {done && r ? <RawOutputs analysis={analysis} onReviewed={reload} /> : <Skeleton className="h-40" />}
                {done && r && r.measurements.length > 0 && (
                  <div className="mt-3 divide-y rounded-lg border">
                    {r.measurements.map((m) => (
                      <div key={`${m.name}-${m.finding_id}`} className="flex justify-between gap-3 px-3 py-1.5 text-xs">
                        <span>{m.name}</span>
                        <span className="font-mono">
                          {m.value} {m.unit}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </TabsContent>
              <TabsContent value="models" className="space-y-3 pt-3">
                <p className="text-[11px] text-muted-foreground">
                  Transparency information: which analysis components ran, how the image type was checked, and the raw
                  outputs behind the findings (including explanatory heatmaps, which are not locations).
                </p>
                <EvidenceViewer items={r?.evidence ?? []} onShowOnImage={showOnImage} />
                {r?.modality && (
                  <div className="rounded-lg border p-3">
                    <p className="mb-2 text-xs font-medium">
                      Modality validation (BiomedCLIP zero-shot) ·{" "}
                      {r.modality.clip_agrees ? (
                        <span className="text-st-confirmed">agrees with {r.modality.resolved}</span>
                      ) : (
                        <span className="text-st-suspected">disagrees with {r.modality.resolved}</span>
                      )}
                    </p>
                    {r.modality.clip_ranking.map(([code, p]) => (
                      <div key={code} className="flex items-center gap-2 text-xs">
                        <span className="w-14 font-mono">{code}</span>
                        <div className="h-1.5 flex-1 rounded-full bg-muted">
                          <div className="h-full rounded-full bg-primary" style={{ width: `${p * 100}%` }} />
                        </div>
                        <span className="w-12 text-right font-mono">{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                    <p className="mt-2 text-[11px] text-muted-foreground">
                      Validates the declared modality and flags non-medical images; it never selects a diagnostic model.
                    </p>
                  </div>
                )}
                {r?.models.map((m) => (
                  <div key={m.model_id + m.series_ids.join()} className="rounded-lg border p-3 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">{m.name}</span>
                      <Pill className="font-mono">
                        <Cpu className="size-3" /> {m.device}
                      </Pill>
                    </div>
                    <p className="mt-1 text-muted-foreground">{m.task}</p>
                    <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                      {m.version} · {m.runtime_ms.toFixed(0)} ms
                      {m.peak_vram_mb ? ` · peak ${m.peak_vram_mb.toFixed(0)} MB VRAM` : ""}
                      {m.config?.patch ? ` · window ${(m.config.patch as number[]).join("×")}` : ""}
                    </p>
                  </div>
                ))}
                {r && (
                  <div>
                    <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                      Software limitations
                    </h3>
                    <ul className="list-disc space-y-1 pl-4 text-xs text-muted-foreground">
                      {r.limitations.map((l) => (
                        <li key={l}>{l}</li>
                      ))}
                    </ul>
                  </div>
                )}
                <Button size="sm" variant="link" render={<Link href="/settings#models" />}>
                  Model cards and validation results →
                </Button>
              </TabsContent>
              <TabsContent value="quality" className="space-y-3 pt-3">
                {r &&
                  Object.entries(r.quality).map(([sid, q]) => (
                    <div key={sid} className="rounded-lg border p-3 text-xs">
                      <p className="mb-1 font-medium">{study?.series.find((s) => s.id === sid)?.label ?? sid}</p>
                      {(q.issues ?? []).length ? (
                        <ul className="list-disc pl-4 text-st-suspected">
                          {q.issues!.map((i) => (
                            <li key={i}>{i}</li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-st-confirmed">No technical quality issues flagged.</p>
                      )}
                      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-muted-foreground">
                        {Object.entries(q)
                          .filter(([k]) => !["issues", "method", "adequate", "kind"].includes(k))
                          .map(([k, v]) => (
                            <div key={k} className="contents">
                              <dt>{k.replace(/_/g, " ")}</dt>
                              <dd className="font-mono">{Array.isArray(v) ? v.join(" × ") : String(v)}</dd>
                            </div>
                          ))}
                      </dl>
                      <p className="mt-2 text-[11px] text-muted-foreground">{q.method}</p>
                    </div>
                  ))}
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>
      </div>
    </>
  );
}
