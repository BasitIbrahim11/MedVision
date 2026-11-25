"use client";

import {
  BadgeCheck,
  CircleCheck,
  CircleHelp,
  CircleX,
  Cpu,
  Crosshair,
  FileText,
  History,
  ListChecks,
  MapPinOff,
  RotateCcw,
} from "lucide-react";
import Link from "next/link";
import { useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Analysis, DiagnosisCard, DiagnosisView, EvidenceItem, ImageDescription, Report, Study } from "@/lib/types";
import { cn } from "@/lib/utils";
import { EvidenceViewer } from "./evidence-viewer";
import { ImageViewer, type ViewerHandle } from "./image-viewer";
import { fmtDate, JobStatus, Notice, Pill, UrgencyBadge } from "./primitives";
import { useCan } from "./providers";

interface HistoryRow {
  at: string;
  reviewer: string;
  finding: string;
  finding_id: string;
  decision: "confirmed" | "rejected" | "uncertain";
}

const DECISION: Record<string, [string, string]> = {
  confirmed: ["Clinician-confirmed", "border-st-confirmed/35 bg-st-confirmed/10 text-st-confirmed"],
  rejected: ["Rejected by clinician", "border-st-rejected/35 bg-st-rejected/10 text-st-rejected"],
  uncertain: ["Marked uncertain", "border-st-indeterminate/35 text-st-indeterminate"],
  pending: ["Awaiting review", "border-st-suspected/35 text-st-suspected"],
};

function ReviewState({ state }: { state: string }) {
  const [label, style] = DECISION[state] ?? DECISION.pending;
  return <Pill className={style}>{label}</Pill>;
}

/** Confirm / reject / uncertain for one AI finding. AI output is never shown as confirmed without this action. */
function ReviewControls({ analysisId, findingId, onDone }: { analysisId: string; findingId: string; onDone: () => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  async function decide(decision: "confirmed" | "rejected" | "uncertain") {
    setBusy(true);
    try {
      await api(`/analyses/${analysisId}/reviews`, { method: "POST", json: { finding_id: findingId, decision, note } });
      toast.success(`Review recorded: ${decision}`);
      setNote("");
      onDone();
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="space-y-2 rounded-lg border border-dashed p-2.5">
      <Textarea value={note} onChange={(e) => setNote(e.target.value)} placeholder="Review note (optional)" className="min-h-12 text-xs" />
      <div className="flex flex-wrap gap-1.5">
        <Button size="sm" variant="outline" disabled={busy} onClick={() => void decide("confirmed")}>
          <CircleCheck className="text-st-confirmed" /> Confirm
        </Button>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => void decide("rejected")}>
          <CircleX className="text-st-rejected" /> Reject
        </Button>
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => void decide("uncertain")}>
          <CircleHelp /> Uncertain
        </Button>
      </div>
    </div>
  );
}

function FindingCard({
  d,
  analysisId,
  canReview,
  onFocus,
  onReviewed,
}: {
  d: DiagnosisCard;
  analysisId: string;
  canReview: boolean;
  onFocus: (locId: string) => void;
  onReviewed: () => void;
}) {
  const t = d.technical;
  return (
    <div className={cn("space-y-2.5 rounded-xl border p-3", d.urgency === "urgent" && "border-st-urgent/40")}>
      <div className="flex flex-wrap items-center gap-1.5">
        <h3 className="mr-auto text-sm font-semibold">{d.label}</h3>
        <Pill className="text-muted-foreground capitalize">{d.status.replace("_", " ")}</Pill>
        <ReviewState state={d.state} />
        <UrgencyBadge urgency={d.urgency} basis={d.urgency_basis} />
      </div>
      {d.explanation && <p className="text-xs leading-relaxed text-foreground/85">{d.explanation}</p>}
      {d.characteristics.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-xs text-muted-foreground">
          {d.characteristics.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      )}
      {d.abnormalities.length ? (
        <div className="flex min-w-0 flex-col gap-1.5">
          {d.abnormalities.map((a) => {
            const text = [a.location || a.label, a.size].filter(Boolean).join(" · ");
            return (
              <Button
                key={a.id}
                size="xs"
                variant="outline"
                title={text}
                className="h-auto w-full min-w-0 justify-start py-1.5 text-left whitespace-normal"
                onClick={() => onFocus(a.localization_id)}
              >
                <Crosshair className="mt-0.5 shrink-0 self-start" />
                <span className="min-w-0 break-words">
                  <span className="font-medium">{a.location || a.label}</span>
                  {a.size && <span className="text-muted-foreground"> · {a.size}</span>}
                </span>
              </Button>
            );
          })}
        </div>
      ) : (
        <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
          <MapPinOff className="mt-0.5 size-3.5 shrink-0" /> {d.localization_note || "No localised region."}
        </p>
      )}
      {t && (
        <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-0.5 rounded-lg bg-muted/40 p-2 text-[11px]">
          <dt className="text-muted-foreground">Component</dt>
          <dd className="font-mono">{t.component}</dd>
          {t.score !== null && (
            <>
              <dt className="text-muted-foreground">Score / threshold</dt>
              <dd className="font-mono">
                {t.score.toFixed(3)}
                {t.threshold !== null && ` / ${t.threshold.toFixed(3)}`} {t.calibrated ? "(calibrated)" : "(not calibrated)"}
              </dd>
            </>
          )}
          {t.validation && (
            <>
              <dt className="text-muted-foreground">Validation</dt>
              <dd>{t.validation}</dd>
            </>
          )}
        </dl>
      )}
      {d.review && (
        <p className="text-[11px] text-muted-foreground">
          Last review: {d.review.decision} by {d.review.reviewer} ({fmtDate(d.review.at)}){d.review.note && ` — “${d.review.note}”`}
        </p>
      )}
      {canReview && d.status !== "not_detected" && d.finding_ids[0] && (
        <ReviewControls analysisId={analysisId} findingId={d.finding_ids[0]} onDone={onReviewed} />
      )}
    </div>
  );
}

/**
 * Detailed technical review of one study's analysis: image with localisation, structured findings with clinician
 * review, anatomical observations, technical details, and the review and sign-off history.
 */
export function FindingsReview({
  analysis,
  study,
  onRerun,
}: {
  analysis: Analysis;
  study: Study;
  onRerun: () => void;
}) {
  const can = useCan();
  const canReview = can("findings.review");
  const { data: view, reload: reloadView } = useApi<DiagnosisView>(`/analyses/${analysis.id}/diagnosis?technical=true`);
  const { data: desc } = useApi<ImageDescription>(`/analyses/${analysis.id}/description`);
  const { data: history, reload: reloadHistory } = useApi<HistoryRow[]>(`/analyses/${analysis.id}/reviews/history`);
  const { data: reports } = useApi<Report[]>(`/reports?study_id=${study.id}`);
  const viewer = useRef<ViewerHandle>(null);
  const [pendingFocus, setPendingFocus] = useState<string | null>(null);
  const [seriesSel, setSeriesSel] = useState<string | null>(null);
  const r = analysis.result!;

  const seriesWithLocs = useMemo(() => {
    const ids = new Set([...r.localizations.map((l) => l.series_id), ...r.findings.map((f) => f.series_id)]);
    const withData = study.series.filter((s) => ids.has(s.id));
    return withData.length ? withData : study.series;
  }, [study, r]);
  const series = seriesWithLocs.find((s) => s.id === seriesSel) ?? seriesWithLocs[0];

  const focus = (locId: string) => {
    const loc = r.localizations.find((l) => l.id === locId);
    if (loc && loc.series_id !== series?.id) {
      setPendingFocus(locId);
      setSeriesSel(loc.series_id);
    } else viewer.current?.focus(locId);
  };
  const showOnImage = (item: EvidenceItem) => item.locator?.localization_ids[0] && focus(item.locator.localization_ids[0]);
  const reviewed = () => {
    reloadView();
    reloadHistory();
  };

  async function rerun(force: boolean) {
    try {
      await api(`/studies/${study.id}/analyses`, { method: "POST", json: { force } });
      toast.success("Analysis restarted");
      onRerun();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  const cards = view?.diagnoses ?? [];
  const pending = cards.filter((d) => d.status !== "not_detected" && d.state === "pending").length;

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_480px]">
      <div className="min-w-0 space-y-3 xl:sticky xl:top-20 xl:self-start">
        {seriesWithLocs.length > 1 && (
          <div className="flex flex-wrap gap-1.5">
            {seriesWithLocs.map((s) => (
              <Button key={s.id} size="sm" variant={s.id === series?.id ? "secondary" : "ghost"} onClick={() => setSeriesSel(s.id)}>
                {s.label}
              </Button>
            ))}
          </div>
        )}
        {series && (
          <ImageViewer
            key={series.id}
            seriesId={series.id}
            analysisId={analysis.id}
            layers={r.localizations.filter((l) => l.series_id === series.id)}
            ref={viewer}
            initialFocus={pendingFocus}
            title={study.title}
            height={640}
          />
        )}
        {r.warnings.length > 0 && (
          <Notice tone="warn" title="Warnings">
            <ul className="list-disc space-y-0.5 pl-4">
              {r.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </Notice>
        )}
        {!r.supported && (
          <Notice tone="warn" title="No diagnostic output for this study">
            <p>{r.unsupported_reason}</p>
            {canReview && (
              <Button
                size="sm"
                variant="outline"
                className="mt-2"
                onClick={() => {
                  if (confirm("Force analysis despite the validation failure? Results will be flagged as outside the validated scope."))
                    void rerun(true);
                }}
              >
                <RotateCcw /> Force run anyway
              </Button>
            )}
          </Notice>
        )}
      </div>

      <Card className="min-w-0 self-start">
        <CardContent>
          <Tabs defaultValue="findings">
            <TabsList className="w-full">
              <TabsTrigger value="findings">Findings</TabsTrigger>
              <TabsTrigger value="anatomy">Anatomy</TabsTrigger>
              <TabsTrigger value="technical">Technical</TabsTrigger>
              <TabsTrigger value="history">History</TabsTrigger>
            </TabsList>

            <TabsContent value="findings" className="space-y-3 pt-3">
              {!view ? (
                <Skeleton className="h-48" />
              ) : (
                <>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-medium">Review status:</span>
                    {pending ? (
                      <Pill className="border-st-suspected/35 text-st-suspected">{pending} finding(s) awaiting review</Pill>
                    ) : (
                      <Pill className="border-st-confirmed/35 text-st-confirmed">
                        <BadgeCheck className="size-3" /> All findings reviewed
                      </Pill>
                    )}
                    {!canReview && <span className="text-muted-foreground">Read-only: your role cannot record reviews.</span>}
                  </div>
                  {r.assessment && (
                    <p className="rounded-lg border px-3 py-2 text-xs">
                      <span className="font-medium">Overall assessment: {view.assessment.summary}</span>
                      {r.assessment.basis && <span className="mt-0.5 block text-muted-foreground">{r.assessment.basis}</span>}
                    </p>
                  )}
                  {cards.length ? (
                    cards.map((d) => (
                      <FindingCard key={d.id} d={d} analysisId={analysis.id} canReview={canReview} onFocus={focus} onReviewed={reviewed} />
                    ))
                  ) : (
                    <p className="text-sm text-muted-foreground">No finding was produced for this image.</p>
                  )}
                </>
              )}
            </TabsContent>

            <TabsContent value="anatomy" className="space-y-3 pt-3">
              {!desc ? (
                <Skeleton className="h-40" />
              ) : (
                <>
                  <ul className="list-disc space-y-1 pl-4 text-sm leading-relaxed">
                    {desc.observations.map((o) => (
                      <li key={o}>{o}</li>
                    ))}
                  </ul>
                  {desc.structures.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {desc.structures.map((s) => (
                        <Button key={s.id} size="xs" variant="outline" onClick={() => focus(s.localization_id)}>
                          {s.name}
                        </Button>
                      ))}
                    </div>
                  )}
                  {r.measurements.length > 0 && (
                    <div className="divide-y rounded-lg border">
                      {r.measurements.map((m) => (
                        <div key={`${m.name}-${m.finding_id}`} className="flex justify-between gap-3 px-3 py-1.5 text-xs" title={m.method}>
                          <span>{m.name}</span>
                          <span className="font-mono">
                            {m.value} {m.unit}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                  {desc.quality.map((q) => (
                    <p key={q.aspect} className="text-xs">
                      <span className="font-medium">{q.aspect}</span> ({q.rating}): <span className="text-muted-foreground">{q.text}</span>
                    </p>
                  ))}
                </>
              )}
            </TabsContent>

            <TabsContent value="technical" className="space-y-3 pt-3">
              <p className="text-[11px] text-muted-foreground">
                Which analysis components ran, how the image type was checked, raw outputs and evidence (explanatory heatmaps are
                not locations).
              </p>
              {r.findings.some((f) => f.exploratory) && (
                <div className="divide-y rounded-lg border">
                  {r.findings
                    .filter((f) => f.exploratory)
                    .map((f) => (
                      <div key={f.id} className="flex justify-between gap-3 px-3 py-1.5 text-[11px]">
                        <span>{f.label} (raw label score, not shown to users)</span>
                        <span className="font-mono">{f.score?.toFixed(3)}</span>
                      </div>
                    ))}
                </div>
              )}
              <div className="rounded-lg border p-3">
                <p className="mb-2 text-xs font-medium">
                  Modality validation (BiomedCLIP) ·{" "}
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
              </div>
              {r.models.map((m) => (
                <div key={m.model_id + m.series_ids.join()} className="rounded-lg border p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium">{m.name}</span>
                    <Pill className="font-mono">
                      <Cpu className="size-3" /> {m.device}
                    </Pill>
                  </div>
                  <p className="mt-1 text-muted-foreground">{m.task}</p>
                  <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                    {m.version} · {m.runtime_ms.toFixed(0)} ms{m.peak_vram_mb ? ` · peak ${m.peak_vram_mb.toFixed(0)} MB VRAM` : ""}
                  </p>
                </div>
              ))}
              <EvidenceViewer items={r.evidence ?? []} onShowOnImage={showOnImage} />
              <ul className="list-disc space-y-1 pl-4 text-xs text-muted-foreground">
                {r.limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
              <p className="text-[11px] text-muted-foreground">
                Analysis {analysis.id.slice(0, 8)} · completed {fmtDate(analysis.completed_at)} · {(analysis.runtime_ms / 1000).toFixed(1)} s
              </p>
            </TabsContent>

            <TabsContent value="history" className="space-y-4 pt-3">
              <div>
                <h3 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                  <History className="size-3.5" /> Review history
                </h3>
                {!history?.length ? (
                  <p className="text-sm text-muted-foreground">No review has been recorded for this analysis.</p>
                ) : (
                  <ol className="space-y-1.5">
                    {history.map((h, i) => (
                      <li key={i} className="flex flex-wrap items-center gap-2 text-xs">
                        <ReviewState state={h.decision} />
                        <span className="font-medium">{h.finding}</span>
                        <span className="text-muted-foreground">
                          by {h.reviewer} · {fmtDate(h.at)}
                        </span>
                      </li>
                    ))}
                  </ol>
                )}
              </div>
              <div>
                <h3 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                  <FileText className="size-3.5" /> Reports and sign-off
                </h3>
                {!reports?.length ? (
                  <p className="text-sm text-muted-foreground">No report for this study yet.</p>
                ) : (
                  <ul className="divide-y rounded-lg border">
                    {reports.map((rep) => (
                      <li key={rep.id}>
                        <Link href={`/reports/${rep.id}`} className="flex items-center gap-2 px-3 py-2 text-xs hover:bg-muted">
                          <span className="min-w-0 flex-1 truncate">{rep.content.title ?? "Report"}</span>
                          {rep.content.review_status === "final" ? (
                            <Pill className="border-st-confirmed/35 text-st-confirmed">
                              <BadgeCheck className="size-3" /> Signed by {rep.content.signed_by}
                            </Pill>
                          ) : (
                            <Pill className="text-muted-foreground">Draft</Pill>
                          )}
                          <JobStatus status={rep.status} />
                        </Link>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="mt-1.5 text-[11px] text-muted-foreground">
                  A report can be signed off once every AI-detected finding has been reviewed; the final report is rebuilt from the
                  confirmed findings only.
                </p>
              </div>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>
    </div>
  );
}

export function FindingsReviewHeaderNote() {
  return (
    <span className="flex items-center gap-1.5">
      <ListChecks className="size-3.5" /> Only users with the findings-review permission can confirm or reject findings.
    </span>
  );
}
