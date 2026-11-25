"use client";

import { CircleCheck, CircleSlash, CircleX, Clock, Layers, LoaderCircle, RotateCcw, Square } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { modalityName } from "@/lib/modalities";
import type { Batch, BatchItem, BatchItemStatus, BatchKind, Detail, Study } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ModalityFilter } from "./native-select";
import { DetailBadge, ModalityBadge, Pill, Segmented } from "./primitives";

const DEPTHS: { value: Detail; label: string; hint: string }[] = [
  { value: "short", label: "Short", hint: "Concise: the essential information only." },
  { value: "balanced", label: "Balanced", hint: "Moderately detailed, structured explanations." },
  { value: "detailed", label: "Detailed", hint: "Comprehensive: every section in full." },
];

const STATUS: Record<BatchItemStatus, { label: string; className: string; icon: React.ComponentType<{ className?: string }> }> = {
  queued: { label: "Queued", className: "border-border text-muted-foreground", icon: Clock },
  processing: { label: "Processing", className: "border-ev-image/30 text-ev-image", icon: LoaderCircle },
  completed: { label: "Completed", className: "border-st-confirmed/30 text-st-confirmed", icon: CircleCheck },
  failed: { label: "Failed", className: "border-st-rejected/30 text-st-rejected", icon: CircleX },
  skipped: { label: "Skipped", className: "border-st-suspected/35 text-st-suspected", icon: CircleSlash },
  cancelled: { label: "Cancelled", className: "border-border text-muted-foreground", icon: Square },
};
const ORDER: BatchItemStatus[] = ["completed", "processing", "queued", "failed", "skipped", "cancelled"];
const ACTIVE = new Set(["queued", "running"]);

function StatusPill({ status }: { status: BatchItemStatus }) {
  const s = STATUS[status];
  return (
    <Pill className={s.className}>
      <s.icon className={cn("size-3", status === "processing" && "animate-spin")} /> {s.label}
    </Pill>
  );
}

/** One-line outcome of a finished batch (toast). */
function outcome(b: Batch): { text: string; clean: boolean } {
  const c = b.counts;
  const parts = [`${c.completed} completed`, c.skipped && `${c.skipped} skipped`, c.failed && `${c.failed} failed`, c.cancelled && `${c.cancelled} cancelled`];
  return { text: parts.filter(Boolean).join(", "), clean: !c.failed && !c.cancelled };
}

/**
 * "Run for selected studies": choose studies (Select all, modality filter), start one persistent batch on the server
 * and follow each study's real status. The batch keeps running when the dialog or page is closed; reopening shows it.
 * When a batch followed here reaches a terminal state (every study completed, failed, skipped or cancelled - never
 * earlier) the dialog closes by itself, a summary toast appears (failures: "Details" reopens the dialog with Retry) and
 * `onProgress` lets the page refresh its in-page history; `onProgress` also fires whenever another study finishes.
 * Report and treatment batches choose their output depth (Short | Balanced | Detailed) in the dialog; every study of the
 * batch is generated at that depth and the depth is stored with each result.
 */
export function BatchPanel({
  kind,
  label,
  description,
  review,
  detail,
  onProgress,
}: {
  kind: BatchKind;
  label: string;
  description: string;
  /** where to review one study's completed result */
  review: (item: BatchItem) => string | null;
  /** report / treatment batches: the depth preselected in the dialog (the page's current choice) */
  detail?: Detail;
  /** a study of the batch finished, or the whole batch did: refresh the section's history */
  onProgress?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const { data: studies } = useApi<Study[]>(open ? "/studies" : null);
  const [modality, setModality] = useState("");
  const [q, setQ] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [batch, setBatch] = useState<Batch | null>(null);
  const [starting, setStarting] = useState(false);
  const [depth, setDepth] = useState<Detail | undefined>(detail);
  const [lastDetail, setLastDetail] = useState(detail);
  if (detail !== lastDetail) {
    // the page's own choice changed: preselect it (adjusting state during render, React's documented pattern)
    setLastDetail(detail);
    setDepth(detail);
  }
  const active = !!batch && ACTIVE.has(batch.status);

  // the latest batch of this kind (it keeps running on the server when the page was closed)
  useEffect(() => {
    if (!open) return;
    api<Batch[]>(`/batches?kind=${kind}&limit=1`)
      .then((b) => setBatch((cur) => cur ?? b[0] ?? null))
      .catch(() => undefined);
  }, [open, kind]);

  // follow an active batch until it is terminal; a failed poll (network, server restart) is retried, never dropped
  const [poll, setPoll] = useState(0);
  useEffect(() => {
    if (!batch || !ACTIVE.has(batch.status)) return;
    const t = setTimeout(() => {
      api<Batch>(`/batches/${batch.id}`)
        .then(setBatch)
        .catch(() => setPoll((n) => n + 1));
    }, 2000);
    return () => clearTimeout(t);
  }, [batch, poll]);

  // react to progress of a batch seen running in this page: refresh the history; on the terminal state close + toast
  const followed = useRef<{ id: string; done: number } | null>(null);
  const progress = useRef(onProgress);
  useEffect(() => {
    progress.current = onProgress;
  }, [onProgress]);
  useEffect(() => {
    if (!batch) return;
    if (ACTIVE.has(batch.status)) {
      if (followed.current?.id === batch.id && batch.done > followed.current.done) progress.current?.();
      followed.current = { id: batch.id, done: batch.done };
      return;
    }
    if (followed.current?.id !== batch.id) return; // a batch that had already finished before this page saw it
    followed.current = null;
    progress.current?.();
    const o = outcome(batch);
    setOpen(false);
    if (o.clean) toast.success(`${label}: ${o.text}`);
    else toast.warning(`${label}: ${o.text}`, { action: { label: "Details", onClick: () => setOpen(true) }, duration: 12000 });
  }, [batch, label]);

  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (studies ?? []).filter(
      (s) => (!modality || s.modality === modality) && (!needle || `${s.title} ${s.body_part} ${s.specimen}`.toLowerCase().includes(needle)),
    );
  }, [studies, modality, q]);
  const allShown = shown.length > 0 && shown.every((s) => picked.has(s.id));

  function toggleAll() {
    setPicked((cur) => {
      const next = new Set(cur);
      shown.forEach((s) => (allShown ? next.delete(s.id) : next.add(s.id)));
      return next;
    });
  }

  async function start() {
    if (!picked.size || starting || active) return;
    setStarting(true);
    try {
      const b = await api<Batch>("/batches", { method: "POST", json: { kind, study_ids: [...picked], ...(depth ? { detail: depth } : {}) } });
      followed.current = { id: b.id, done: -1 }; // also when everything was reused and the batch finished at once
      setBatch(b);
      setPicked(new Set());
      if (ACTIVE.has(b.status)) toast.success(`${label}: ${b.total} ${b.total === 1 ? "study" : "studies"} queued`);
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setStarting(false);
    }
  }

  async function act(path: "cancel" | "retry") {
    if (!batch) return;
    try {
      setBatch(await api<Batch>(`/batches/${batch.id}/${path}`, { method: "POST" }));
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  const pct = batch && batch.total ? Math.round((100 * batch.done) / batch.total) : 0;

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger render={<Button variant="secondary" />}>
        <Layers /> {label}
      </DialogTrigger>
      <DialogContent className="grid-rows-[auto_minmax(0,1fr)_auto] overflow-hidden sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{label}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>

        <div className="min-h-0 space-y-4 overflow-y-auto pr-1">
          {batch && (
            <section aria-live="polite" className="space-y-2.5 rounded-xl border border-border/70 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <span className="font-medium">
                  {active ? (batch.cancel_requested ? "Cancelling…" : "Processing…") : batch.status === "cancelled" ? "Cancelled" : "Finished"}{" "}
                  <span className="text-muted-foreground tabular-nums">
                    {batch.done} / {batch.total} studies
                  </span>
                  {batch.options.detail && detail && (
                    <span className="ml-2 align-middle">
                      <DetailBadge detail={batch.options.detail} />
                    </span>
                  )}
                </span>
                <span className="flex gap-1.5">
                  {active && !batch.cancel_requested && (
                    <Button size="sm" variant="outline" onClick={() => void act("cancel")}>
                      <Square /> Cancel
                    </Button>
                  )}
                  {!active && batch.counts.failed + batch.counts.cancelled > 0 && (
                    <Button size="sm" variant="outline" onClick={() => void act("retry")}>
                      <RotateCcw /> Retry {batch.counts.failed + batch.counts.cancelled} failed / cancelled
                    </Button>
                  )}
                </span>
              </div>
              <Progress value={pct} aria-label="Overall progress" />
              <div className="flex flex-wrap gap-1.5 text-xs">
                {ORDER.filter((k) => batch.counts[k]).map((k) => (
                  <span key={k} className="flex items-center gap-1">
                    <StatusPill status={k} />
                    <span className="tabular-nums">{batch.counts[k]}</span>
                  </span>
                ))}
              </div>
              <ul className="max-h-56 divide-y divide-border/60 overflow-y-auto text-sm">
                {batch.items.map((it) => {
                  const href = it.status === "completed" ? review(it) : null;
                  return (
                    <li key={it.study_id} className="grid grid-cols-[minmax(0,1fr)_auto] items-start gap-2 py-1.5">
                      <div className="min-w-0">
                        <p className="flex min-w-0 items-center gap-1.5">
                          <ModalityBadge code={it.modality} />
                          <span className="truncate">{it.title}</span>
                        </p>
                        {(it.detail || it.reused) && <p className="mt-0.5 text-xs text-muted-foreground">{it.detail || "Existing result reused."}</p>}
                      </div>
                      <span className="flex items-center gap-2">
                        <StatusPill status={it.status} />
                        {href && (
                          <Link href={href} className="text-xs text-primary hover:underline" onClick={() => setOpen(false)}>
                            Review
                          </Link>
                        )}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}

          {depth && (
            <section className="flex flex-col gap-2 rounded-xl border border-border/70 p-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="min-w-0">
                <p className="text-sm font-medium">Output depth</p>
                <p className="text-xs text-muted-foreground">{DEPTHS.find((d) => d.value === depth)?.hint} Applied to every selected study.</p>
              </div>
              <Segmented label="Output depth" value={depth} onChange={setDepth} options={DEPTHS} />
            </section>
          )}

          <section className="space-y-2.5">
            <div className="flex flex-col gap-2 sm:flex-row">
              <Input aria-label="Search studies" placeholder="Search title, body part, specimen…" value={q} onChange={(e) => setQ(e.target.value)} className="sm:flex-1" />
              <ModalityFilter value={modality} onChange={setModality} codes={(studies ?? []).map((s) => s.modality)} className="sm:w-72" />
            </div>
            <div className="flex items-center justify-between text-sm">
              <label className="flex cursor-pointer items-center gap-2">
                <input type="checkbox" className="size-4 accent-primary" checked={allShown} onChange={toggleAll} disabled={!shown.length} />
                Select all{modality || q ? " shown" : ""} ({shown.length})
              </label>
              <span className="text-muted-foreground tabular-nums">{picked.size} selected</span>
            </div>
            <ul className="max-h-72 divide-y divide-border/60 overflow-y-auto rounded-xl border border-border/70">
              {!studies ? (
                <li className="flex items-center gap-2 p-3 text-sm text-muted-foreground">
                  <LoaderCircle className="size-4 animate-spin" /> Loading studies…
                </li>
              ) : !shown.length ? (
                <li className="p-3 text-sm text-muted-foreground">No study matches.</li>
              ) : (
                shown.map((s) => (
                  <li key={s.id}>
                    <label className="grid cursor-pointer grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2.5 px-3 py-2 text-sm hover:bg-muted/50">
                      <input
                        type="checkbox"
                        className="size-4 accent-primary"
                        checked={picked.has(s.id)}
                        onChange={() =>
                          setPicked((cur) => {
                            const next = new Set(cur);
                            if (next.has(s.id)) next.delete(s.id);
                            else next.add(s.id);
                            return next;
                          })
                        }
                      />
                      <span className="min-w-0">
                        <span className="block truncate">{s.title}</span>
                        <span className="block truncate text-xs text-muted-foreground">
                          {[modalityName(s.modality), s.body_part, s.specimen].filter(Boolean).join(" · ")}
                        </span>
                      </span>
                      <span className="flex items-center gap-1.5">
                        {(kind === "diagnosis" || kind === "treatment") && !s.diagnosis?.supported && (
                          <Pill className="text-muted-foreground" title={s.diagnosis?.reason}>
                            will be skipped
                          </Pill>
                        )}
                        <ModalityBadge code={s.modality} />
                      </span>
                    </label>
                  </li>
                ))
              )}
            </ul>
          </section>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Close
          </Button>
          <Button onClick={() => void start()} disabled={!picked.size || starting || active}>
            {starting ? <LoaderCircle className="animate-spin" /> : <Layers />}
            {active ? "A batch is running" : `${label} (${picked.size})`}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
