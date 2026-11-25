"use client";

import { SrCell, SrHead } from "@/components/medvision/data-table";
import { ArrowRight, Columns2, History, LoaderCircle, Ruler } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { GroundedText } from "@/components/medvision/grounded-text";
import { ImageViewer, type ViewState } from "@/components/medvision/image-viewer";
import { DetailBadge, ExportButtons, JobStatus, ModalityBadge, Notice, PageHeader } from "@/components/medvision/primitives";
import { useReadyNotice } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi, usePolling } from "@/lib/hooks";
import { toAnnotations } from "@/components/medvision/study-viewer";
import type { Analysis, ChangeRow, Comparison, ComparisonPair, Region } from "@/lib/types";

function fmt(v: number | null) {
  return v === null || v === undefined ? "—" : Number.isInteger(v) ? String(v) : v.toFixed(2).replace(/\.?0+$/, "");
}

function changeWord(r: ChangeRow) {
  if (r.trend && r.trend !== "stable") return r.trend;
  return r.change === "measured" ? "unchanged" : r.change;
}

/** Measured values only (qualitative statements are in the written comparison). */
function Measurements({ rows }: { rows: ChangeRow[] }) {
  const measured = rows.filter((r) => r.kind === "quantitative" && (r.prior !== null || r.current !== null));
  if (!measured.length) return null;
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm">
          <Ruler className="size-4 text-primary" /> Measurements
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <SrHead />
                <TableHead>Measurement</TableHead>
                <TableHead className="text-right">Image A</TableHead>
                <TableHead className="text-right">Image B</TableHead>
                <TableHead className="text-right">Difference</TableHead>
                <TableHead>Change</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {measured.map((r, i) => (
                <TableRow key={i}>
                  <SrCell n={i + 1} />
                  <TableCell className="text-xs whitespace-normal">{r.item}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{fmt(r.prior)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{fmt(r.current)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {r.delta === null ? "—" : `${r.delta > 0 ? "+" : ""}${fmt(r.delta)}`} {r.unit}
                  </TableCell>
                  <TableCell className="text-xs capitalize">{changeWord(r)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  );
}

function Viewers({ cmp, pair, idx }: { cmp: Comparison; pair: ComparisonPair | null; idx: number }) {
  const ids = pair ? [pair.prior, pair.current] : (cmp.result.analyses ?? []).slice(0, 2).map((a) => a.id);
  const { data: a } = useApi<Analysis>(ids[0] ? `/analyses/${ids[0]}` : null);
  const { data: b } = useApi<Analysis>(ids[1] ? `/analyses/${ids[1]}` : null);
  const { data: sa } = useApi<{ series: { id: string }[] }>(a ? `/studies/${a.study_id}` : null);
  const { data: sb } = useApi<{ series: { id: string }[] }>(b ? `/studies/${b.study_id}` : null);
  const { data: ra } = useApi<Region[]>(ids[0] ? `/analyses/${ids[0]}/regions` : null);
  const { data: rb } = useApi<Region[]>(ids[1] ? `/analyses/${ids[1]}/regions` : null);
  const sc = pair?.slice_correspondence;
  const [rawView, setView] = useState<ViewState>({ plane: "axial", index: -1, zoom: 1, panX: 0, panY: 0 });
  const seriesA = pair?.prior_series_id ?? sa?.series[0]?.id;
  const seriesB = pair?.current_series_id ?? sb?.series[0]?.id;
  if (!a || !b || !seriesA || !seriesB) return <Skeleton className="h-[540px] rounded-xl" />;
  const synced = !!pair && !!sc;
  const view = synced ? { ...rawView, index: rawView.index >= 0 ? rawView.index : Math.floor(sc!.length / 2) } : undefined;
  const titles = cmp.result.analyses ?? [];
  return (
    <div className="grid gap-3 lg:grid-cols-2">
      {[
        { an: a, series: seriesA, label: "A", title: titles[idx]?.title, regions: ra },
        { an: b, series: seriesB, label: "B", title: titles[idx + 1]?.title, regions: rb },
      ].map(({ an, series, label, title, regions }) => (
        <div key={label} className="min-w-0 space-y-1.5">
          <p className="flex items-center gap-2 text-sm font-medium">
            <span className="grid size-6 place-items-center rounded-md bg-primary/10 text-xs font-semibold text-primary">{label}</span>
            {title}
          </p>
          <ImageViewer
            seriesId={series}
            analysisId={an.id}
            layers={an.result!.localizations.filter((l) => l.series_id === series && l.source !== "attribution")}
            defaultVisible={[]}
            annotations={toAnnotations((regions ?? []).filter((x) => x.series_id === series))}
            view={view}
            onViewChange={synced ? setView : undefined}
            mapIndex={synced && label === "A" ? (i) => sc![Math.max(0, Math.min(sc!.length - 1, i))] : undefined}
            height={540}
          />
        </div>
      ))}
    </div>
  );
}

export default function ComparisonPage() {
  const { id } = useParams<{ id: string }>();
  const { data: cmp } = usePolling<Comparison>(`/comparisons/${id}`, 2000);
  useReadyNotice(cmp?.status, "Comparative analysis");
  if (!cmp) return <Skeleton className="h-[600px] rounded-xl" />;
  const r = cmp.result;
  const pair = r.pairs?.[0] ?? null;
  return (
    <>
      <PageHeader
        back={{ href: "/comparative-analysis?fresh=1", label: "Comparative Analysis" }}
        icon={Columns2}
        title="Comparative Analysis"
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            <JobStatus status={cmp.status} />
            {(r.analyses ?? []).map((a, i) => (
              <span key={a.id} className="flex items-center gap-1.5">
                {i > 0 && <ArrowRight className="size-3" />}
                <span className="font-semibold">{String.fromCharCode(65 + i)}</span> <ModalityBadge code={a.modality} /> {a.title}
              </span>
            ))}
            <DetailBadge detail={cmp.detail ?? "balanced"} />
          </span>
        }
        actions={
          <>
            <Button variant="outline" render={<Link href="/comparative-analysis/history" />}>
              <History /> Previous Comparisons
            </Button>
            {cmp.status === "completed" && <ExportButtons base={`/api/comparisons/${cmp.id}`} />}
          </>
        }
      />
      {cmp.status === "failed" && <Notice tone="danger" title="Comparison failed">{cmp.error}</Notice>}
      <div className="space-y-4">
        <Viewers cmp={cmp} pair={pair} idx={0} />
        {(cmp.status === "queued" || cmp.status === "running") && (
          <Card>
            <CardContent className="flex items-center gap-3 text-sm">
              <LoaderCircle className="size-5 animate-spin text-primary" /> Aligning the images, measuring differences and
              writing the comparison…
            </CardContent>
          </Card>
        )}
        {cmp.status === "completed" && (
          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
            <Card className="min-w-0">
              <CardContent>
                {r.narrative ? (
                  <GroundedText text={r.narrative.answer} evidence={r.narrative.evidence} verification={r.narrative.verification} />
                ) : (
                  <p className="text-sm text-muted-foreground">{r.reason}</p>
                )}
              </CardContent>
            </Card>
            <div className="min-w-0 space-y-4">
              {pair && <Measurements rows={pair.changes} />}
              {!r.comparable && (r.per_study ?? []).length > 0 && (
                <Card>
                  <CardHeader>
                    <CardTitle className="text-sm">Findings of each image</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-2 text-xs">
                    {(r.per_study ?? []).map((p, i) => (
                      <div key={p.analysis_id}>
                        <p className="font-medium">
                          {String.fromCharCode(65 + i)} · {p.title}
                        </p>
                        <p className="text-muted-foreground">{p.findings.length ? p.findings.join("; ") : "No abnormality identified"}</p>
                      </div>
                    ))}
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
