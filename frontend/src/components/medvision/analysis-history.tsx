"use client";

import { ChevronLeft, ChevronRight, Crosshair, History } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi, usePersistentState } from "@/lib/hooks";
import type { AnalysisSummary } from "@/lib/types";
import { AnalysisTable, analysisSorters, isDiagnosis } from "./analysis-table";
import { FilterSummary, matches, SearchBox, type SortState, sortRows } from "./data-table";
import { ModalityFilter, NativeSelect } from "./native-select";
import { EmptyState, PageHeader } from "./primitives";

const PAGE = 25;
const INITIAL = { q: "", status: "", modality: "", sort: "date", dir: "desc" as SortState["dir"] };

const VARIANTS = {
  analysis: {
    back: { href: "/analysis", label: "Image Analysis" },
    icon: History,
    title: "Image Analysis History",
    description: "Every image analysis you can access. Open the results of any analysis as it was stored, without running it again.",
    empty: "Open a study in Image Analysis to analyse it.",
    statusLabel: "Status",
    statuses: [
      ["completed", "Completed"],
      ["running", "Running"],
      ["queued", "Queued"],
      ["failed", "Failed"],
    ],
  },
  diagnosis: {
    back: { href: "/diagnosis", label: "Disease Diagnosis" },
    icon: Crosshair,
    title: "Disease Diagnosis History",
    description: "Every completed disease assessment you can access (studies with a diagnostic workflow), with its outcome and positive findings. Open any of them without running it again.",
    empty: "Run Disease Diagnosis on a study to add it here.",
    statusLabel: "Outcome",
    statuses: [
      ["abnormal", "Abnormality identified"],
      ["indeterminate", "Indeterminate"],
      ["normal", "No abnormality identified"],
    ],
  },
} as const;

/** Full, filterable, paginated history of Image Analysis or Disease Diagnosis (stored results; nothing is re-run). */
export function AnalysisHistory({ variant }: { variant: keyof typeof VARIANTS }) {
  const v = VARIANTS[variant];
  const { data } = useApi<AnalysisSummary[]>("/analyses?limit=1000");
  const [f, set] = usePersistentState(`mv:table:${variant === "analysis" ? "analyses" : "diagnoses"}`, INITIAL);
  const [page, setPage] = useState(0);
  const all = (data ?? []).filter((a) => variant === "analysis" || isDiagnosis(a));
  const state = (a: AnalysisSummary) => (variant === "analysis" ? a.status : a.assessment);
  const rows = sortRows(
    all.filter((a) => matches(f.q, a.study_title, ...a.positive_findings) && (!f.status || state(a) === f.status) && (!f.modality || a.modality === f.modality)),
    f,
    analysisSorters,
  );
  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  const current = Math.min(page, pages - 1);
  const shown = rows.slice(current * PAGE, current * PAGE + PAGE);
  const update = (p: Partial<typeof INITIAL>) => {
    set(p);
    setPage(0);
  };
  return (
    <>
      <PageHeader back={v.back} icon={v.icon} title={v.title} description={v.description} />
      <Card>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <SearchBox value={f.q} onChange={(q) => update({ q })} placeholder={variant === "analysis" ? "Search by study name" : "Search by study or finding"} label="Search history" />
            <div className="grid grid-cols-2 gap-2 lg:flex">
              <NativeSelect value={f.status} onChange={(e) => update({ status: e.target.value })} aria-label={v.statusLabel} className="lg:w-52">
                <option value="">Any {v.statusLabel.toLowerCase()}</option>
                {v.statuses.map(([k, label]) => (
                  <option key={k} value={k}>
                    {label}
                  </option>
                ))}
              </NativeSelect>
              <ModalityFilter value={f.modality} onChange={(modality) => update({ modality })} codes={all.map((a) => a.modality)} />
            </div>
            <FilterSummary shown={rows.length} total={all.length} active={!!(f.q || f.status || f.modality)} onClear={() => update({ q: "", status: "", modality: "" })} noun={variant === "analysis" ? "analyses" : "assessments"} />
          </div>
          {!data ? (
            <Skeleton className="h-48" />
          ) : !rows.length ? (
            <EmptyState icon={v.icon} title={all.length ? "Nothing matches" : "Nothing here yet"}>
              {all.length ? "Change the search or filters." : v.empty}
            </EmptyState>
          ) : (
            <>
              <AnalysisTable rows={shown} variant={variant} offset={current * PAGE} sort={f} onSort={update} />
              {pages > 1 && (
                <div className="flex items-center justify-end gap-2 text-xs text-muted-foreground">
                  Page {current + 1} of {pages}
                  <Button size="icon-sm" variant="outline" aria-label="Previous page" disabled={current === 0} onClick={() => setPage(current - 1)}>
                    <ChevronLeft />
                  </Button>
                  <Button size="icon-sm" variant="outline" aria-label="Next page" disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>
                    <ChevronRight />
                  </Button>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>
    </>
  );
}
