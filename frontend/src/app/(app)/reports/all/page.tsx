"use client";

import { FileText } from "lucide-react";
import { FilterSummary, matches, SearchBox, type SortState, sortRows } from "@/components/medvision/data-table";
import { ModalityFilter, NativeSelect } from "@/components/medvision/native-select";
import { EmptyState, PageHeader } from "@/components/medvision/primitives";
import { reportSorters, ReportsTable } from "@/components/medvision/reports-table";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi, usePersistentState } from "@/lib/hooks";
import type { Report } from "@/lib/types";

const INITIAL = { q: "", modality: "", detail: "", status: "", sort: "date", dir: "desc" as SortState["dir"] };

/** Every generated report, searchable and sortable, opened or downloaded without regeneration. */
export default function AllReportsPage() {
  const { data, reload } = useApi<Report[]>("/reports");
  const [f, set] = usePersistentState("mv:table:reports", INITIAL);
  const all = data ?? [];
  const status = (r: Report) => (r.content.review_status === "final" ? "signed" : r.status === "completed" ? "draft" : r.status);
  const rows = sortRows(
    all.filter(
      (r) =>
        matches(f.q, r.study_title, r.content.title) &&
        (!f.modality || r.modality === f.modality) &&
        (!f.detail || r.detail === f.detail) &&
        (!f.status || status(r) === f.status),
    ),
    f,
    reportSorters,
  );
  const active = !!(f.q || f.modality || f.detail || f.status);
  return (
    <>
      <PageHeader
        back={{ href: "/reports", label: "Imaging Reports" }}
        icon={FileText}
        title="All Reports"
        description="Every imaging report generated in MedVision. Open, download or sign off a stored report without regenerating it."
      />
      <Card>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search by study or report title" label="Search reports" />
            <div className="grid grid-cols-3 gap-2 lg:flex">
              <ModalityFilter value={f.modality} onChange={(modality) => set({ modality })} codes={all.map((r) => r.modality)} />
              <NativeSelect value={f.detail} onChange={(e) => set({ detail: e.target.value })} aria-label="Report type" className="lg:w-40">
                <option value="">Any type</option>
                <option value="short">Short</option>
                <option value="balanced">Balanced</option>
                <option value="detailed">Detailed</option>
              </NativeSelect>
              <NativeSelect value={f.status} onChange={(e) => set({ status: e.target.value })} aria-label="Status" className="lg:w-40">
                <option value="">Any status</option>
                <option value="draft">Draft</option>
                <option value="signed">Signed</option>
                <option value="running">In progress</option>
                <option value="failed">Failed</option>
              </NativeSelect>
            </div>
            <FilterSummary shown={rows.length} total={all.length} active={active} onClear={() => set({ q: "", modality: "", detail: "", status: "" })} noun="reports" />
          </div>
          {!data ? (
            <Skeleton className="h-48" />
          ) : !rows.length ? (
            <EmptyState icon={FileText} title={all.length ? "No report matches" : "No reports yet"}>
              {all.length ? "Change the search or filters." : "Generate a report in Imaging Reports."}
            </EmptyState>
          ) : (
            <ReportsTable reports={rows} onChanged={reload} sort={f} onSort={set} />
          )}
        </CardContent>
      </Card>
    </>
  );
}
