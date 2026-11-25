"use client";

import { ClipboardList } from "lucide-react";
import { FilterSummary, matches, SearchBox, type SortState, sortRows } from "@/components/medvision/data-table";
import { ModalityFilter, NativeSelect } from "@/components/medvision/native-select";
import { EmptyState, PageHeader } from "@/components/medvision/primitives";
import { TreatmentTable, treatmentSorters } from "@/components/medvision/treatment-table";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi, usePersistentState } from "@/lib/hooks";
import type { TreatmentBrief } from "@/lib/types";

const INITIAL = { q: "", detail: "", modality: "", reviewed: "", sort: "date", dir: "desc" as SortState["dir"] };

/** Every stored treatment & clinical management summary: reopened and downloaded without regeneration. */
export default function TreatmentSummariesPage() {
  const { data, reload } = useApi<TreatmentBrief[]>("/treatment");
  const [f, set] = usePersistentState("mv:table:treatment", INITIAL);
  const all = data ?? [];
  const rows = sortRows(
    all.filter(
      (b) =>
        matches(f.q, b.study_title, b.condition) &&
        (!f.detail || b.detail === f.detail) &&
        (!f.modality || b.modality === f.modality) &&
        (!f.reviewed || (f.reviewed === "yes") === !!b.reviewed_by),
    ),
    f,
    treatmentSorters,
  );
  const active = !!(f.q || f.detail || f.modality || f.reviewed);

  return (
    <>
      <PageHeader
        back={{ href: "/treatment", label: "Treatment" }}
        icon={ClipboardList}
        title="All Treatment and Clinical Management"
        description="Every treatment and clinical management summary prepared from an analysed image. Open or download a stored summary without generating it again."
      />
      <Card>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search by study or condition" label="Search summaries" />
            <div className="grid grid-cols-3 gap-2 lg:flex">
              <ModalityFilter value={f.modality} onChange={(modality) => set({ modality })} codes={all.map((b) => b.modality)} />
              <NativeSelect value={f.detail} onChange={(e) => set({ detail: e.target.value })} aria-label="Summary type" className="lg:w-40">
                <option value="">Any summary type</option>
                <option value="short">Short</option>
                <option value="balanced">Balanced</option>
                <option value="detailed">Detailed</option>
              </NativeSelect>
              <NativeSelect value={f.reviewed} onChange={(e) => set({ reviewed: e.target.value })} aria-label="Review status" className="lg:w-40">
                <option value="">Reviewed or not</option>
                <option value="yes">Reviewed</option>
                <option value="no">Not reviewed</option>
              </NativeSelect>
            </div>
            <FilterSummary shown={rows.length} total={all.length} active={active} onClear={() => set({ q: "", detail: "", modality: "", reviewed: "" })} noun="summaries" />
          </div>
          {!data ? (
            <Skeleton className="h-48" />
          ) : !rows.length ? (
            <EmptyState icon={ClipboardList} title={all.length ? "No summary matches" : "No summaries yet"}>
              {all.length ? "Change the search or filters." : "Prepare one from an analysed image in Treatment."}
            </EmptyState>
          ) : (
            <TreatmentTable briefs={rows} onChanged={reload} sort={f} onSort={set} />
          )}
        </CardContent>
      </Card>
    </>
  );
}
