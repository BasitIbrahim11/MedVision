"use client";

import { Columns2, Eye, History, Trash } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";
import { FilterSummary, matches, SearchBox, SortHead, type SortState, sortRows, SrCell, SrHead } from "@/components/medvision/data-table";
import { ModalityFilter, NativeSelect } from "@/components/medvision/native-select";
import { DetailBadge, EmptyState, ExportButtons, fmtDate, JobStatus, ModalityBadge, PageHeader } from "@/components/medvision/primitives";
import { useCan } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { useApi, usePersistentState } from "@/lib/hooks";
import type { Comparison } from "@/lib/types";

const INITIAL = { q: "", detail: "", status: "", modality: "", sort: "date", dir: "desc" as SortState["dir"] };
const title = (c: Comparison, i: number) => c.result.analyses?.[i]?.title ?? "";
const modalities = (c: Comparison) => [...new Set((c.result.analyses ?? []).map((a) => a.modality))];

/** Every stored comparison, reopened or downloaded from persistent storage without being regenerated. */
export default function ComparisonHistoryPage() {
  const can = useCan();
  const { data, reload } = useApi<Comparison[]>("/comparisons");
  const [f, set] = usePersistentState("mv:table:comparisons", INITIAL);
  const all = data ?? [];
  const rows = sortRows(
    all.filter(
      (c) =>
        matches(f.q, title(c, 0), title(c, 1)) &&
        (!f.detail || c.detail === f.detail) &&
        (!f.status || c.status === f.status) &&
        (!f.modality || modalities(c).includes(f.modality)),
    ),
    f,
    { a: (c) => title(c, 0).toLowerCase(), b: (c) => title(c, 1).toLowerCase(), date: (c) => c.created_at, depth: (c) => c.detail, status: (c) => c.status },
  );
  const active = !!(f.q || f.detail || f.status || f.modality);

  async function remove(c: Comparison) {
    if (!confirm("Delete this comparison? This cannot be undone.")) return;
    try {
      await api(`/comparisons/${c.id}`, { method: "DELETE" });
      toast.success("Comparison deleted");
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <>
      <PageHeader
        back={{ href: "/comparative-analysis", label: "Comparative Analysis" }}
        icon={History}
        title="Previous Comparisons"
        description="All completed and running comparisons. Open one to see the images side by side with its written comparison, or download it."
      />
      <Card>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search by study name" label="Search comparisons" />
            <div className="grid grid-cols-3 gap-2 lg:flex">
              <ModalityFilter value={f.modality} onChange={(modality) => set({ modality })} codes={all.flatMap(modalities)} />
              <NativeSelect value={f.detail} onChange={(e) => set({ detail: e.target.value })} aria-label="Analysis depth" className="lg:w-40">
                <option value="">Any depth</option>
                <option value="short">Short</option>
                <option value="balanced">Balanced</option>
                <option value="detailed">Detailed</option>
              </NativeSelect>
              <NativeSelect value={f.status} onChange={(e) => set({ status: e.target.value })} aria-label="Status" className="lg:w-40">
                <option value="">Any status</option>
                <option value="completed">Completed</option>
                <option value="running">Running</option>
                <option value="queued">Queued</option>
                <option value="failed">Failed</option>
              </NativeSelect>
            </div>
            <FilterSummary shown={rows.length} total={all.length} active={active} onClear={() => set({ q: "", detail: "", status: "", modality: "" })} noun="comparisons" />
          </div>
          {!data ? (
            <Skeleton className="h-48" />
          ) : !rows.length ? (
            <EmptyState icon={Columns2} title={all.length ? "No comparison matches" : "No comparisons yet"}>
              {all.length ? "Change the search or filters." : "Compare two studies in Comparative Analysis."}
            </EmptyState>
          ) : (
            <div className="overflow-x-auto rounded-xl border">
              <Table>
                <TableHeader>
                  <TableRow>
                    <SrHead />
                    <SortHead k="a" label="Image A" state={f} onSort={set} />
                    <SortHead k="b" label="Image B" state={f} onSort={set} />
                    <TableHead>Modality</TableHead>
                    <SortHead k="date" label="Compared" state={f} onSort={set} />
                    <SortHead k="depth" label="Analysis depth" state={f} onSort={set} />
                    <SortHead k="status" label="Status" state={f} onSort={set} />
                    <TableHead className="text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((c, i) => (
                    <TableRow key={c.id}>
                      <SrCell n={i + 1} />
                      <TableCell className="max-w-56 truncate font-medium">{title(c, 0) || "—"}</TableCell>
                      <TableCell className="max-w-56 truncate font-medium">{title(c, 1) || "—"}</TableCell>
                      <TableCell>
                        <span className="flex gap-1">{modalities(c).length ? modalities(c).map((m) => <ModalityBadge key={m} code={m} />) : "—"}</span>
                      </TableCell>
                      <TableCell className="text-xs whitespace-nowrap">{fmtDate(c.created_at)}</TableCell>
                      <TableCell>
                        <DetailBadge detail={c.detail} />
                      </TableCell>
                      <TableCell>
                        <JobStatus status={c.status} />
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center justify-end gap-0.5">
                          <Button size="icon-sm" variant="ghost" aria-label="View comparison" title="View" render={<Link href={`/comparative-analysis/${c.id}`} />}>
                            <Eye />
                          </Button>
                          {c.status === "completed" && <ExportButtons base={`/api/comparisons/${c.id}`} compact />}
                          {can("comparisons.delete") && (
                            <Button size="icon-sm" variant="ghost" aria-label="Delete comparison" title="Delete" onClick={() => void remove(c)}>
                              <Trash />
                            </Button>
                          )}
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </CardContent>
      </Card>
    </>
  );
}
