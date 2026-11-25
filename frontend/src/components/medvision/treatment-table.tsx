"use client";

import { BadgeCheck, Eye, Trash } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import type { TreatmentBrief } from "@/lib/types";
import { SortHead, type SortState, SrCell, SrHead } from "./data-table";
import { DetailBadge, ExportButtons, fmtDate, JobStatus, ModalityBadge, Pill } from "./primitives";
import { useCan } from "./providers";

export const treatmentSorters: Record<string, (b: TreatmentBrief) => string | number> = {
  study: (b) => (b.study_title ?? "").toLowerCase(),
  condition: (b) => b.condition.toLowerCase(),
  modality: (b) => b.modality ?? "",
  date: (b) => b.created_at,
  type: (b) => b.detail,
  status: (b) => (b.reviewed_by ? "reviewed" : b.status),
};

/** Treatment & clinical management summaries with View / PDF / DOCX / Delete. Sortable when a sort state is given. */
export function TreatmentTable({
  briefs,
  onChanged,
  sort,
  onSort,
}: {
  briefs: TreatmentBrief[];
  onChanged: () => void;
  sort?: SortState;
  onSort?: (s: SortState) => void;
}) {
  const can = useCan();
  async function remove(b: TreatmentBrief) {
    if (!confirm("Delete this summary? This cannot be undone.")) return;
    try {
      await api(`/treatment/${b.id}`, { method: "DELETE" });
      toast.success("Summary deleted");
      onChanged();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  const head = (k: string, label: string) => (sort && onSort ? <SortHead k={k} label={label} state={sort} onSort={onSort} /> : <TableHead>{label}</TableHead>);
  return (
    <div className="overflow-x-auto rounded-xl border">
      <Table>
        <TableHeader>
          <TableRow>
            <SrHead />
            {head("study", "Study")}
            {head("condition", "Condition / finding")}
            {head("modality", "Modality")}
            {head("date", "Generated")}
            {head("type", "Summary type")}
            {head("status", "Status")}
            <TableHead className="text-right">Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {briefs.map((b, i) => (
            <TableRow key={b.id}>
              <SrCell n={i + 1} />
              <TableCell className="max-w-56 truncate font-medium">{b.study_title || "Study deleted"}</TableCell>
              <TableCell className="max-w-72 text-sm whitespace-normal">{b.condition}</TableCell>
              <TableCell>{b.modality ? <ModalityBadge code={b.modality} /> : "—"}</TableCell>
              <TableCell className="text-xs whitespace-nowrap">{fmtDate(b.created_at)}</TableCell>
              <TableCell>
                <DetailBadge detail={b.detail} />
              </TableCell>
              <TableCell>
                <span className="flex flex-wrap items-center gap-1">
                  <JobStatus status={b.status} />
                  {b.reviewed_by && (
                    <Pill className="border-st-confirmed/35 text-st-confirmed" title={`Reviewed by ${b.reviewed_by}`}>
                      <BadgeCheck className="size-3" /> Reviewed
                    </Pill>
                  )}
                </span>
              </TableCell>
              <TableCell>
                <div className="flex items-center justify-end gap-0.5">
                  <Button size="icon-sm" variant="ghost" aria-label="View summary" title="View" render={<Link href={`/treatment/${b.id}`} />}>
                    <Eye />
                  </Button>
                  {b.status === "completed" && <ExportButtons base={`/api/treatment/${b.id}`} compact />}
                  {can("treatment.delete") && (
                    <Button size="icon-sm" variant="ghost" aria-label="Delete summary" title="Delete" onClick={() => void remove(b)}>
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
  );
}
