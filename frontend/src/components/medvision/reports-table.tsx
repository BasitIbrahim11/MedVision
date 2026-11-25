"use client";

import { BadgeCheck, Eye, Trash } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import type { Report } from "@/lib/types";
import { SortHead, type SortState, SrCell, SrHead } from "./data-table";
import { DetailBadge, ExportButtons, fmtDate, JobStatus, ModalityBadge, Pill } from "./primitives";
import { useCan } from "./providers";

export const reportSorters: Record<string, (r: Report) => string | number> = {
  study: (r) => (r.study_title || r.content.title || "").toLowerCase(),
  modality: (r) => r.modality ?? "",
  type: (r) => r.detail,
  date: (r) => r.created_at,
  status: (r) => (r.content.review_status === "final" ? "signed" : r.status),
};

/** Reports with View / PDF / DOCX / Delete. Sortable when a sort state is given. */
export function ReportsTable({ reports, onChanged, sort, onSort }: { reports: Report[]; onChanged: () => void; sort?: SortState; onSort?: (s: SortState) => void }) {
  const can = useCan();
  async function remove(r: Report) {
    if (!confirm("Delete this report? This cannot be undone.")) return;
    try {
      await api(`/reports/${r.id}`, { method: "DELETE" });
      toast.success("Report deleted");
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
            {head("modality", "Modality")}
            {head("type", "Report type")}
            {head("date", "Generated")}
            {head("status", "Status")}
            <TableHead className="text-right">Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {reports.map((r, i) => (
            <TableRow key={r.id}>
              <SrCell n={i + 1} />
              <TableCell className="max-w-80">
                <Link href={`/reports/${r.id}`} className="block truncate font-medium hover:text-primary">
                  {r.study_title || r.content.title || "Report"}
                </Link>
                {r.content.title && <span className="block truncate text-[11px] text-muted-foreground">{r.content.title}</span>}
              </TableCell>
              <TableCell>{r.modality ? <ModalityBadge code={r.modality} /> : "—"}</TableCell>
              <TableCell>
                <DetailBadge detail={r.detail} />
              </TableCell>
              <TableCell className="text-xs whitespace-nowrap">{fmtDate(r.created_at)}</TableCell>
              <TableCell>
                <span className="flex flex-wrap items-center gap-1">
                  <JobStatus status={r.status} />
                  {r.content.review_status === "final" ? (
                    <Pill className="border-st-confirmed/35 text-st-confirmed">
                      <BadgeCheck className="size-3" /> Signed
                    </Pill>
                  ) : (
                    r.status === "completed" && <Pill className="text-muted-foreground">Draft</Pill>
                  )}
                </span>
              </TableCell>
              <TableCell>
                <div className="flex items-center justify-end gap-0.5">
                  <Button size="icon-sm" variant="ghost" aria-label="View report" title="View" render={<Link href={`/reports/${r.id}`} />}>
                    <Eye />
                  </Button>
                  {r.status === "completed" && <ExportButtons base={`/api/reports/${r.id}`} compact />}
                  {can("reports.delete") && (
                    <Button size="icon-sm" variant="ghost" aria-label="Delete report" title="Delete" onClick={() => void remove(r)}>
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
