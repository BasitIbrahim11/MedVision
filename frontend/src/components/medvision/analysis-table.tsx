"use client";

import { Eye } from "lucide-react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { AnalysisSummary } from "@/lib/types";
import { SortHead, type SortState, SrCell, SrHead } from "./data-table";
import { fmtDate, JobStatus, ModalityBadge, Pill } from "./primitives";

export const analysisSorters: Record<string, (a: AnalysisSummary) => string | number> = {
  study: (a) => a.study_title.toLowerCase(),
  modality: (a) => a.modality,
  date: (a) => a.completed_at ?? a.created_at,
  status: (a) => a.status,
  runtime: (a) => a.runtime_ms,
  outcome: (a) => a.assessment ?? "",
};

const OUTCOME: Record<string, { label: string; className: string }> = {
  abnormal: { label: "Abnormality identified", className: "border-st-suspected/40 text-st-suspected" },
  indeterminate: { label: "Indeterminate", className: "border-border text-muted-foreground" },
  normal: { label: "No abnormality identified", className: "border-st-confirmed/35 text-st-confirmed" },
  not_assessed: { label: "Not assessed", className: "border-border text-muted-foreground" },
};

/** Disease Diagnosis history = completed analyses of studies with a diagnostic workflow. */
export const isDiagnosis = (a: AnalysisSummary) => a.status === "completed" && a.supported !== false;

/**
 * Stored analyses as a table, for Image Analysis ("analysis": runtime, View Results) or Disease Diagnosis
 * ("diagnosis": outcome and positive findings, View Diagnosis). Results reopen from storage; nothing is re-run.
 * Sortable when a sort state is given; `offset` = rows before this page (Sr. No. on paginated tables).
 */
export function AnalysisTable({
  rows,
  variant = "analysis",
  offset = 0,
  sort,
  onSort,
}: {
  rows: AnalysisSummary[];
  variant?: "analysis" | "diagnosis";
  offset?: number;
  sort?: SortState;
  onSort?: (s: SortState) => void;
}) {
  const head = (k: string, label: string) => (sort && onSort ? <SortHead k={k} label={label} state={sort} onSort={onSort} /> : <TableHead>{label}</TableHead>);
  const diagnosis = variant === "diagnosis";
  return (
    <div className="overflow-x-auto rounded-xl border">
      <Table>
        <TableHeader>
          <TableRow>
            <SrHead />
            {head("study", "Study")}
            {head("modality", "Modality")}
            {head("date", diagnosis ? "Completed" : "Analysed")}
            {diagnosis ? head("outcome", "Outcome") : head("runtime", "Runtime")}
            {head("status", "Status")}
            <TableHead className="text-right">Action</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((a, i) => {
            const outcome = OUTCOME[a.assessment ?? ""];
            return (
              <TableRow key={a.id}>
                <SrCell n={offset + i + 1} />
                <TableCell className="max-w-64 truncate font-medium">{a.study_title}</TableCell>
                <TableCell>
                  <ModalityBadge code={a.modality} />
                </TableCell>
                <TableCell className="text-xs whitespace-nowrap">{fmtDate(a.completed_at ?? a.created_at)}</TableCell>
                {diagnosis ? (
                  <TableCell className="max-w-80 whitespace-normal">
                    <span className="flex flex-wrap items-center gap-1">
                      {outcome && <Pill className={outcome.className}>{outcome.label}</Pill>}
                      {a.positive_findings.map((n) => (
                        <Pill key={n} className="text-foreground">
                          {n}
                        </Pill>
                      ))}
                    </span>
                  </TableCell>
                ) : (
                  <TableCell className="font-mono text-xs">{a.runtime_ms ? `${(a.runtime_ms / 1000).toFixed(1)} s` : "—"}</TableCell>
                )}
                <TableCell>
                  <span className="flex items-center gap-1">
                    <JobStatus status={a.status} />
                    {!diagnosis && a.supported === false && <Pill className="text-muted-foreground">description only</Pill>}
                  </span>
                </TableCell>
                <TableCell className="text-right">
                  {a.status === "completed" && (
                    <Button
                      size="sm"
                      variant="outline"
                      render={<Link href={diagnosis ? `/diagnosis?study=${a.study_id}` : `/analysis?study=${a.study_id}&analysis=${a.id}`} />}
                    >
                      <Eye /> {diagnosis ? "View Diagnosis" : "View Results"}
                    </Button>
                  )}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}
