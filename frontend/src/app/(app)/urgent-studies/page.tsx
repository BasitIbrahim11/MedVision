"use client";

import { Eye, Siren } from "lucide-react";
import Link from "next/link";
import { FilterSummary, matches, SearchBox, SortHead, type SortState, sortRows, SrCell, SrHead } from "@/components/medvision/data-table";
import { ModalityFilter, NativeSelect } from "@/components/medvision/native-select";
import { EmptyState, fmtDate, ModalityBadge, PageHeader, Pill } from "@/components/medvision/primitives";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi, usePersistentState } from "@/lib/hooks";

interface UrgentRow {
  study_id: string;
  study_title: string;
  modality: string;
  analysis_id: string;
  finding: string;
  urgency: "urgent" | "follow_up";
  urgency_basis: string;
  review_state: "pending" | "confirmed" | "rejected" | "uncertain";
  study_date: string;
  analysed_at: string | null;
}
const URGENCY: Record<string, [string, string]> = {
  urgent: ["Urgent review", "border-st-urgent/40 bg-st-urgent/10 text-st-urgent"],
  follow_up: ["Follow-up", "border-st-suspected/40 text-st-suspected"],
};
const REVIEW: Record<string, [string, string]> = {
  pending: ["Awaiting review", "border-st-suspected/35 text-st-suspected"],
  confirmed: ["Clinician-confirmed", "border-st-confirmed/35 text-st-confirmed"],
  rejected: ["Rejected by clinician", "border-st-rejected/35 text-st-rejected"],
  uncertain: ["Marked uncertain", "text-muted-foreground"],
};
const INITIAL = { q: "", urgency: "urgent", review: "", modality: "", sort: "date", dir: "desc" as SortState["dir"] };

/** Studies with findings flagged for urgent review or follow-up, from each study's current analysis. */
export default function UrgentStudiesPage() {
  const { data } = useApi<UrgentRow[]>("/dashboard/urgent");
  const [f, set] = usePersistentState("mv:table:urgent", INITIAL);
  const all = data ?? [];
  const rows = sortRows(
    all.filter(
      (r) =>
        matches(f.q, r.study_title, r.finding) &&
        (!f.urgency || r.urgency === f.urgency) &&
        (!f.review || r.review_state === f.review) &&
        (!f.modality || r.modality === f.modality),
    ),
    f,
    {
      study: (r) => r.study_title.toLowerCase(),
      modality: (r) => r.modality,
      finding: (r) => r.finding.toLowerCase(),
      urgency: (r) => (r.urgency === "urgent" ? 0 : 1),
      date: (r) => r.study_date,
      review: (r) => r.review_state,
    },
  );
  const active = !!(f.q || f.urgency !== INITIAL.urgency || f.review || f.modality);
  return (
    <>
      <PageHeader
        back={{ href: "/dashboard", label: "Dashboard" }}
        icon={Siren}
        title="Urgent Studies"
        description="Studies whose current analysis reports a finding flagged for urgent clinician review or follow-up. The flag comes from the finding type, not from a clinician."
      />
      <Card>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search study or finding" label="Search urgent studies" />
            <div className="grid grid-cols-3 gap-2 lg:flex">
              <NativeSelect value={f.urgency} onChange={(e) => set({ urgency: e.target.value })} aria-label="Urgency" className="lg:w-44">
                <option value="urgent">Urgent review</option>
                <option value="follow_up">Follow-up</option>
                <option value="">Urgent and follow-up</option>
              </NativeSelect>
              <NativeSelect value={f.review} onChange={(e) => set({ review: e.target.value })} aria-label="Review status" className="lg:w-44">
                <option value="">Any review status</option>
                <option value="pending">Awaiting review</option>
                <option value="confirmed">Clinician-confirmed</option>
                <option value="rejected">Rejected</option>
                <option value="uncertain">Uncertain</option>
              </NativeSelect>
              <ModalityFilter value={f.modality} onChange={(modality) => set({ modality })} codes={all.map((r) => r.modality)} />
            </div>
            <FilterSummary shown={rows.length} total={all.length} active={active} onClear={() => set({ q: "", urgency: INITIAL.urgency, review: "", modality: "" })} noun="findings" />
          </div>
          {!data ? (
            <Skeleton className="h-48" />
          ) : !rows.length ? (
            <EmptyState icon={Siren} title={all.length ? "No study matches" : "No urgent studies"}>
              {all.length ? "Change the search or filters." : "No analysed study in your records has a finding flagged for urgent review or follow-up."}
            </EmptyState>
          ) : (
            <div className="overflow-x-auto rounded-xl border">
              <Table>
                <TableHeader>
                  <TableRow>
                    <SrHead />
                    <SortHead k="study" label="Study" state={f} onSort={set} />
                    <SortHead k="modality" label="Modality" state={f} onSort={set} />
                    <SortHead k="finding" label="Clinical finding" state={f} onSort={set} />
                    <SortHead k="urgency" label="Urgency" state={f} onSort={set} />
                    <SortHead k="date" label="Study date" state={f} onSort={set} />
                    <SortHead k="review" label="Review status" state={f} onSort={set} />
                    <TableHead className="text-right">Action</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((r, i) => (
                    <TableRow key={`${r.analysis_id}-${r.finding}`}>
                      <SrCell n={i + 1} />
                      <TableCell className="max-w-56 truncate font-medium">{r.study_title}</TableCell>
                      <TableCell>
                        <ModalityBadge code={r.modality} />
                      </TableCell>
                      <TableCell className="max-w-72 text-sm whitespace-normal">{r.finding}</TableCell>
                      <TableCell>
                        <Pill className={URGENCY[r.urgency][1]} title={r.urgency_basis}>
                          {URGENCY[r.urgency][0]}
                        </Pill>
                      </TableCell>
                      <TableCell className="text-xs whitespace-nowrap">{fmtDate(r.study_date)}</TableCell>
                      <TableCell>
                        <Pill className={REVIEW[r.review_state]?.[1]}>{REVIEW[r.review_state]?.[0] ?? r.review_state}</Pill>
                      </TableCell>
                      <TableCell className="text-right">
                        <Button size="sm" variant="outline" render={<Link href={`/diagnosis?study=${r.study_id}`} />}>
                          <Eye /> View Study
                        </Button>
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
