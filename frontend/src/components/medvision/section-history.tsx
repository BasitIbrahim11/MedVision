"use client";

import { ClipboardList, Crosshair, FileText, History, type LucideIcon } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { AnalysisSummary, Report, TreatmentBrief } from "@/lib/types";
import { AnalysisTable, isDiagnosis } from "./analysis-table";
import { ReportsTable } from "./reports-table";
import { TreatmentTable } from "./treatment-table";

const RECENT = 10;

type Section = "analysis" | "diagnosis" | "report" | "treatment";
const SECTIONS: Record<Section, { title: string; icon: LucideIcon; href: string; path: string; noun: string }> = {
  analysis: { title: "Image Analysis History", icon: History, href: "/analysis/history", path: "/analyses?limit=200", noun: "analyses" },
  diagnosis: { title: "Disease Diagnosis History", icon: Crosshair, href: "/diagnosis/history", path: "/analyses?limit=200", noun: "assessments" },
  report: { title: "Imaging Reports History", icon: FileText, href: "/reports/all", path: "/reports?limit=200", noun: "reports" },
  treatment: { title: "Treatment History", icon: ClipboardList, href: "/treatment/summaries", path: "/treatment?limit=200", noun: "summaries" },
};

/**
 * The section's own history on its page (newest first): results of a "Run All" batch appear here as each study
 * finishes (`refreshKey` changes), without navigation or reload. "This study only" narrows it to the selected study;
 * the dedicated history page keeps the complete, filterable list.
 */
export function SectionHistory({ section, refreshKey, studyId }: { section: Section; refreshKey: number; studyId?: string }) {
  const s = SECTIONS[section];
  const [onlyStudy, setOnlyStudy] = useState(false);
  const scoped = onlyStudy && !!studyId;
  const path = `${s.path}${scoped ? `&study_id=${studyId}` : ""}`;
  const analyses = useApi<AnalysisSummary[]>(section === "analysis" || section === "diagnosis" ? path : null);
  const reports = useApi<Report[]>(section === "report" ? path : null);
  const briefs = useApi<TreatmentBrief[]>(section === "treatment" ? path : null);
  const { reload: r1 } = analyses;
  const { reload: r2 } = reports;
  const { reload: r3 } = briefs;
  useEffect(() => {
    if (!refreshKey) return;
    r1();
    r2();
    r3();
  }, [refreshKey, r1, r2, r3]);

  const reload = () => {
    r1();
    r2();
    r3();
  };
  const rowsA = (analyses.data ?? []).filter((a) => section === "analysis" || isDiagnosis(a));
  const total = section === "report" ? reports.data?.length : section === "treatment" ? briefs.data?.length : analyses.data && rowsA.length;
  const loaded = total !== undefined;
  const newest = <T extends { created_at: string }>(rows: T[]) => [...rows].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, RECENT);

  return (
    <Card className="mt-4">
      <CardHeader className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <CardTitle className="flex items-center gap-2">
            <s.icon className="size-4.5 text-primary" /> {s.title}
          </CardTitle>
          <CardDescription>
            {loaded && total ? `Latest ${Math.min(RECENT, total)} of ${total} ${s.noun}${scoped ? " for this study" : ""}, newest first.` : "Stored results open without running anything again."}
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {studyId && (
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
              <input type="checkbox" className="size-4 accent-primary" checked={onlyStudy} onChange={(e) => setOnlyStudy(e.target.checked)} />
              This study only
            </label>
          )}
          <Button size="sm" variant="outline" render={<Link href={s.href} />}>
            <History /> Full history
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        {!loaded ? (
          <Skeleton className="h-32" />
        ) : !total ? (
          <p className="rounded-xl border border-dashed p-4 text-center text-sm text-muted-foreground">No {s.noun} yet{scoped ? " for this study" : ""}.</p>
        ) : section === "report" ? (
          <ReportsTable reports={newest(reports.data ?? [])} onChanged={reload} />
        ) : section === "treatment" ? (
          <TreatmentTable briefs={newest(briefs.data ?? [])} onChanged={reload} />
        ) : (
          <AnalysisTable rows={newest(rowsA)} variant={section} />
        )}
      </CardContent>
    </Card>
  );
}
