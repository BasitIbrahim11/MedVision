"use client";

import { FileText, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { toast } from "sonner";
import { DetailToggle, EmptyState, fmtDate, JobStatus, PageHeader, Pill } from "@/components/medvision/primitives";
import { usePreferredDetail } from "@/components/medvision/providers";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Detail, Report } from "@/lib/types";

function Reports() {
  const router = useRouter();
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const analysisId = state.analysis?.id ?? "";
  const preferred = usePreferredDetail();
  const [chosen, setDetail] = useState<Detail | null>(null);
  const detail = chosen ?? preferred;
  // reports always belong to the selected study (all reports when none is selected)
  const { data: reports } = useApi<Report[]>(studyId ? `/reports?study_id=${studyId}` : "/reports");

  async function create() {
    try {
      const r = await api<Report>("/reports", { method: "POST", json: { analysis_id: analysisId, detail } });
      router.push(`/reports/${r.id}`);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <>
      <PageHeader
        icon={FileText}
        title="Imaging Reports"
        description="Radiology-style reports that describe the selected image only: examination, image quality, systematic findings, localised abnormalities, measurements, impression and differential considerations."
      />
      <div className="grid gap-4 lg:grid-cols-[400px_minmax(0,1fr)]">
        <div className="min-w-0 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Generate a report</CardTitle>
              <CardDescription>
                Short (findings and impression), Balanced (adds differential considerations) or Detailed. Export as PDF
                or DOCX.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <StudyPicker value={studyId} onChange={setStudyId} />
              {studyId && !state.analysis && <AnalysisProgress state={state} />}
              <DetailToggle value={detail} onChange={setDetail} />
              <Button className="w-full" disabled={!analysisId} onClick={() => void create()}>
                <Sparkles /> Generate report
              </Button>
              <p className="text-[11px] text-muted-foreground">
                The report describes the selected image only. It is generated automatically and is not a clinician-signed
                diagnosis.
              </p>
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">{studyId ? "Reports for this study" : "All reports"}</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {!reports?.length ? (
                <EmptyState icon={FileText} title="No reports yet" />
              ) : (
                reports.map((r) => (
                  <Link key={r.id} href={`/reports/${r.id}`} className="flex items-center gap-3 rounded-lg px-2 py-2 text-sm hover:bg-muted">
                    <span className="min-w-0 flex-1 truncate">{r.content.title ?? "Report"}</span>
                    <Pill className="text-muted-foreground capitalize">{r.detail}</Pill>
                    <span className="hidden text-xs text-muted-foreground sm:block">{fmtDate(r.created_at)}</span>
                    <JobStatus status={r.status} />
                  </Link>
                ))
              )}
            </CardContent>
          </Card>
        </div>
        <div className="min-w-0">
          {state.analysis ? (
            <StudyViewer key={state.analysis.id} analysis={state.analysis} height={640} />
          ) : (
            <EmptyState icon={FileText} title={studyId ? "Preparing the image…" : "Select a study"}>
              {studyId ? "The image appears here with its findings outlined." : "Choose a study to see its image here."}
            </EmptyState>
          )}
        </div>
      </div>
    </>
  );
}

export default function ReportsPage() {
  return (
    <Suspense>
      <Reports />
    </Suspense>
  );
}
