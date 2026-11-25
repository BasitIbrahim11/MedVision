"use client";

import { FileText, Files, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useReducer, useState } from "react";
import { toast } from "sonner";
import { BatchPanel } from "@/components/medvision/batch-panel";
import { SectionHistory } from "@/components/medvision/section-history";
import { DetailToggle, EmptyState, PageHeader } from "@/components/medvision/primitives";
import { useCan, usePreferredDetail } from "@/components/medvision/providers";
import { AnalysisProgress, StudyPicker, useFreshWorkspace, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import type { Detail, Report } from "@/lib/types";

function Reports() {
  const router = useRouter();
  const can = useCan();
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const analysisId = state.analysis?.id ?? "";
  const preferred = usePreferredDetail();
  const [chosen, setDetail] = useState<Detail | null>(null);
  const detail = chosen ?? preferred;
  const [busy, setBusy] = useState(false);
  const [historyKey, refreshHistory] = useReducer((n: number) => n + 1, 0);

  async function create() {
    setBusy(true);
    try {
      const r = await api<Report>("/reports", { method: "POST", json: { analysis_id: analysisId, detail } });
      router.push(`/reports/${r.id}`);
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        icon={FileText}
        title="Imaging Reports"
        description="Radiology-style reports that describe the selected image only: examination, image quality, systematic findings, localised abnormalities, measurements, impression and differential considerations."
        actions={
          <>
            {can("reports.create") && (
              <BatchPanel
                kind="report"
                label="Generate Reports for Selected Studies"
                description="Each selected study gets its own imaging report at the chosen depth. Studies are analysed first when needed; a completed report of the current analysis at the same depth is reused."
                detail={detail}
                review={(it) => (it.report_id ? `/reports/${it.report_id}` : null)}
                onProgress={refreshHistory}
              />
            )}
            <Button variant="outline" render={<Link href="/reports/all" />}>
              <Files /> All Reports
            </Button>
          </>
        }
      />
      <div className="grid gap-4 lg:grid-cols-[400px_minmax(0,1fr)]">
        <Card className="self-start">
          <CardHeader>
            <CardTitle className="text-sm">Generate a report</CardTitle>
            <CardDescription>
              Short (findings and impression), Balanced (adds differential considerations) or Detailed. Export as PDF or DOCX.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <StudyPicker value={studyId} onChange={setStudyId} />
            {studyId && !state.analysis && <AnalysisProgress state={state} />}
            <DetailToggle value={detail} onChange={setDetail} />
            <Button className="w-full" disabled={!analysisId || busy || !can("reports.create")} onClick={() => void create()}>
              <Sparkles /> {busy ? "Starting…" : "Generate report"}
            </Button>
            {!can("reports.create") && <p className="text-[11px] text-muted-foreground">Your role can view reports but not generate them.</p>}
            <p className="text-[11px] text-muted-foreground">
              The report describes the selected image only. It is generated automatically and is not a clinician-signed diagnosis.
            </p>
          </CardContent>
        </Card>
        <div className="min-w-0">
          {state.analysis ? (
            <StudyViewer key={state.analysis.id} analysis={state.analysis} height={520} />
          ) : (
            <EmptyState icon={FileText} title={studyId ? "Preparing the image…" : "Select a study"}>
              {studyId ? "The image appears here with its findings outlined." : "Choose a study to see its image here."}
            </EmptyState>
          )}
        </div>
      </div>
      <SectionHistory section="report" refreshKey={historyKey} studyId={studyId || undefined} />
    </>
  );
}

function FreshReports() {
  const epoch = useFreshWorkspace(["study"]);
  return <Reports key={epoch} />;
}

export default function ReportsPage() {
  return (
    <Suspense>
      <FreshReports />
    </Suspense>
  );
}
