"use client";

import { ClipboardList, Sparkles, Stethoscope } from "lucide-react";
import { BatchPanel } from "@/components/medvision/batch-panel";
import { SectionHistory } from "@/components/medvision/section-history";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useReducer, useState } from "react";
import { toast } from "sonner";
import {
  DetailToggle,
  EmptyState,
  Notice,
  PageHeader,
  Pill,
} from "@/components/medvision/primitives";
import { useCan, usePreferredDetail } from "@/components/medvision/providers";
import {
  AnalysisProgress,
  StudyPicker,
  useFreshWorkspace,
  useSelectedStudy,
  useStudyAnalysis,
} from "@/components/medvision/study-picker";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import type { Analysis, Detail, Finding, TreatmentBrief } from "@/lib/types";

/** Same eligibility rule as the backend (services/treatment.positive_findings). */
function eligible(a: Analysis | undefined): Finding[] {
  if (!a?.result) return [];
  const rejected = new Set(
    Object.entries(a.reviews ?? {})
      .filter(([, r]) => r.decision === "rejected")
      .map(([k]) => k),
  );
  return a.result.findings.filter(
    (f) =>
      (f.status === "suspected" || f.status === "present") &&
      !f.exploratory &&
      f.model_id !== "xrv-densenet121-all" &&
      !rejected.has(f.id) &&
      f.category !== "density",
  );
}

function Treatment() {
  const router = useRouter();
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const analysis = state.analysis;
  const preferred = usePreferredDetail();
  const [chosen, setDetail] = useState<Detail | null>(null);
  const detail = chosen ?? preferred;
  const [busy, setBusy] = useState(false);
  const can = useCan();
  const [context, setContext] = useState("");
  const [historyKey, refreshHistory] = useReducer((n: number) => n + 1, 0);
  const findings = eligible(analysis);
  const category = analysis?.result?.assessment?.category;

  async function create() {
    if (!analysis) return;
    setBusy(true);
    try {
      const b = await api<TreatmentBrief>("/treatment", {
        method: "POST",
        json: {
          analysis_id: analysis.id,
          finding_ids: [],
          detail,
          patient_context: context,
        },
      });
      router.push(`/treatment/${b.id}`);
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false); // the page stays mounted in the background after navigating: never leave it loading
    }
  }

  return (
    <>
      <PageHeader
        icon={Stethoscope}
        title="Treatment & Clinical Management"
        description="Evidence-based management information for the conditions supported by a selected image: established treatments, the role of common medicines, procedures, follow-up and when to seek urgent care."
        actions={
          <>
            {can("treatment.create") && (
              <BatchPanel
                kind="treatment"
                label="Generate All Treatment Summaries"
                description={`Each selected study gets its own treatment and clinical management summary at the chosen depth for the positive findings of its current analysis, with guideline evidence. Studies are analysed first when needed. A study without a positive finding gets the stored "no abnormality" or "inconclusive" summary (no condition is invented); studies without a validated diagnostic model are skipped; a completed summary of the current analysis at the same depth is reused.`}
                detail={detail}
                review={(it) => (it.treatment_id ? `/treatment/${it.treatment_id}` : null)}
                onProgress={refreshHistory}
              />
            )}
            <Button variant="outline" render={<Link href="/treatment/summaries" />}>
              <ClipboardList /> All Treatment and Clinical Management
            </Button>
          </>
        }
      />
      <div className="grid gap-4 lg:grid-cols-[440px_minmax(0,1fr)]">
        <div className="min-w-0 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Study</CardTitle>
              <CardDescription>
                Management information covers the conditions supported by this
                image.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <StudyPicker value={studyId} onChange={setStudyId} />
              {studyId && !analysis && <AnalysisProgress state={state} />}
              {analysis?.result && findings.length === 0 && (
                <Notice
                  tone="info"
                  title={
                    category === "indeterminate"
                      ? "Inconclusive image"
                      : "No abnormality identified"
                  }
                >
                  {category === "indeterminate"
                    ? "The analysis could not decide whether this image is normal or abnormal, so no condition-specific treatment is suggested. Clinical assessment and, if needed, further imaging can resolve this."
                    : "No condition-specific treatment information is needed for this image. This does not rule out disease; if symptoms or clinical concern persist, a qualified clinician should evaluate the patient."}
                </Notice>
              )}
              {findings.length > 0 && (
                <>
                  <div>
                    <p className="mb-1 text-xs text-muted-foreground">
                      Conditions covered
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {findings.map((f) => (
                        <Pill
                          key={f.id}
                          className={
                            f.urgency === "urgent"
                              ? "border-st-urgent/40 text-st-urgent"
                              : "text-foreground"
                          }
                        >
                          {f.label}
                        </Pill>
                      ))}
                    </div>
                  </div>
                  <div className="space-y-1">
                    <label
                      htmlFor="ctx"
                      className="text-xs text-muted-foreground"
                    >
                      Clinical context (optional): age, symptoms, relevant
                      history, current medicines
                    </label>
                    <Textarea
                      id="ctx"
                      value={context}
                      onChange={(e) => setContext(e.target.value)}
                      className="min-h-16 text-sm"
                    />
                  </div>
                  <DetailToggle value={detail} onChange={setDetail} />
                  <Button
                    className="w-full"
                    disabled={busy || !can("treatment.create")}
                    onClick={() => void create()}
                  >
                    <Sparkles />{" "}
                    {busy ? "Preparing…" : "Prepare management information"}
                  </Button>
                  <p className="text-[11px] text-muted-foreground">
                    Educational, guideline-based information. It does not
                    prescribe: medicines, doses and treatment decisions for an
                    individual patient need a qualified clinician.
                  </p>
                </>
              )}
            </CardContent>
          </Card>
        </div>
        <div className="min-w-0">
          {analysis ? (
            <StudyViewer key={analysis.id} analysis={analysis} height={640} />
          ) : (
            <EmptyState
              icon={Stethoscope}
              title={studyId ? "Preparing the image…" : "Select a study"}
            >
              {studyId
                ? "The image appears here with its findings outlined."
                : "Choose a study to see its image here."}
            </EmptyState>
          )}
        </div>
      </div>
      <SectionHistory section="treatment" refreshKey={historyKey} studyId={studyId || undefined} />
    </>
  );
}

function FreshTreatment() {
  const epoch = useFreshWorkspace(["study"]);
  return <Treatment key={epoch} />;
}

export default function TreatmentPage() {
  return (
    <Suspense>
      <FreshTreatment />
    </Suspense>
  );
}
