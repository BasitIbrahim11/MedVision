"use client";

import { Sparkles, Stethoscope } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { toast } from "sonner";
import {
  DetailToggle,
  EmptyState,
  fmtDate,
  JobStatus,
  Notice,
  PageHeader,
  Pill,
} from "@/components/medvision/primitives";
import { usePreferredDetail } from "@/components/medvision/providers";
import {
  AnalysisProgress,
  StudyPicker,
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
import { useApi } from "@/lib/hooks";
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
  const [context, setContext] = useState("");
  const { data: briefs } = useApi<TreatmentBrief[]>(
    studyId ? `/treatment?study_id=${studyId}` : "/treatment",
  );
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
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        icon={Stethoscope}
        title="Treatment & Clinical Management"
        description="Evidence-based management information for the conditions supported by a selected image: established treatments, the role of common medicines, procedures, follow-up and when to seek urgent care."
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
                    disabled={busy}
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
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">
                {studyId
                  ? "Management summaries for this study"
                  : "All management summaries"}
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {!briefs?.length ? (
                <EmptyState
                  icon={Stethoscope}
                  title="No management summaries yet"
                />
              ) : (
                briefs.map((b) => (
                  <Link
                    key={b.id}
                    href={`/treatment/${b.id}`}
                    className="flex items-center gap-3 rounded-lg px-2 py-2 text-sm hover:bg-muted"
                  >
                    <span className="min-w-0 flex-1 truncate">
                      {b.condition}
                    </span>
                    <span className="hidden text-xs text-muted-foreground sm:block">
                      {fmtDate(b.created_at)}
                    </span>
                    <JobStatus status={b.status} />
                  </Link>
                ))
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
    </>
  );
}

export default function TreatmentPage() {
  return (
    <Suspense>
      <Treatment />
    </Suspense>
  );
}
