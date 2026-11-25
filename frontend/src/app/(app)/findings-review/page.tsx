"use client";

import { ClipboardCheck } from "lucide-react";
import { Suspense } from "react";
import { FindingsReview, FindingsReviewHeaderNote } from "@/components/medvision/findings-review";
import { EmptyState, Notice, PageHeader } from "@/components/medvision/primitives";
import { useAuth, useCan } from "@/components/medvision/providers";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { useApi } from "@/lib/hooks";
import type { Study } from "@/lib/types";

function Review() {
  const { user } = useAuth();
  const can = useCan();
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  if (user && !can("findings.review") && !can("findings.view"))
    return (
      <Notice tone="warn" title="Findings Review is not available for your role">
        Reviewing and confirming AI findings needs the findings-review permission. Ask an administrator if you need access.
      </Notice>
    );
  return (
    <>
      <PageHeader
        icon={ClipboardCheck}
        title="Findings Review"
        description={
          <>
            Detailed technical review of a study: localised abnormalities on the image, structured findings, anatomical observations,
            model details, and the review and sign-off history.
            <span className="mt-1 block text-xs">
              <FindingsReviewHeaderNote />
            </span>
          </>
        }
        actions={<StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />}
      />
      {!studyId ? (
        <EmptyState icon={ClipboardCheck} title="Select a study">
          Choose any study from the Image Library to review its findings.
        </EmptyState>
      ) : state.analysis && study ? (
        <FindingsReview key={state.analysis.id} analysis={state.analysis} study={study} onRerun={state.retry} />
      ) : (
        <AnalysisProgress state={state} />
      )}
    </>
  );
}

export default function FindingsReviewPage() {
  return (
    <Suspense>
      <Review />
    </Suspense>
  );
}
