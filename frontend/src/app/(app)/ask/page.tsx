"use client";

import { BookOpenText, Crosshair, MessagesSquare } from "lucide-react";
import Link from "next/link";
import { Suspense } from "react";
import { ChatWorkspace } from "@/components/medvision/chat";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { EmptyState, PageHeader } from "@/components/medvision/primitives";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { Button } from "@/components/ui/button";

function StudyImage({ studyId }: { studyId: string }) {
  const state = useStudyAnalysis(studyId);
  if (!state.analysis) return <AnalysisProgress state={state} />;
  return (
    <div className="space-y-1.5">
      <StudyViewer key={state.analysis.id} analysis={state.analysis} height={380} />
      <Button size="xs" variant="ghost" render={<Link href={`/diagnosis?study=${studyId}`} />}>
        <Crosshair /> Open in Disease Diagnosis
      </Button>
    </div>
  );
}

function Ask() {
  const [studyId, setStudyId] = useSelectedStudy();
  return (
    <>
      <PageHeader
        icon={MessagesSquare}
        title="Ask Medical AI"
        description="Ask about a study from your Image Library: what it shows, where the abnormalities are, a report, a comparison with another study or clinical management."
        actions={<StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />}
      />
      {studyId ? (
        <ChatWorkspace
          key={studyId}
          kind="assistant"
          studyId={studyId}
          intro="Select a medical study and ask questions about its imaging findings."
          header={<StudyImage studyId={studyId} />}
        />
      ) : (
        <EmptyState icon={MessagesSquare} title="Select a study to ask about">
          Select a medical study and ask questions about its imaging findings. For general medical questions use{" "}
          <Link href="/knowledge" className="inline-flex items-center gap-1 text-primary">
            <BookOpenText className="size-3.5" /> Medical Knowledge
          </Link>
          .
        </EmptyState>
      )}
    </>
  );
}

export default function AskPage() {
  return (
    <Suspense>
      <Ask />
    </Suspense>
  );
}
