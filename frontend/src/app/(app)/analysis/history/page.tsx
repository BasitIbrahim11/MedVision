"use client";

import { AnalysisHistory } from "@/components/medvision/analysis-history";

/** Every image analysis in the user's record scope; results reopen from storage without re-running. */
export default function AnalysisHistoryPage() {
  return <AnalysisHistory variant="analysis" />;
}
