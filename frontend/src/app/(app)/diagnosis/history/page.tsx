"use client";

import { AnalysisHistory } from "@/components/medvision/analysis-history";

/** Every completed disease assessment in the user's record scope, opened from storage without re-running. */
export default function DiagnosisHistoryPage() {
  return <AnalysisHistory variant="diagnosis" />;
}
