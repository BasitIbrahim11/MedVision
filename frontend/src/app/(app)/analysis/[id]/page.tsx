"use client";

import { useParams, useRouter } from "next/navigation";
import { useEffect } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { Analysis } from "@/lib/types";

/** Older links point at one analysis: open its study in Image Analysis (which reuses the current analysis). */
export default function AnalysisRedirect() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { data, error } = useApi<Analysis>(`/analyses/${id}`);
  useEffect(() => {
    if (data) router.replace(`/analysis?study=${data.study_id}`);
  }, [data, router]);
  return error ? <p className="text-sm text-muted-foreground">{error}</p> : <Skeleton className="h-[480px] rounded-xl" />;
}
