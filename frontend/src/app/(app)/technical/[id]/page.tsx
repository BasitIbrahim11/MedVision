"use client";

import { useParams, useRouter } from "next/navigation";
import { useEffect } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { Analysis } from "@/lib/types";

/** Earlier links to an analysis's technical page now open the dedicated Findings Review section for its study. */
export default function TechnicalRedirect() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { data, error } = useApi<Analysis>(`/analyses/${id}`);
  useEffect(() => {
    if (data) router.replace(`/findings-review?study=${data.study_id}`);
    else if (error) router.replace("/findings-review");
  }, [data, error, router]);
  return <Skeleton className="h-[640px] rounded-2xl" />;
}
