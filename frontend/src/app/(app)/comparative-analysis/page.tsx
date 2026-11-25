"use client";

import { Columns2, History, LoaderCircle, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ImageViewer } from "@/components/medvision/image-viewer";
import { DetailToggle, Notice, PageHeader } from "@/components/medvision/primitives";
import { useCan, usePreferredDetail } from "@/components/medvision/providers";
import { StudyPicker, useFreshWorkspace, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Comparison, Detail, Study } from "@/lib/types";

type StudyState = ReturnType<typeof useStudyAnalysis>;

function Side({
  label,
  studyId,
  onChange,
  exclude,
  state,
}: {
  label: string;
  studyId: string;
  onChange: (id: string) => void;
  exclude: string[];
  state: StudyState;
}) {
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  const series = study?.series[0]?.id;
  const problem = state.error ?? state.failed?.error;
  return (
    <div className="min-w-0 space-y-2">
      <div className="flex items-center gap-2">
        <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-primary/15 text-sm font-semibold text-primary ring-1 ring-primary/30">
          {label}
        </span>
        <StudyPicker value={studyId} onChange={onChange} exclude={exclude} label={`Image ${label}`} className="flex-1" />
      </div>
      {problem && (
        <Notice tone="danger" title={`Image ${label} cannot be compared yet`}>
          {problem}
        </Notice>
      )}
      {state.analysis ? (
        <StudyViewer key={state.analysis.id} analysis={state.analysis} title={study?.title} height={500} />
      ) : series ? (
        <ImageViewer key={series} seriesId={series} title={study?.title} height={500} />
      ) : (
        <div className="grid h-[500px] place-items-center rounded-2xl border border-dashed text-sm text-muted-foreground">
          Select image {label}
        </div>
      )}
    </div>
  );
}

function Compare() {
  const router = useRouter();
  const can = useCan();
  const [a, setA] = useSelectedStudy();
  const [b, setB] = useSelectedStudy("b");
  const preferred = usePreferredDetail();
  const [chosen, setDetail] = useState<Detail | null>(null);
  const detail = chosen ?? preferred;
  // one request at a time: the ref blocks a second click before React re-renders the disabled button
  const inFlight = useRef(false);
  const [busy, setBusy] = useState(false);
  const sa = useStudyAnalysis(a);
  const sb = useStudyAnalysis(b);
  const { data: comparisons, reload: reloadComparisons } = useApi<Comparison[]>("/comparisons");
  // Next keeps this page mounted (hidden) while another route is shown and re-runs effects when it is revealed:
  // refresh the stored comparisons then, so a comparison finished meanwhile is offered for reopening.
  useEffect(() => reloadComparisons(), [reloadComparisons]);
  const ready = !!sa.analysis && !!sb.analysis;
  const ids = ready ? [sa.analysis!.id, sb.analysis!.id] : [];
  const existing = comparisons?.find(
    (c) => c.status === "completed" && c.detail === detail && c.analysis_ids.length === 2 && c.analysis_ids.every((x, i) => x === ids[i]),
  );
  const preparing = !!a && !!b && !ready && !sa.failed && !sb.failed && !sa.error && !sb.error;

  async function run() {
    if (inFlight.current || !ready) return;
    inFlight.current = true;
    setBusy(true);
    try {
      const c = await api<Comparison>("/comparisons", { method: "POST", json: { analysis_ids: ids, detail } });
      router.push(`/comparative-analysis/${c.id}`);
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      // always released (success, failure, navigation): this page stays mounted in the background after navigating
      // away, so a loading state that is only cleared on error would still be showing when the user comes back
      inFlight.current = false;
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        icon={Columns2}
        title="Comparative Analysis"
        description="Compare two studies side by side: anatomical similarities and differences, how abnormalities compare, measured changes where they can be measured reliably, and a comparative impression."
        actions={
          <Button variant="outline" render={<Link href="/comparative-analysis/history" />}>
            <History /> Previous Comparisons
          </Button>
        }
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <Side label="A" studyId={a} onChange={setA} exclude={b ? [b] : []} state={sa} />
        <Side label="B" studyId={b} onChange={setB} exclude={a ? [a] : []} state={sb} />
      </div>
      <Card className="mt-4">
        <CardContent className="flex flex-col gap-3 lg:flex-row lg:items-center">
          <div className="flex items-center gap-3">
            <span className="text-sm font-medium">Comparison detail</span>
            <DetailToggle value={detail} onChange={setDetail} />
          </div>
          <p className="text-xs text-muted-foreground lg:flex-1">
            {detail === "short"
              ? "Short: the key differences and a brief impression."
              : detail === "balanced"
                ? "Balanced: structured comparison with brief explanations under each heading."
                : "Detailed: comprehensive anatomical and structural comparison, every measurement, and a detailed impression."}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {existing && (
              <Button variant="outline" render={<Link href={`/comparative-analysis/${existing.id}`} />}>
                Open existing comparison
              </Button>
            )}
            <Button size="lg" disabled={!ready || busy || !can("comparisons.create")} onClick={() => void run()}>
              {busy ? <LoaderCircle className="animate-spin" /> : <Sparkles />} Compare Image A with Image B
            </Button>
          </div>
        </CardContent>
      </Card>
      {preparing && (
        <p className="mt-2 flex items-center gap-2 text-xs text-muted-foreground" aria-live="polite">
          <LoaderCircle className="size-3.5 animate-spin" />
          Preparing the image analyses (
          {[!sa.analysis && "A", !sb.analysis && "B"].filter(Boolean).join(" and ")})… each study is analysed once and then reused.
        </p>
      )}
      {existing && (
        <p className="mt-2 text-xs text-muted-foreground">
          These two images were already compared at this detail level; open the stored comparison instead of generating it again, or
          compare again to produce a new one.
        </p>
      )}
    </>
  );
}

function FreshCompare() {
  const epoch = useFreshWorkspace(["study", "b"]);
  return <Compare key={epoch} />;
}

export default function ComparativeAnalysisPage() {
  return (
    <Suspense>
      <FreshCompare />
    </Suspense>
  );
}
