"use client";

import { ArrowRight, Columns2, LoaderCircle, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { toast } from "sonner";
import { ImageViewer } from "@/components/medvision/image-viewer";
import { EmptyState, fmtDate, JobStatus, PageHeader } from "@/components/medvision/primitives";
import { StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Analysis, Comparison, Study } from "@/lib/types";

function Side({
  label,
  studyId,
  onChange,
  exclude,
  analysis,
}: {
  label: string;
  studyId: string;
  onChange: (id: string) => void;
  exclude: string[];
  analysis?: Analysis;
}) {
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  const series = study?.series[0]?.id;
  return (
    <div className="min-w-0 space-y-2">
      <div className="flex items-center gap-2">
        <span className="grid size-7 shrink-0 place-items-center rounded-md bg-primary/10 text-sm font-semibold text-primary">
          {label}
        </span>
        <StudyPicker value={studyId} onChange={onChange} exclude={exclude} label={`Image ${label}`} className="flex-1" />
      </div>
      {analysis ? (
        <StudyViewer key={analysis.id} analysis={analysis} title={study?.title} height={520} />
      ) : series ? (
        <ImageViewer key={series} seriesId={series} title={study?.title} height={520} />
      ) : (
        <div className="grid h-[520px] place-items-center rounded-xl border border-dashed text-sm text-muted-foreground">
          Select image {label}
        </div>
      )}
    </div>
  );
}

function Compare() {
  const router = useRouter();
  const [a, setA] = useSelectedStudy();
  const [b, setB] = useSelectedStudy("b");
  const [busy, setBusy] = useState(false);
  const sa = useStudyAnalysis(a);
  const sb = useStudyAnalysis(b);
  const { data: comparisons } = useApi<Comparison[]>("/comparisons");
  const ready = !!sa.analysis && !!sb.analysis;

  async function run() {
    setBusy(true);
    try {
      const c = await api<Comparison>("/comparisons", {
        method: "POST",
        json: { analysis_ids: [sa.analysis!.id, sb.analysis!.id] },
      });
      router.push(`/comparative-analysis/${c.id}`);
    } catch (e) {
      toast.error((e as Error).message);
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        icon={Columns2}
        title="Comparative Analysis"
        description="Compare two studies: anatomical similarities and differences, how abnormalities compare, measured changes where they can be measured reliably, and a comparative clinical impression."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <Side label="A" studyId={a} onChange={setA} exclude={b ? [b] : []} analysis={sa.analysis} />
        <Side label="B" studyId={b} onChange={setB} exclude={a ? [a] : []} analysis={sb.analysis} />
      </div>
      <div className="my-4 flex flex-wrap items-center gap-3">
        <Button size="lg" disabled={!ready || busy} onClick={() => void run()}>
          {busy ? <LoaderCircle className="animate-spin" /> : <Sparkles />} Compare image A with image B
        </Button>
        {a && b && !ready && (
          <span className="flex items-center gap-2 text-xs text-muted-foreground">
            <LoaderCircle className="size-3.5 animate-spin" /> Preparing the image analyses…
          </span>
        )}
      </div>
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Previous comparisons</CardTitle>
        </CardHeader>
        <CardContent className="space-y-1">
          {!comparisons?.length ? (
            <EmptyState icon={Columns2} title="No comparisons yet" />
          ) : (
            comparisons.map((c) => (
              <Link
                key={c.id}
                href={`/comparative-analysis/${c.id}`}
                className="flex items-center gap-2 rounded-lg px-2 py-2 text-sm hover:bg-muted"
              >
                <span className="flex min-w-0 flex-1 items-center gap-1 truncate">
                  {(c.result.analyses ?? []).map((x, i) => (
                    <span key={x.id} className="flex items-center gap-1 truncate">
                      {i > 0 && <ArrowRight className="size-3 shrink-0 text-muted-foreground" />}
                      {x.title}
                    </span>
                  ))}
                  {!c.result.analyses && `${c.analysis_ids.length} studies`}
                </span>
                <span className="hidden text-xs text-muted-foreground sm:block">{fmtDate(c.created_at)}</span>
                <JobStatus status={c.status} />
              </Link>
            ))
          )}
        </CardContent>
      </Card>
    </>
  );
}

export default function ComparativeAnalysisPage() {
  return (
    <Suspense>
      <Compare />
    </Suspense>
  );
}
