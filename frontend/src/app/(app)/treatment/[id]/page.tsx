"use client";

import {
  BadgeCheck,
  ChevronDown,
  ClipboardList,
  Crosshair,
  LoaderCircle,
  Pill as PillIcon,
  Stethoscope,
} from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { GroundedText } from "@/components/medvision/grounded-text";
import { StudyViewer } from "@/components/medvision/study-viewer";
import {
  ExportButtons,
  fmtDate,
  JobStatus,
  Notice,
  PageHeader,
  Pill,
} from "@/components/medvision/primitives";
import { useReadyNotice } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi, usePolling } from "@/lib/hooks";
import type { Analysis, TreatmentBrief } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function BriefPage() {
  const { id } = useParams<{ id: string }>();
  const { data: brief } = usePolling<TreatmentBrief>(`/treatment/${id}`);
  useReadyNotice(brief?.status, "Treatment summary");
  const { data: analysis } = useApi<Analysis>(
    brief?.analysis_id ? `/analyses/${brief.analysis_id}` : null,
  );
  const [labels, setLabels] = useState(false);
  if (!brief) return <Skeleton className="h-[600px] rounded-xl" />;
  const c = brief.content;
  const text = (c.sections ?? [])
    .map((s) => `## ${s.title}\n${s.body}`)
    .join("\n\n");

  return (
    <>
      <PageHeader
        back={{ href: "/treatment?fresh=1", label: "Treatment" }}
        icon={Stethoscope}
        title={`Clinical management: ${brief.condition}`}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <JobStatus status={brief.status} />
            <span>prepared {fmtDate(brief.created_at)}</span>
            {brief.reviewed_by && (
              <Pill className="border-st-confirmed/30 text-st-confirmed">
                <BadgeCheck className="size-3" /> reviewed by{" "}
                {brief.reviewed_by}
              </Pill>
            )}
          </span>
        }
        actions={
          <>
            <Button variant="outline" render={<Link href="/treatment/summaries" />}>
              <ClipboardList /> All Treatment and Clinical Management
            </Button>
            {analysis && (
              <Button variant="outline" render={<Link href={`/diagnosis?study=${analysis.study_id}`} />}>
                <Crosshair /> Findings on the image
              </Button>
            )}
            {brief.status === "completed" && <ExportButtons base={`/api/treatment/${brief.id}`} />}
          </>
        }
      />
      {brief.status === "failed" && (
        <Notice tone="danger" title="Preparation failed">
          {brief.error}
        </Notice>
      )}
      {(brief.status === "queued" || brief.status === "running") && (
        <Card>
          <CardContent className="flex items-center gap-3 text-sm">
            <LoaderCircle className="size-5 animate-spin text-primary" />{" "}
            Retrieving treatment guidelines and evidence, then preparing the
            summary…
          </CardContent>
        </Card>
      )}
      {brief.status === "completed" && c.no_abnormality && (
        <Notice tone="info" title={c.message ?? "No abnormality identified"}>
          {c.note}
        </Notice>
      )}
      {brief.status === "completed" && !c.no_abnormality && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,520px)]">
          <div className="min-w-0 space-y-4">
            <p className="rounded-lg border bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
              {c.safety_notice}
            </p>
            {(c.findings ?? []).length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <span className="text-muted-foreground">
                  Based on the image findings:
                </span>
                {c.findings!.map((f) => (
                  <Pill
                    key={f.id}
                    className={cn(
                      f.confirmed && "border-st-confirmed/30 text-st-confirmed",
                    )}
                  >
                    {f.confirmed && <BadgeCheck className="size-3" />} {f.label}
                  </Pill>
                ))}
              </div>
            )}
            {c.patient_context && (
              <p className="rounded-lg border bg-muted/30 px-3 py-2 text-xs">
                <span className="font-medium">
                  Clinical context you provided:{" "}
                </span>
                {c.patient_context}
              </p>
            )}
            {(c.urgent_findings ?? []).length > 0 && (
              <Notice tone="danger" title="Urgent assessment recommended">
                {c.urgent_findings!.map((u) => (
                  <p key={u}>{u}</p>
                ))}
              </Notice>
            )}
            <Card>
              <CardContent>
                <GroundedText
                  text={text}
                  evidence={c.evidence}
                  verification={c.verification}
                />
              </CardContent>
            </Card>
            {(c.medication_labels ?? []).length > 0 && (
              <Card>
                <CardContent className="space-y-2">
                  <button
                    type="button"
                    className="flex w-full items-center gap-2 text-left text-sm font-medium"
                    aria-expanded={labels}
                    onClick={() => setLabels((o) => !o)}
                  >
                    <PillIcon className="size-4 text-primary" /> Official
                    medicine safety information ({c.medication_labels!.length})
                    <ChevronDown
                      className={cn(
                        "ml-auto size-4 transition-transform",
                        labels && "rotate-180",
                      )}
                    />
                  </button>
                  {labels &&
                    c.medication_labels!.map((m) => (
                      <div key={m.id} className="rounded-lg border p-3">
                        <a
                          href={m.url ?? "#"}
                          target="_blank"
                          rel="noreferrer"
                          className="text-sm font-medium hover:text-primary"
                        >
                          {m.title}
                        </a>
                        <p className="text-[11px] text-muted-foreground">
                          {m.source} · label effective {m.published ?? "n/a"} ·
                          dosage sections omitted
                        </p>
                        <p className="mt-2 line-clamp-6 text-xs whitespace-pre-line text-foreground/80">
                          {m.excerpt}
                        </p>
                      </div>
                    ))}
                </CardContent>
              </Card>
            )}
          </div>
          {analysis && (
            <div className="min-w-0 xl:sticky xl:top-20 xl:self-start">
              <StudyViewer analysis={analysis} height={560} />
            </div>
          )}
        </div>
      )}
    </>
  );
}
