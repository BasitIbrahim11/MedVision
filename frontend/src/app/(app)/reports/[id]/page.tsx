"use client";

import { BadgeCheck, Crosshair, Download, FileText, LoaderCircle } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";
import { useAuth } from "@/components/medvision/providers";
import { api, ApiError } from "@/lib/api";
import { GroundedText } from "@/components/medvision/grounded-text";
import { fmtDate, JobStatus, Notice, PageHeader, Pill } from "@/components/medvision/primitives";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { StudyViewer } from "@/components/medvision/study-viewer";
import { useApi, usePolling } from "@/lib/hooks";
import type { Analysis, Report } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Columns of reports generated before sections declared their own. */
const LEGACY_COLS: [string, string][] = [
  ["finding", "Finding"],
  ["status", "Status"],
  ["score", "Score"],
  ["location", "Location"],
  ["urgency", "Urgency"],
  ["evidence", "Evidence"],
];

export default function ReportPage() {
  const { id } = useParams<{ id: string }>();
  const { data: report, reload } = usePolling<Report>(`/reports/${id}`);
  const { user } = useAuth();
  // the image of the analysis this report was written from, so text and image always match
  const { data: analysis } = useApi<Analysis>(report ? `/analyses/${report.analysis_id}` : null);
  const [blocked, setBlocked] = useState<string | null>(null);
  if (!report) return <Skeleton className="h-[600px] rounded-xl" />;
  const c = report.content;
  const final = c.review_status === "final";
  const canSign = user?.role === "admin"; // clinician sign-off lives with the administrator tools

  async function finalise() {
    try {
      await api(`/reports/${id}/finalise`, { method: "POST" });
      setBlocked(null);
      toast.success("Finalising the report from the confirmed findings…");
      reload();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setBlocked(e.message);
      else toast.error((e as Error).message);
    }
  }

  return (
    <>
      <PageHeader
        icon={FileText}
        title={c.title ?? "Imaging report"}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <JobStatus status={report.status} />
            {final ? (
              <Pill className="border-st-confirmed/35 text-st-confirmed">
                <BadgeCheck className="size-3" /> Final · signed by {c.signed_by}
              </Pill>
            ) : (
              <Pill className="text-muted-foreground">AI-generated · not clinician-signed</Pill>
            )}
            <Pill className="capitalize">{report.detail}</Pill>
            {c.generated_at && <span>generated {fmtDate(c.generated_at)}</span>}

          </span>
        }
        actions={
          <>
            <Button variant="outline" render={<Link href={`/diagnosis?study=${c.study_id ?? ""}`} />}>
              <Crosshair /> Findings on image
            </Button>
            {report.status === "completed" && !final && canSign && (
              <Button onClick={() => void finalise()}>
                <BadgeCheck /> Sign off report
              </Button>
            )}
            {report.status === "completed" && (
              <>
                <Button variant="outline" render={<a href={`/api/reports/${id}/export?format=pdf`} />}>
                  <Download /> PDF
                </Button>
                <Button variant="outline" render={<a href={`/api/reports/${id}/export?format=docx`} />}>
                  <Download /> DOCX
                </Button>
              </>
            )}
          </>
        }
      />
      {report.status === "failed" && <Notice tone="danger" title="Report generation failed">{report.error}</Notice>}
      {(report.status === "queued" || report.status === "running") && (
        <Card>
          <CardContent className="flex items-center gap-3 text-sm">
            <LoaderCircle className="size-5 animate-spin text-primary" />
            {final ? "Rebuilding the report from the clinician-confirmed findings…" : "Writing the report: describing the findings, then the impression…"}
          </CardContent>
        </Card>
      )}
      {report.status === "completed" && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,560px)]">
          <Card className="min-w-0">
            <CardContent className="space-y-5">
              {blocked && (
                <Notice tone="warn" title="Review the findings before signing">
                  {blocked}.{" "}
                  <Link className="text-primary" href={`/technical/${report.analysis_id}`}>
                    Open the findings review
                  </Link>
                  .
                </Notice>
              )}
              <p className="text-xs text-muted-foreground">{c.disclaimer}</p>
              {(c.warnings ?? []).map((w) => (
                <Notice key={w} tone="warn">
                  {w}
                </Notice>
              ))}
              {c.sections?.map((s) => (
                <section key={s.title} className={cn(s.urgent && "rounded-lg border border-st-urgent/40 bg-st-urgent/5 p-3")}>
                  <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
                    {s.title}
                  </h2>
                  {s.table && (
                    s.table.length === 0 ? (
                      <p className="text-sm text-muted-foreground">{s.empty ?? "No localised abnormality."}</p>
                    ) : (
                      <div className="overflow-x-auto rounded-lg border">
                        <Table>
                          <TableHeader>
                            <TableRow>
                              {(s.columns ?? LEGACY_COLS).map(([, h]) => (
                                <TableHead key={h}>{h}</TableHead>
                              ))}
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {s.table.map((row, i) => (
                              <TableRow key={i}>
                                {(s.columns ?? LEGACY_COLS).map(([k]) => (
                                  <TableCell key={k} className="text-xs whitespace-normal">
                                    {String(row[k] ?? "")}
                                  </TableCell>
                                ))}
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </div>
                    )
                  )}
                  {s.body && (
                    <GroundedText
                      text={s.body}
                      evidence={c.evidence}
                      verification={s.source === "generated" ? c.verification : null}
                    />
                  )}
                </section>
              ))}
            </CardContent>
          </Card>
          {analysis && (
            <div className="min-w-0 xl:sticky xl:top-20 xl:self-start">
              <StudyViewer analysis={analysis} height={600} />
            </div>
          )}
        </div>
      )}
    </>
  );
}
