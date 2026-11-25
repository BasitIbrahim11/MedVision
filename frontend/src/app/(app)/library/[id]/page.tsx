"use client";

import { Images, Play, Save } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";
import { StudyEditDialog } from "@/components/medvision/study-edit-dialog";
import { ImageViewer } from "@/components/medvision/image-viewer";
import { fmtDate, JobStatus, ModalityBadge, Notice, PageHeader, Pill } from "@/components/medvision/primitives";
import { useCan } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Analysis, AnalysisSummary, Study } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function StudyPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { data: study, setData } = useApi<Study>(`/studies/${id}`);
  const { data: analyses } = useApi<AnalysisSummary[]>(`/analyses?study_id=${id}`);
  const [active, setActive] = useState(0);
  const [labels, setLabels] = useState<Record<string, string>>({});
  const can = useCan();

  if (!study) return <Skeleton className="h-[600px] rounded-xl" />;
  const series = study.series[active] ?? study.series[0];

  async function analyze(force = false) {
    try {
      const a = await api<Analysis>(`/studies/${id}/analyses`, { method: "POST", json: { force } });
      router.push(`/analysis?study=${a.study_id}`);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  async function saveLabels() {
    try {
      setData(await api<Study>(`/studies/${id}`, { method: "PATCH", json: { series_labels: labels } }));
      setLabels({});
      toast.success("Series labels saved");
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <>
      <PageHeader
        back={{ href: "/library", label: "Image Library" }}
        icon={Images}
        title={study.title}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <ModalityBadge code={study.modality} /> modality from {study.modality_source}
            {study.body_part && <> · {study.body_part}</>}
            {study.patient_ref && <> · ref {study.patient_ref}</>}
            {study.acquired_on && <> · {study.acquired_on}</>}
          </span>
        }
        actions={
          <>
            {can("studies.edit") && <StudyEditDialog study={study} onSaved={setData} />}
            {can("analysis.run") && (
              <Button onClick={() => void analyze(false)}>
                <Play /> Run analysis
              </Button>
            )}
          </>
        }
      />
      {!study.diagnosis?.supported && (
        <Notice tone="info" className="mb-4" title="Description only">
          {study.diagnosis?.reason || "No disease-detection model covers this type of image."} MedVision describes the image
          and uses it in every section, but reports no diagnostic findings.
        </Notice>
      )}
      <div className="grid gap-4 xl:grid-cols-[1fr_380px]">
        <ImageViewer key={series.id} seriesId={series.id} title={series.label} height={620} />
        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Series ({study.series.length})</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {study.series.map((s, i) => (
                <div
                  key={s.id}
                  className={cn("rounded-lg border p-2.5", i === active && "border-primary/50 bg-primary/5")}
                >
                  <button type="button" className="w-full text-left" onClick={() => setActive(i)}>
                    <div className="flex items-center justify-between text-sm font-medium">
                      <span className="truncate">{s.label || `Series ${i + 1}`}</span>
                      <span className="font-mono text-[11px] text-muted-foreground">{s.source_format}</span>
                    </div>
                    <div className="text-[11px] text-muted-foreground">
                      {s.shape.join(" × ")} · {s.spacing.map((v) => v.toFixed(2)).join(" × ")} mm ·{" "}
                      {(s.size_bytes / 1e6).toFixed(1)} MB encrypted
                    </div>
                  </button>
                  {study.modality === "MR" && (
                    <Input
                      className="mt-2 h-7 text-xs"
                      placeholder="Sequence label (T1, T1c, T2, FLAIR)"
                      defaultValue={s.label}
                      onChange={(e) => {
                        const value = e.target.value; // read during the event, not later inside the updater
                        setLabels((l) => ({ ...l, [s.id]: value }));
                      }}
                    />
                  )}
                  {(s.quality.issues ?? []).length > 0 && (
                    <ul className="mt-1.5 list-disc pl-4 text-[11px] text-st-suspected">
                      {s.quality.issues!.map((q) => (
                        <li key={q}>{q}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
              {Object.keys(labels).length > 0 && (
                <Button size="sm" onClick={() => void saveLabels()}>
                  <Save /> Save labels
                </Button>
              )}
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Retained DICOM metadata</CardTitle>
            </CardHeader>
            <CardContent>
              {Object.keys(series.meta).length === 0 ? (
                <p className="text-xs text-muted-foreground">No DICOM header (non-DICOM upload).</p>
              ) : (
                <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                  {Object.entries(series.meta).map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-muted-foreground">{k}</dt>
                      <dd className="truncate">{Array.isArray(v) ? v.join(", ") : String(v)}</dd>
                    </div>
                  ))}
                </dl>
              )}
              <p className="mt-2 text-[11px] text-muted-foreground">
                Only whitelisted technical attributes are kept; identifiers and dates are discarded at upload.
              </p>
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Analyses</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1.5">
              {!analyses?.length && <p className="text-xs text-muted-foreground">Not analysed yet.</p>}
              {analyses?.map((a) => (
                <Link
                  key={a.id}
                  href={`/analysis/${a.id}`}
                  className="flex items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-muted"
                >
                  <span>{fmtDate(a.created_at)}</span>
                  <span className="flex items-center gap-1.5">
                    {a.supported === false && <Pill className="text-muted-foreground">unsupported</Pill>}
                    {a.n_suspected > 0 && <Pill className="text-st-suspected">{a.n_suspected} finding{a.n_suspected === 1 ? "" : "s"}</Pill>}
                    <JobStatus status={a.status} />
                  </span>
                </Link>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    </>
  );
}
