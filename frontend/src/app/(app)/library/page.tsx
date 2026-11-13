"use client";

import { Eye, Images, Play, Search, Trash } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";
import { NativeSelect } from "@/components/medvision/native-select";
import { EmptyState, fmtDate, ModalityBadge, PageHeader, Pill } from "@/components/medvision/primitives";
import { StudyEditDialog } from "@/components/medvision/study-edit-dialog";
import { UploadDialog } from "@/components/medvision/upload-dialog";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { MODALITIES, SUPPORTED } from "@/lib/modalities";
import type { Study } from "@/lib/types";

export default function LibraryPage() {
  const router = useRouter();
  const [q, setQ] = useState("");
  const [modality, setModality] = useState("");
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (modality) params.set("modality", modality);
  const { data: studies, loading, reload, setData } = useApi<Study[]>(`/studies?${params}`);


  async function remove(study: Study) {
    if (!confirm(`Securely delete "${study.title}" and all its analyses? This cannot be undone.`)) return;
    try {
      await api(`/studies/${study.id}`, { method: "DELETE" });
      toast.success("Study securely deleted");
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <>
      <PageHeader
        icon={Images}
        title="Medical Image Library"
        description="De-identified, encrypted studies. Every section of MedVision works with the studies stored here."
        actions={<UploadDialog onUploaded={(s) => router.push(`/library/${s.id}`)} />}
      />
      <div className="mb-4 flex flex-col gap-2 sm:flex-row">
        <div className="relative flex-1">
          <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search title, patient ref, notes" className="pl-8" />
        </div>
        <NativeSelect value={modality} onChange={(e) => setModality(e.target.value)} className="sm:w-56">
          <option value="">All modalities</option>
          {MODALITIES.map((m) => (
            <option key={m.code} value={m.code}>
              {m.code} — {m.name}
            </option>
          ))}
        </NativeSelect>
      </div>
      {loading && !studies ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-64 rounded-xl" />
          ))}
        </div>
      ) : !studies?.length ? (
        <EmptyState icon={Images} title="No studies yet">
          Upload a DICOM series, NIfTI volume or image to get started.
        </EmptyState>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {studies.map((s) => (
            <Card key={s.id} className="gap-0 overflow-hidden py-0">
              <Link href={`/library/${s.id}`} className="block aspect-[4/3] bg-viewer">
                {s.series[0] && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={`/api/series/${s.series[0].id}/thumbnail`}
                    alt=""
                    className="h-full w-full object-contain"
                    loading="lazy"
                  />
                )}
              </Link>
              <div className="space-y-2 p-3">
                <div className="flex items-start justify-between gap-2">
                  <Link href={`/library/${s.id}`} className="line-clamp-1 text-sm font-medium hover:text-primary">
                    {s.title}
                  </Link>
                  <ModalityBadge code={s.modality} />
                </div>
                <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
                  <span>{s.series.length} series</span>·<span>{s.series[0]?.ndim === 3 ? "3D volume" : "2D image"}</span>·
                  <span>{fmtDate(s.created_at)}</span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {s.patient_ref && <Pill className="text-muted-foreground">ref {s.patient_ref}</Pill>}
                  {!SUPPORTED.has(s.modality) && <Pill className="text-muted-foreground">description only</Pill>}
                </div>
                <div className="flex gap-1.5 pt-1">
                  <Button size="sm" className="flex-1" render={<Link href={`/analysis?study=${s.id}`} />}>
                    <Play /> Analyse
                  </Button>
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    aria-label="Open a study to view its images and analyse it"
                    title="Open a study to view its images and analyse it"
                    render={<Link href={`/library/${s.id}`} />}
                  >
                    <Eye />
                  </Button>
                  <StudyEditDialog
                    study={s}
                    onSaved={(u) => setData((studies ?? []).map((x) => (x.id === u.id ? u : x)))}
                  />
                  <Button size="icon-sm" variant="ghost" aria-label="Delete study" title="Delete study" onClick={() => void remove(s)}>
                    <Trash />
                  </Button>
                </div>
              </div>
            </Card>
          ))}
        </div>
      )}
    </>
  );
}
