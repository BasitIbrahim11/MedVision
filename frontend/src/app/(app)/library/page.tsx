"use client";

import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  Eye,
  FilterX,
  Images,
  LayoutList,
  LoaderCircle,
  Play,
  Search,
  Table2,
  Trash,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { SortHead, SrCell, SrHead } from "@/components/medvision/data-table";
import { ModalityOptions, NativeSelect } from "@/components/medvision/native-select";
import { EmptyState, fmtDate, ModalityBadge, PageHeader, Pill } from "@/components/medvision/primitives";
import { useAuth, useCan } from "@/components/medvision/providers";
import { StudyEditDialog } from "@/components/medvision/study-edit-dialog";
import { UploadDialog } from "@/components/medvision/upload-dialog";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { useApi, usePersistentState } from "@/lib/hooks";
import { MODALITY_NAME, modalityMatches, RADIOGRAPH_FILTER } from "@/lib/modalities";
import type { Study } from "@/lib/types";
import { cn } from "@/lib/utils";

type SortKey = "created_at" | "title" | "modality" | "status";
type View = "list" | "table";
interface Prefs {
  view: View;
  sort: SortKey;
  dir: "asc" | "desc";
  q: string;
  modality: string;
  status: string;
  since: string;
  region: string;
}
const DEFAULTS: Prefs = { view: "list", sort: "created_at", dir: "desc", q: "", modality: "", status: "", since: "", region: "" };
const PREFS_KEY = "mv:library:prefs";

const STATUS: Record<Study["analysis_status"], { label: string; style: string; rank: number }> = {
  none: { label: "Not analysed", style: "text-muted-foreground", rank: 0 },
  queued: { label: "Queued", style: "border-ev-image/30 text-ev-image", rank: 1 },
  running: { label: "Analysing", style: "border-ev-image/30 text-ev-image", rank: 2 },
  completed: { label: "Analysed", style: "border-st-confirmed/35 text-st-confirmed", rank: 3 },
  failed: { label: "Failed", style: "border-st-rejected/35 text-st-rejected", rank: 4 },
};
const SINCE: Record<string, number> = { "1d": 1, "7d": 7, "30d": 30, "90d": 90 };

function StatusBadge({ status }: { status: Study["analysis_status"] }) {
  const s = STATUS[status] ?? STATUS.none;
  return (
    <Pill className={s.style}>
      {(status === "queued" || status === "running") && <LoaderCircle className="size-3 animate-spin" />}
      {s.label}
    </Pill>
  );
}

function Thumb({ study, className }: { study: Study; className?: string }) {
  return (
    <Link href={`/library/${study.id}`} className={cn("block overflow-hidden bg-viewer", className)} tabIndex={-1} aria-hidden>
      {study.series[0] && (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={`/api/series/${study.series[0].id}/thumbnail`} alt="" className="h-full w-full object-contain" loading="lazy" />
      )}
    </Link>
  );
}

function Actions({ study, onChanged, onRemove }: { study: Study; onChanged: (s: Study) => void; onRemove: () => void }) {
  const can = useCan();
  const { user } = useAuth();
  const mine = study.owner_id === user?.id || user?.role === "admin";
  const canAnalyse = can("analysis.run") || study.analysis_status === "completed";
  return (
    <div className="flex flex-wrap items-center gap-1">
      {canAnalyse && (
        <Button size="sm" variant="secondary" render={<Link href={`/analysis?study=${study.id}`} />}>
          <Play /> Analyse
        </Button>
      )}
      <Button size="icon-sm" variant="ghost" aria-label={`View ${study.title}`} title="View images" render={<Link href={`/library/${study.id}`} />}>
        <Eye />
      </Button>
      {can("studies.edit") && mine && <StudyEditDialog study={study} onSaved={onChanged} />}
      {can("studies.delete") && mine && (
        <Button size="icon-sm" variant="ghost" aria-label={`Delete ${study.title}`} title="Delete study" onClick={onRemove}>
          <Trash />
        </Button>
      )}
    </div>
  );
}

export default function LibraryPage() {
  const can = useCan();
  const [prefs, set] = usePersistentState<Prefs>(PREFS_KEY, DEFAULTS);
  const { data: studies, loading, reload, setData } = useApi<Study[]>("/studies");
  const [fresh, setFresh] = useState<string | null>(null);
  const [now] = useState(() => Date.now()); // reference time for the upload-date filter

  // keep processing status current while any study is being analysed
  const active = studies?.some((s) => s.analysis_status === "queued" || s.analysis_status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(reload, 4000);
    return () => clearInterval(t);
  }, [active, reload]);
  useEffect(() => {
    if (!fresh) return;
    const t = setTimeout(() => setFresh(null), 6000);
    return () => clearTimeout(t);
  }, [fresh]);

  const regions = useMemo(
    () => [...new Set((studies ?? []).map((s) => s.body_part.trim()).filter(Boolean).map((r) => r[0].toUpperCase() + r.slice(1).toLowerCase()))].sort(),
    [studies],
  );

  const shown = useMemo(() => {
    const q = prefs.q.trim().toLowerCase();
    const since = SINCE[prefs.since] ? now - SINCE[prefs.since] * 864e5 : 0;
    const status = prefs.status === "active" ? ["queued", "running"] : prefs.status ? [prefs.status] : null;
    const rows = (studies ?? []).filter(
      (s) =>
        modalityMatches(s.modality, prefs.modality) &&
        (!status || status.includes(s.analysis_status)) &&
        (!since || new Date(s.created_at).getTime() >= since) &&
        (!prefs.region || s.body_part.trim().toLowerCase() === prefs.region.toLowerCase()) &&
        (!q || [s.title, s.patient_ref, s.notes, s.body_part, s.specimen, s.modality, MODALITY_NAME.get(s.modality) ?? ""].some((v) => v.toLowerCase().includes(q))),
    );
    const key = (s: Study): string | number =>
      prefs.sort === "title"
        ? s.title.toLowerCase()
        : prefs.sort === "modality"
          ? s.modality
          : prefs.sort === "status"
            ? STATUS[s.analysis_status]?.rank ?? 0
            : new Date(s.created_at).getTime();
    const dir = prefs.dir === "asc" ? 1 : -1;
    return [...rows].sort((a, b) => (key(a) < key(b) ? -dir : key(a) > key(b) ? dir : 0));
  }, [studies, prefs, now]);

  const filtered = !!(prefs.q || prefs.modality || prefs.status || prefs.since || prefs.region);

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
  const replace = (u: Study) => setData((studies ?? []).map((x) => (x.id === u.id ? { ...u, analysis_status: x.analysis_status } : x)));

  return (
    <>
      <PageHeader
        icon={Images}
        title="Medical Image Library"
        description="De-identified, encrypted studies. Every section of MedVision works with the studies stored here."
        actions={
          can("studies.create") && (
            <UploadDialog
              onUploaded={(s) => {
                setFresh(s.id);
                reload();
              }}
            />
          )
        }
      />
      <Card className="mb-4 gap-3 p-3">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
          <div className="relative min-w-0 flex-1">
            <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={prefs.q}
              onChange={(e) => set({ q: e.target.value })}
              placeholder="Search title, patient ref, notes, body region"
              className="h-9 pl-8"
              aria-label="Search studies"
            />
          </div>
          <div className="flex items-center gap-2">
            <NativeSelect
              aria-label="Sort by"
              value={prefs.sort}
              onChange={(e) => set({ sort: e.target.value as SortKey })}
              className="w-44"
            >
              <option value="created_at">Sort: Upload date</option>
              <option value="title">Sort: Study name</option>
              <option value="modality">Sort: Modality</option>
              <option value="status">Sort: Processing status</option>
            </NativeSelect>
            <Button
              variant="outline"
              size="icon"
              aria-label={prefs.dir === "asc" ? "Ascending order (switch to descending)" : "Descending order (switch to ascending)"}
              title={prefs.dir === "asc" ? "Ascending" : "Descending"}
              onClick={() => set({ dir: prefs.dir === "asc" ? "desc" : "asc" })}
            >
              {prefs.dir === "asc" ? <ArrowUpNarrowWide /> : <ArrowDownWideNarrow />}
            </Button>
            <div role="group" aria-label="View" className="flex rounded-lg border border-input p-0.5">
              {(
                [
                  ["list", "List view", LayoutList],
                  ["table", "Table view", Table2],
                ] as const
              ).map(([v, label, Icon]) => (
                <button
                  key={v}
                  type="button"
                  aria-label={label}
                  aria-pressed={prefs.view === v}
                  title={label}
                  onClick={() => set({ view: v })}
                  className={cn(
                    "grid size-8 place-items-center rounded-md transition-colors",
                    prefs.view === v ? "bg-primary text-primary-foreground shadow-[0_0_16px_-4px] shadow-primary/70" : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  <Icon className="size-4" />
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4 lg:flex lg:items-center">
          <NativeSelect aria-label="Modality" value={prefs.modality} onChange={(e) => set({ modality: e.target.value })} className="lg:w-60">
            <option value="">All modalities</option>
            <option value={RADIOGRAPH_FILTER}>All radiographs (X-ray), any region</option>
            <ModalityOptions />
          </NativeSelect>
          <NativeSelect aria-label="Processing status" value={prefs.status} onChange={(e) => set({ status: e.target.value })} className="lg:w-44">
            <option value="">Any status</option>
            <option value="none">Not analysed</option>
            <option value="active">Analysing / queued</option>
            <option value="completed">Analysed</option>
            <option value="failed">Failed</option>
          </NativeSelect>
          <NativeSelect aria-label="Upload date" value={prefs.since} onChange={(e) => set({ since: e.target.value })} className="lg:w-44">
            <option value="">Uploaded any time</option>
            <option value="1d">Last 24 hours</option>
            <option value="7d">Last 7 days</option>
            <option value="30d">Last 30 days</option>
            <option value="90d">Last 90 days</option>
          </NativeSelect>
          <NativeSelect aria-label="Body region" value={prefs.region} onChange={(e) => set({ region: e.target.value })} className="lg:w-44">
            <option value="">Any body region</option>
            {regions.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </NativeSelect>
          <span className="col-span-2 flex items-center justify-between gap-2 text-xs text-muted-foreground md:col-span-4 lg:ml-auto lg:justify-end">
            <span aria-live="polite">
              {studies ? `${shown.length} of ${studies.length} studies` : ""}
            </span>
            {filtered && (
              <Button size="sm" variant="ghost" onClick={() => set({ q: "", modality: "", status: "", since: "", region: "" })}>
                <FilterX /> Clear filters
              </Button>
            )}
          </span>
        </div>
      </Card>

      {loading && !studies ? (
        <div className="space-y-3">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-28 rounded-2xl" />
          ))}
        </div>
      ) : !studies?.length ? (
        <EmptyState icon={Images} title="No studies yet">
          Upload a DICOM series, NIfTI volume or image (PNG, JPEG, TIFF) to get started.
        </EmptyState>
      ) : !shown.length ? (
        <EmptyState icon={FilterX} title="No study matches these filters">
          Change or clear the filters to see more studies.
        </EmptyState>
      ) : prefs.view === "table" ? (
        <Card className="py-0">
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow className="text-xs">
                  <SrHead />
                  <TableHead className="w-16" />
                  <SortHead k="title" label="Study" state={prefs} onSort={(x) => set({ sort: x.sort as SortKey, dir: x.dir })} />
                  <SortHead k="modality" label="Modality" state={prefs} onSort={(x) => set({ sort: x.sort as SortKey, dir: x.dir })} />
                  <TableHead>Body region</TableHead>
                  <TableHead>Image</TableHead>
                  <SortHead k="created_at" label="Uploaded" state={prefs} onSort={(x) => set({ sort: x.sort as SortKey, dir: x.dir })} />
                  <SortHead k="status" label="Status" state={prefs} onSort={(x) => set({ sort: x.sort as SortKey, dir: x.dir })} />
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {shown.map((s, i) => (
                  <TableRow key={s.id} className={cn(fresh === s.id && "bg-primary/8")}>
                    <SrCell n={i + 1} />
                    <TableCell className="py-1.5">
                      <Thumb study={s} className="size-11 rounded-lg ring-1 ring-border" />
                    </TableCell>
                    <TableCell className="max-w-72">
                      <Link href={`/library/${s.id}`} className="block truncate font-medium hover:text-primary">
                        {s.title}
                      </Link>
                      {s.patient_ref && <span className="text-[11px] text-muted-foreground">ref {s.patient_ref}</span>}
                    </TableCell>
                    <TableCell>
                      <span className="flex items-center gap-1.5">
                        <ModalityBadge code={s.modality} />
                        <span className="hidden text-xs text-muted-foreground xl:inline">{MODALITY_NAME.get(s.modality)}</span>
                      </span>
                    </TableCell>
                    <TableCell className="text-xs">{s.body_part || "—"}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">
                      {s.series[0]?.ndim === 3 ? "3D volume" : "2D image"} · {s.series.length} series
                    </TableCell>
                    <TableCell className="text-xs whitespace-nowrap">{fmtDate(s.created_at)}</TableCell>
                    <TableCell>
                      <StatusBadge status={s.analysis_status} />
                    </TableCell>
                    <TableCell>
                      <div className="flex justify-end">
                        <Actions study={s} onChanged={replace} onRemove={() => void remove(s)} />
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </Card>
      ) : (
        <ul className="grid gap-3 xl:grid-cols-2">
          {shown.map((s) => (
            <li key={s.id} className="min-w-0">
              <Card className={cn("mv-glow flex-row gap-0 py-0", fresh === s.id && "ring-2 ring-primary/60")}>
                <Thumb study={s} className="aspect-[4/3] w-24 shrink-0 self-start sm:w-40 sm:self-auto" />
                <div className="flex min-w-0 flex-1 flex-col justify-between gap-2 p-3.5">
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-start justify-between gap-x-2 gap-y-1">
                      <Link href={`/library/${s.id}`} className="min-w-0 truncate text-[15px] font-medium hover:text-primary">
                        {s.title}
                      </Link>
                      <StatusBadge status={s.analysis_status} />
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                      <ModalityBadge code={s.modality} />
                      <span>{MODALITY_NAME.get(s.modality) ?? s.modality}</span>
                      {s.body_part && <span>· {s.body_part}</span>}
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
                      <span>{s.series[0]?.ndim === 3 ? "3D volume" : "2D image"}</span>·<span>{s.series.length} series</span>·
                      <span>{fmtDate(s.created_at)}</span>
                      {s.patient_ref && <Pill className="text-muted-foreground">ref {s.patient_ref}</Pill>}
                      {!s.diagnosis?.supported && (
                        <Pill className="text-muted-foreground" title={s.diagnosis?.reason}>
                          description only
                        </Pill>
                      )}
                      {s.specimen && <Pill className="text-muted-foreground">{s.specimen}</Pill>}
                    </div>
                  </div>
                  <Actions study={s} onChanged={replace} onRemove={() => void remove(s)} />
                </div>
              </Card>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
