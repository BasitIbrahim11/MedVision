"use client";

import {
  Activity,
  BookOpenText,
  CircleCheck,
  CircleX,
  Columns2,
  Cpu,
  FileText,
  Images,
  LayoutDashboard,
  ScanSearch,
  Siren,
  Stethoscope,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect } from "react";
import {
  EmptyState,
  fmtDate,
  JobStatus,
  ModalityBadge,
  PageHeader,
  Pill,
} from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { UploadDialog } from "@/components/medvision/upload-dialog";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { AnalysisSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

interface DashboardData {
  studies: number;
  analyses: number;
  analyses_completed: number;
  analyses_failed: number;
  reports: number;
  comparisons: number;
  treatment_briefs: number;
  knowledge_sources: number;
  studies_by_modality: Record<string, number>;
}
interface Gpu {
  gpu: {
    available: boolean;
    name?: string;
    memory_total_mb?: number;
    memory_used_mb?: number;
    utilization_pct?: number;
    temperature_c?: number;
    processes?: { pid: number; name: string; used_mb: number }[];
    reason?: string;
  };
  queues: Record<string, number>;
  vision_gpu_budget_mb: number;
  llm_model: string;
}
interface Health {
  status: string;
  checks: Record<string, string>;
}

function Stat({
  label,
  value,
  icon: Icon,
  href,
}: {
  label: string;
  value?: number;
  icon: React.ComponentType<{ className?: string }>;
  href: string;
}) {
  return (
    <Link href={href}>
      <Card className="h-full transition-colors hover:bg-muted/40">
        <CardContent className="flex items-center gap-3">
          <span className="grid size-9 place-items-center rounded-lg bg-accent text-accent-foreground">
            <Icon className="size-4" />
          </span>
          <div>
            <p className="text-2xl font-semibold tabular-nums">
              {value ?? "—"}
            </p>
            <p className="text-xs text-muted-foreground">{label}</p>
          </div>
        </CardContent>
      </Card>
    </Link>
  );
}

export default function DashboardPage() {
  const { user } = useAuth();
  const isAdmin = user?.role === "admin";
  const router = useRouter();
  const { data } = useApi<DashboardData>("/dashboard");
  const { data: recent } = useApi<AnalysisSummary[]>("/analyses?limit=8");
  const { data: gpu, reload: reloadGpu } = useApi<Gpu>("/system/gpu");
  const { data: health } = useApi<Health>("/health");
  useEffect(() => {
    const t = setInterval(reloadGpu, 5000);
    return () => clearInterval(t);
  }, [reloadGpu]);

  const modalities = Object.entries(data?.studies_by_modality ?? {}).sort(
    (a, b) => b[1] - a[1],
  );
  const maxCount = Math.max(1, ...modalities.map(([, n]) => n));
  const g = gpu?.gpu;
  const memPct =
    g?.available && g.memory_total_mb
      ? (g.memory_used_mb! / g.memory_total_mb) * 100
      : 0;

  return (
    <>
      <PageHeader
        icon={LayoutDashboard}
        title={user ? `Welcome, ${user.full_name.split(" ")[0]}` : "Dashboard"}
        description="Your studies, analyses and system status. All figures are counts of your own records."
        actions={
          <UploadDialog onUploaded={(s) => router.push(`/library/${s.id}`)} />
        }
      />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Stat
          label="Studies"
          value={data?.studies}
          icon={Images}
          href="/library"
        />
        <Stat
          label="Analyses completed"
          value={data?.analyses_completed}
          icon={ScanSearch}
          href="/history"
        />
        <Stat
          label="Reports"
          value={data?.reports}
          icon={FileText}
          href="/reports"
        />
        <Stat
          label="Comparisons"
          value={data?.comparisons}
          icon={Columns2}
          href="/comparative-analysis"
        />
        <Stat
          label="Treatment briefs"
          value={data?.treatment_briefs}
          icon={Stethoscope}
          href="/treatment"
        />
        <Stat
          label="Indexed evidence sources"
          value={data?.knowledge_sources}
          icon={BookOpenText}
          href="/knowledge"
        />
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle className="text-sm">Recent analyses</CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            {!recent ? (
              <Skeleton className="h-40" />
            ) : recent.length === 0 ? (
              <EmptyState icon={ScanSearch} title="No analyses yet">
                Upload a study in the{" "}
                <Link className="text-primary" href="/library">
                  Image Library
                </Link>{" "}
                and run an analysis.
              </EmptyState>
            ) : (
              recent.map((a) => (
                <Link
                  key={a.id}
                  href={`/analysis/${a.id}`}
                  className="flex items-center gap-3 rounded-lg px-2 py-2 text-sm hover:bg-muted"
                >
                  <ModalityBadge code={a.modality} />
                  <span className="min-w-0 flex-1 truncate">
                    {a.study_title}
                  </span>
                  {a.n_urgent > 0 && (
                    <Pill className="border-st-urgent/40 text-st-urgent">
                      <Siren className="size-3" /> urgent
                    </Pill>
                  )}
                  {a.n_suspected > 0 && (
                    <Pill className="text-st-suspected">
                      {a.n_suspected} finding{a.n_suspected === 1 ? "" : "s"}
                    </Pill>
                  )}
                  {a.supported === false && (
                    <Pill className="text-muted-foreground">unsupported</Pill>
                  )}
                  <span className="hidden text-xs text-muted-foreground md:block">
                    {fmtDate(a.created_at)}
                  </span>
                  <JobStatus status={a.status} />
                </Link>
              ))
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Studies by modality</CardTitle>
            <CardDescription>Count of studies in your library</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            {modalities.length === 0 && (
              <p className="text-sm text-muted-foreground">No studies yet.</p>
            )}
            {modalities.map(([m, n]) => (
              <div
                key={m}
                className="flex items-center gap-2 text-xs"
                title={`${m}: ${n} studies`}
              >
                <span className="w-14 font-mono">{m}</span>
                <div className="h-4 flex-1">
                  <div
                    className="h-full rounded-r bg-primary/80"
                    style={{ width: `${(n / maxCount) * 100}%` }}
                  />
                </div>
                <span className="w-6 text-right tabular-nums">{n}</span>
              </div>
            ))}
          </CardContent>
        </Card>

        {isAdmin && (
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <Cpu className="size-4" /> GPU and inference
              </CardTitle>
              <CardDescription>
                {g?.available ? g.name : (g?.reason ?? "Loading…")}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              {g?.available && (
                <>
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span className="text-muted-foreground">VRAM in use</span>
                      <span className="tabular-nums">
                        {(g.memory_used_mb! / 1024).toFixed(1)} /{" "}
                        {(g.memory_total_mb! / 1024).toFixed(1)} GB
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-muted">
                      <div
                        className={cn(
                          "h-full rounded-full",
                          memPct > 90 ? "bg-st-urgent" : "bg-primary",
                        )}
                        style={{ width: `${memPct}%` }}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-md bg-muted/50 px-2 py-1.5">
                      <p className="text-muted-foreground">Utilisation</p>
                      <p className="text-sm font-medium tabular-nums">
                        {g.utilization_pct}%
                      </p>
                    </div>
                    <div className="rounded-md bg-muted/50 px-2 py-1.5">
                      <p className="text-muted-foreground">Temperature</p>
                      <p className="text-sm font-medium tabular-nums">
                        {g.temperature_c} °C
                      </p>
                    </div>
                  </div>
                  {(g.processes ?? []).length > 0 && (
                    <ul className="space-y-0.5 text-muted-foreground">
                      {g.processes!.map((p) => (
                        <li key={p.pid} className="flex justify-between">
                          <span className="truncate">{p.name}</span>
                          <span className="tabular-nums">{p.used_mb} MB</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </>
              )}
              {gpu && (
                <p className="text-muted-foreground">
                  Vision model budget{" "}
                  {(gpu.vision_gpu_budget_mb / 1024).toFixed(1)} GB · LLM{" "}
                  {gpu.llm_model} · queued jobs: vision{" "}
                  {gpu.queues.vision ?? "?"}, language {gpu.queues.llm ?? "?"}
                </p>
              )}
            </CardContent>
          </Card>
        )}

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <Activity className="size-4" /> Service health
            </CardTitle>
            <CardDescription>Live checks of every dependency</CardDescription>
          </CardHeader>
          <CardContent className="space-y-1.5 text-xs">
            {!health && <Skeleton className="h-24" />}
            {health &&
              Object.entries(health.checks).map(([k, v]) => {
                const ok = v === "ok" || v.endsWith("files");
                return (
                  <div
                    key={k}
                    className="flex items-center justify-between gap-2"
                  >
                    <span className="capitalize">{k.replace("_", " ")}</span>
                    <span
                      className={cn(
                        "flex items-center gap-1",
                        ok ? "text-st-confirmed" : "text-st-rejected",
                      )}
                    >
                      {ok ? (
                        <CircleCheck className="size-3.5" />
                      ) : (
                        <CircleX className="size-3.5" />
                      )}
                      {v}
                    </span>
                  </div>
                );
              })}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Using MedVision safely</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-xs text-muted-foreground">
            <p>
              Findings come from automated image analysis; they are not a
              diagnosis until a clinician has assessed the patient.
            </p>
            <p>
              Highlighted regions always come from outlined findings, never from
              approximate attention maps.
            </p>
            <p>
              Answers, reports and management information cite their sources;
              general statements without a source are noted.
            </p>
            <Link href="/settings#models" className="text-primary">
              How the analysis was validated →
            </Link>
          </CardContent>
        </Card>
      </div>
    </>
  );
}
