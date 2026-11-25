"use client";

import { BrainCircuit, CircleCheck, CircleX, Cpu, HardDrive, LoaderCircle, Power, RefreshCw, Server, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { cn } from "@/lib/utils";
import { Pill } from "./primitives";
import { useCan } from "./providers";

interface Service {
  name: string;
  status: string;
  latency_ms: number | null;
  detail: string;
  uptime_s: number | null;
}
interface Latency {
  n: number;
  median_ms: number;
  p90_ms: number;
  last_ms?: number;
  tokens_per_s?: number | null;
}
interface Infra {
  measured_at: number;
  hardware: null | {
    gpu: {
      available: boolean;
      name?: string;
      memory_total_mb?: number;
      memory_used_mb?: number;
      utilization_pct?: number;
      temperature_c?: number;
      power_w?: number | null;
      driver?: string;
      source?: string;
      age_s?: number;
      processes?: { pid: number; name: string; used_mb: number }[];
      reason?: string;
    };
    host: {
      available: boolean;
      cpu_percent?: number | null;
      cpu_count?: number;
      load_average?: number[];
      memory_total_mb?: number;
      memory_used_mb?: number;
      host_uptime_s?: number;
      reason?: string;
    };
  };
  inference: null | {
    services: { name: string; active: boolean; device: string | null }[];
    models: { id: string; name: string; modalities: string[]; available: boolean }[];
    llm_loaded: { name: string; size_mb: number; vram_mb: number; execution: string; expires_at?: string }[] | null;
    vision_gpu_budget_mb: number;
    activity: {
      analyses_in_progress: { modality: string; progress: string; since: string }[];
      queues: Record<string, { queued: number; running: number; failed_24h: number } | null>;
    };
    latency: { image_analysis: Latency | null; language_model: Latency | null };
    execution_devices: Record<string, number>;
  };
  services: Service[] | null;
  system: null | {
    application_version: string;
    pipeline_version: string;
    environment: string;
    deployment: string;
    python: string;
    platform: string;
    storage: { path: string; disk_total_mb: number | null; disk_used_mb: number | null; study_data_mb: number };
    api_uptime_s: number;
  };
}

const gb = (mb?: number | null) => (mb == null ? "—" : `${(mb / 1024).toFixed(1)} GB`);
const secs = (ms?: number | null) => (ms == null ? "—" : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
function uptime(s?: number | null) {
  if (s == null) return "—";
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  return d ? `${d} d ${h} h` : h ? `${h} h ${m} min` : `${m} min`;
}

function Meter({ label, value, max, text, warn = 0.85 }: { label: string; value?: number | null; max: number; text: string; warn?: number }) {
  const frac = value == null ? 0 : Math.min(1, value / max);
  return (
    <div>
      <div className="mb-1 flex justify-between gap-2 text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-medium tabular-nums">{text}</span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-muted" role="meter" aria-label={label} aria-valuenow={value ?? 0} aria-valuemin={0} aria-valuemax={max}>
        <div
          className={cn("h-full rounded-full transition-[width] duration-500", frac >= warn ? "bg-st-urgent" : "bg-gradient-to-r from-primary/60 to-primary")}
          style={{ width: `${frac * 100}%` }}
        />
      </div>
    </div>
  );
}

function Status({ status }: { status: string }) {
  const ok = status === "ok";
  const degraded = status === "stale" || status.startsWith("model");
  return (
    <span className={cn("flex items-center gap-1 text-xs font-medium", ok ? "text-st-confirmed" : degraded ? "text-st-suspected" : "text-st-rejected")}>
      {ok ? <CircleCheck className="size-3.5" /> : degraded ? <TriangleAlert className="size-3.5" /> : <CircleX className="size-3.5" />}
      {ok ? "Healthy" : status}
    </span>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="contents">
      <dt className="text-muted-foreground">{k}</dt>
      <dd className="min-w-0 truncate text-right font-medium tabular-nums">{v}</dd>
    </div>
  );
}

function Controls({ onDone }: { onDone: () => void }) {
  const [busy, setBusy] = useState<string | null>(null);
  async function run(action: "unload" | "warm") {
    setBusy(action);
    try {
      await api("/system/controls/llm", { method: "POST", json: { action } });
      toast.success(action === "unload" ? "Language model released from GPU memory" : "Language model loaded");
      onDone();
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(null);
    }
  }
  return (
    <div className="flex flex-wrap gap-2 border-t pt-3">
      <Button size="sm" variant="outline" disabled={!!busy} onClick={() => void run("unload")}>
        {busy === "unload" ? <LoaderCircle className="animate-spin" /> : <Power />} Release LLM GPU memory
      </Button>
      <Button size="sm" variant="outline" disabled={!!busy} onClick={() => void run("warm")}>
        {busy === "warm" ? <LoaderCircle className="animate-spin" /> : <RefreshCw />} Load LLM now
      </Button>
    </div>
  );
}

/** Settings > System & AI Infrastructure. Every value is measured by the server (NVML, /proc, health checks, job
 * registries, recorded latencies); anything that cannot be measured is shown as unavailable, never estimated. */
export function Infrastructure() {
  const can = useCan();
  const { data, error, reload } = useApi<Infra>("/system/infrastructure");
  useEffect(() => {
    const t = setInterval(reload, 5000);
    return () => clearInterval(t);
  }, [reload]);
  if (error && !data) return <p className="text-sm text-st-rejected">{error}</p>;
  if (!data) return <Skeleton className="h-[480px] rounded-2xl" />;
  const gpu = data.hardware?.gpu;
  const host = data.hardware?.host;
  const inf = data.inference;
  const sys = data.system;
  const services = data.services;
  const healthy = services?.filter((s) => s.status === "ok").length ?? 0;

  return (
    <div className="space-y-4">
      <p className="flex items-center gap-2 text-xs text-muted-foreground">
        <span className="relative flex size-2">
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-st-confirmed/60" />
          <span className="relative inline-flex size-2 rounded-full bg-st-confirmed" />
        </span>
        Live · refreshed every 5 s · measured {new Date(data.measured_at * 1000).toLocaleTimeString()}
      </p>
      <div className="grid gap-4 xl:grid-cols-2">
        {gpu && host && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Cpu className="size-4.5 text-primary" /> GPU &amp; Hardware
            </CardTitle>
            <CardDescription>
              {gpu.available ? `${gpu.name} · driver ${gpu.driver ?? "—"} · measured by the ${gpu.source}${gpu.age_s != null ? ` ${gpu.age_s} s ago` : ""}` : `GPU: ${gpu.reason}`}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {gpu.available && (
              <>
                <Meter label="GPU utilisation" value={gpu.utilization_pct} max={100} text={`${gpu.utilization_pct}%`} warn={0.95} />
                <Meter
                  label="VRAM used / total"
                  value={gpu.memory_used_mb}
                  max={gpu.memory_total_mb ?? 1}
                  text={`${gb(gpu.memory_used_mb)} / ${gb(gpu.memory_total_mb)}`}
                  warn={0.92}
                />
                <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-xs">
                  <Row k="GPU temperature" v={`${gpu.temperature_c} °C`} />
                  {gpu.power_w != null && <Row k="Power draw" v={`${gpu.power_w} W`} />}
                </dl>
              </>
            )}
            {host.available ? (
              <>
                <Meter label={`CPU usage (${host.cpu_count} logical cores)`} value={host.cpu_percent} max={100} text={host.cpu_percent == null ? "—" : `${host.cpu_percent}%`} />
                <Meter
                  label="RAM used / total"
                  value={host.memory_used_mb}
                  max={host.memory_total_mb ?? 1}
                  text={`${gb(host.memory_used_mb)} / ${gb(host.memory_total_mb)}`}
                />
                <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-xs">
                  <Row k="Load average (1/5/15 min)" v={host.load_average?.join(" / ")} />
                  <Row k="Host uptime" v={uptime(host.host_uptime_s)} />
                </dl>
              </>
            ) : (
              <p className="text-xs text-muted-foreground">{host.reason}</p>
            )}
            {gpu.available && !!gpu.processes?.length && (
              <div>
                <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">GPU processes</p>
                <ul className="space-y-0.5 text-xs">
                  {gpu.processes.map((p) => (
                    <li key={p.pid} className="flex justify-between gap-2">
                      <span className="truncate">
                        {p.name} <span className="text-muted-foreground">(pid {p.pid})</span>
                      </span>
                      <span className="tabular-nums">{p.used_mb ? `${p.used_mb} MB` : "—"}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </CardContent>
        </Card>

        )}
        {inf && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <BrainCircuit className="size-4.5 text-primary" /> AI Inference
            </CardTitle>
            <CardDescription>Inference services, model availability and loading, current activity and measured latency.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <ul className="space-y-1">
              {inf.services.map((s) => (
                <li key={s.name} className="flex items-center justify-between gap-2">
                  <span>{s.name}</span>
                  <span className="flex items-center gap-2">
                    <span className="text-muted-foreground">{s.device}</span>
                    <Pill className={s.active ? "border-st-confirmed/35 text-st-confirmed" : "text-muted-foreground"}>{s.active ? "active" : "idle / down"}</Pill>
                  </span>
                </li>
              ))}
            </ul>
            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">Language model loading</p>
              {inf.llm_loaded === null ? (
                <p className="text-st-rejected">Ollama unreachable</p>
              ) : inf.llm_loaded.length === 0 ? (
                <p className="text-muted-foreground">Not loaded in memory (loads on the next request).</p>
              ) : (
                inf.llm_loaded.map((m) => (
                  <p key={m.name} className="flex justify-between gap-2">
                    <span className="truncate">{m.name}</span>
                    <span className="tabular-nums">
                      {gb(m.vram_mb)} VRAM · <span className="font-medium">{m.execution}</span>
                    </span>
                  </p>
                ))
              )}
            </div>
            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
                Imaging models ({inf.models.filter((m) => m.available).length}/{inf.models.length} available)
              </p>
              <ul className="grid gap-x-4 gap-y-0.5 sm:grid-cols-2">
                {inf.models.map((m) => (
                  <li key={m.id} className="flex items-center gap-1.5" title={m.name}>
                    {m.available ? <CircleCheck className="size-3 shrink-0 text-st-confirmed" /> : <CircleX className="size-3 shrink-0 text-st-rejected" />}
                    <span className="truncate font-mono text-[11px]">{m.id}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-1 text-[11px] text-muted-foreground">
                Imaging models load per analysis within a {gb(inf.vision_gpu_budget_mb)} GPU budget. Execution device in the last 20 analyses:{" "}
                {Object.entries(inf.execution_devices)
                  .map(([d, n]) => `${d.toUpperCase()} ${n}`)
                  .join(", ") || "none yet"}
                .
              </p>
            </div>
            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">Current activity</p>
              {inf.activity.analyses_in_progress.length ? (
                inf.activity.analyses_in_progress.map((a, i) => (
                  <p key={i} className="flex items-center gap-1.5">
                    <LoaderCircle className="size-3 animate-spin text-primary" /> {a.modality}: {a.progress}
                  </p>
                ))
              ) : (
                <p className="text-muted-foreground">No image analysis running.</p>
              )}
              <p className="mt-0.5 text-muted-foreground">
                {Object.entries(inf.activity.queues)
                  .map(([q, v]) => (v ? `${q}: ${v.running} running, ${v.queued} queued` : `${q}: unavailable`))
                  .join(" · ")}
              </p>
            </div>
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 border-t pt-2">
              <Row
                k={`Image analysis latency (median / p90, last ${inf.latency.image_analysis?.n ?? 0})`}
                v={inf.latency.image_analysis ? `${secs(inf.latency.image_analysis.median_ms)} / ${secs(inf.latency.image_analysis.p90_ms)}` : "not measured yet"}
              />
              <Row
                k={`LLM generation latency (median / p90, last ${inf.latency.language_model?.n ?? 0})`}
                v={inf.latency.language_model ? `${secs(inf.latency.language_model.median_ms)} / ${secs(inf.latency.language_model.p90_ms)}` : "not measured yet"}
              />
              {inf.latency.language_model?.tokens_per_s != null && <Row k="LLM output throughput" v={`${inf.latency.language_model.tokens_per_s} tokens/s`} />}
            </dl>
            {can("system.configure") && <Controls onDone={reload} />}
          </CardContent>
        </Card>

        )}
        {services && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Server className="size-4.5 text-primary" /> Service Health
            </CardTitle>
            <CardDescription>
              {healthy} of {services.length} services healthy · live checks with response time
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ul className="divide-y text-xs">
              {services.map((s) => (
                <li key={s.name} className="flex items-center justify-between gap-3 py-2 first:pt-0 last:pb-0">
                  <span className="min-w-0">
                    <span className="block font-medium">{s.name}</span>
                    <span className="block truncate text-[11px] text-muted-foreground">
                      {[s.detail, s.latency_ms != null && `${s.latency_ms} ms`, s.uptime_s != null && `up ${uptime(s.uptime_s)}`].filter(Boolean).join(" · ")}
                    </span>
                  </span>
                  <Status status={s.status} />
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        )}
        {sys && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <HardDrive className="size-4.5 text-primary" /> System Information
            </CardTitle>
            <CardDescription>Application, environment, deployment and storage.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 text-xs">
              <Row k="Application version" v={sys.application_version} />
              <Row k="Imaging pipeline version" v={sys.pipeline_version} />
              <Row k="Environment" v={sys.environment} />
              <Row k="Deployment" v={sys.deployment} />
              <Row k="Runtime" v={`Python ${sys.python}`} />
              <Row k="Platform" v={sys.platform} />
              <Row k="API uptime" v={uptime(sys.api_uptime_s)} />
              <Row k="Encrypted study data" v={`${sys.storage.study_data_mb} MB`} />
            </dl>
            {sys.storage.disk_total_mb != null && (
              <Meter
                label={`Disk used (${sys.storage.path})`}
                value={sys.storage.disk_used_mb}
                max={sys.storage.disk_total_mb}
                text={`${gb(sys.storage.disk_used_mb)} / ${gb(sys.storage.disk_total_mb)}`}
                warn={0.9}
              />
            )}
          </CardContent>
        </Card>
        )}
      </div>
    </div>
  );
}
