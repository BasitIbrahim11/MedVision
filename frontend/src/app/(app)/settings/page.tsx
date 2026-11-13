"use client";

import { ExternalLink, FlaskConical, Lock, Palette, Settings } from "lucide-react";
import { useTheme } from "next-themes";
import { useSyncExternalStore } from "react";
import { toast } from "sonner";
import { DetailToggle, ModalityBadge, PageHeader, Pill, Segmented } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Detail, ModelCard } from "@/lib/types";

function EvalSummary({ ev }: { ev: Record<string, unknown> }) {
  const metrics = (ev.metrics ?? {}) as Record<string, unknown>;
  return (
    <div className="rounded-lg border border-st-confirmed/25 bg-st-confirmed/5 p-3 text-xs">
      <p className="mb-1 font-medium text-st-confirmed">Independently evaluated by MedVision</p>
      <p className="text-muted-foreground">
        {String(ev.dataset ?? "")} · n = {String(ev.n ?? "?")}
        {ev.independent_of_training_data === false && <span className="text-st-suspected"> · overlaps training data</span>}
      </p>
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
        {Object.entries(metrics)
          .filter(([, v]) => typeof v === "number" || Array.isArray(v))
          .slice(0, 12)
          .map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted-foreground">{k.replace(/_/g, " ")}</dt>
              <dd className="font-mono">{Array.isArray(v) ? `[${v.join(", ")}]` : String(v)}</dd>
            </div>
          ))}
      </dl>
      {Array.isArray(ev.notes) && (
        <ul className="mt-2 list-disc pl-4 text-[11px] text-muted-foreground">
          {(ev.notes as string[]).map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function SettingsPage() {
  const { theme, setTheme } = useTheme();
  // the stored theme is only known on the client: render the selector state after hydration
  const mounted = useSyncExternalStore(
    () => () => undefined,
    () => true,
    () => false,
  );
  const { user, refresh } = useAuth();
  const { data: models } = useApi<{ models: ModelCard[] }>("/models");
  const { data: privacy } = useApi<Record<string, string | number | boolean>>("/system/privacy");
  const detail = ((user?.preferences?.default_detail as Detail) ?? "balanced") as Detail;

  async function setDetail(d: Detail) {
    await api("/auth/me", { method: "PATCH", json: { preferences: { default_detail: d } } });
    await refresh();
    toast.success("Default detail level saved");
  }

  return (
    <>
      <PageHeader icon={Settings} title="Settings" description="Appearance, defaults, privacy configuration, and AI transparency: the analysis components and their measured performance." />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <Palette className="size-4" /> Appearance and defaults
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            <div className="flex items-center justify-between gap-3">
              <span>Theme</span>
              <Segmented
                value={mounted ? ((theme as "light" | "dark" | "system") ?? "system") : ("" as "system")}
                onChange={setTheme}
                options={[
                  { value: "light", label: "Light" },
                  { value: "dark", label: "Dark" },
                  { value: "system", label: "System" },
                ]}
              />
            </div>
            <div className="flex items-center justify-between gap-3">
              <span>Preferred answer detail</span>
              <DetailToggle value={detail} onChange={(d) => void setDetail(d)} />
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <Lock className="size-4" /> Privacy and data protection
            </CardTitle>
            <CardDescription>Server configuration (set by the administrator via environment variables).</CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-xs">
              {privacy &&
                Object.entries(privacy).map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="text-muted-foreground">{k.replace(/_/g, " ")}</dt>
                    <dd>{k === "retention_days" && v === 0 ? "disabled (kept until deleted)" : String(v)}</dd>
                  </div>
                ))}
            </dl>
          </CardContent>
        </Card>
      </div>

      <h2 id="models" className="mt-8 mb-3 flex items-center gap-2 text-base font-semibold">
        <FlaskConical className="size-4" /> AI transparency: components and measured performance
      </h2>
      <p className="mb-4 max-w-4xl text-sm text-muted-foreground">
        Published performance is quoted from each model&apos;s authors. “Independently evaluated” results were reproduced by
        MedVision&apos;s evaluation scripts on public data and are the only accuracy figures MedVision itself reports. No model
        here is clinically validated or regulatory-cleared.
      </p>
      <div className="grid gap-4 lg:grid-cols-2">
        {models?.models.map((m) => (
          <Card key={m.id}>
            <CardHeader>
              <CardTitle className="text-sm">{m.name}</CardTitle>
              <CardDescription className="flex flex-wrap items-center gap-1.5">
                {m.modalities.map((c) => (
                  <ModalityBadge key={c} code={c === "*" ? "ANY" : c} />
                ))}
                <span className="font-mono text-[11px]">{m.version}</span>
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-2.5 text-xs">
              <p>{m.task}</p>
              <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-1">
                <dt className="text-muted-foreground">Outputs</dt>
                <dd>{m.outputs}</dd>
                <dt className="text-muted-foreground">Training data</dt>
                <dd>{m.training_data}</dd>
                <dt className="text-muted-foreground">Intended use</dt>
                <dd>{m.intended_use}</dd>
                <dt className="text-muted-foreground">Licence</dt>
                <dd>{m.license}</dd>
                <dt className="text-muted-foreground">Published</dt>
                <dd>{m.published_performance}</dd>
                <dt className="text-muted-foreground">Reference</dt>
                <dd>{m.citation}</dd>
              </dl>
              {m.independent_evaluation ? (
                <EvalSummary ev={m.independent_evaluation} />
              ) : (
                <Pill className="border-st-suspected/30 text-st-suspected">not independently evaluated</Pill>
              )}
              <ul className="list-disc space-y-0.5 pl-4 text-muted-foreground">
                {m.limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
              <a href={m.source} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-primary hover:underline">
                Source <ExternalLink className="size-3" />
              </a>
            </CardContent>
          </Card>
        ))}
      </div>
    </>
  );
}
