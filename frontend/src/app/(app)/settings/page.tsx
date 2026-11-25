"use client";

import { Bell, ExternalLink, FileSearch, FlaskConical, Lock, Palette, Settings, Stethoscope } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useTheme } from "next-themes";
import { Suspense, useSyncExternalStore } from "react";
import { toast } from "sonner";
import { Infrastructure } from "@/components/medvision/infrastructure";
import { DetailToggle, ModalityBadge, PageHeader, Pill, Segmented } from "@/components/medvision/primitives";
import { useAuth, useCan } from "@/components/medvision/providers";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { SYSTEM_VIEWS } from "@/lib/types";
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

function General() {
  const { theme, setTheme } = useTheme();
  // the stored theme is only known on the client: render the selector state after hydration
  const mounted = useSyncExternalStore(
    () => () => undefined,
    () => true,
    () => false,
  );
  const { user, refresh } = useAuth();
  const { data: privacy } = useApi<Record<string, string | number | boolean>>("/system/privacy");
  const detail = ((user?.preferences?.default_detail as Detail) ?? "balanced") as Detail;

  async function setDetail(d: Detail) {
    await api("/auth/me", { method: "PATCH", json: { preferences: { default_detail: d } } });
    await refresh();
    toast.success("Default detail level saved");
  }
  async function setPref(key: string, value: boolean) {
    await api("/auth/me", { method: "PATCH", json: { preferences: { [key]: value } } });
    await refresh();
    toast.success("Preference saved");
  }
  const pref = (key: string) => user?.preferences?.[key] !== false; // both notifications default to on

  return (
    <>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <Palette className="size-4" /> Appearance and preferences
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
              <Bell className="size-4" /> Notifications
            </CardTitle>
            <CardDescription>In-app notifications for your account.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            <label className="flex items-center justify-between gap-3">
              <span>
                <span className="block">Notify when generation finishes</span>
                <span className="text-xs text-muted-foreground">A notification when a report, comparison or treatment summary you are viewing is ready.</span>
              </span>
              <Switch checked={pref("notify_ready")} onCheckedChange={(v) => void setPref("notify_ready", v)} aria-label="Notify when generation finishes" />
            </label>
          </CardContent>
        </Card>
        <Card className="lg:col-span-2">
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
    </>
  );
}

type Status = [state: "yes" | "partial" | "no", note: string];
interface CapabilityRow {
  code: string;
  modality: string;
  workflow: string;
  scope: string;
  models: { id: string; name: string; installed: boolean; evaluated: boolean }[];
  features: Record<string, Status>;
}
const FEATURE_LABEL: Record<string, string> = {
  image_analysis: "Image Analysis",
  diagnosis: "Disease Diagnosis",
  localization: "Localisation",
  reports: "Reports",
  ask: "Ask Medical AI",
  comparison: "Comparison",
  treatment: "Treatment",
};
const STATE_STYLE: Record<Status[0], string> = {
  yes: "border-st-confirmed/35 text-st-confirmed",
  partial: "border-st-suspected/35 text-st-suspected",
  no: "text-muted-foreground",
};

/** Capability matrix generated by the backend router (pipeline/routing.capabilities): a feature reads "yes" only when
 * its models are installed and independently evaluated. */
function CapabilityMatrix() {
  const { data } = useApi<{ features: string[]; rows: CapabilityRow[] }>("/capabilities");
  if (!data) return <Skeleton className="mb-6 h-64 rounded-2xl" />;
  return (
    <Card className="mb-6">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm">
          <Stethoscope className="size-4" /> Capability matrix
        </CardTitle>
        <CardDescription>
          What MedVision does per modality and diagnostic workflow. &ldquo;Yes&rdquo; requires installed and independently evaluated models; hover a
          status for the reason.
        </CardDescription>
      </CardHeader>
      <CardContent className="overflow-x-auto">
        <table className="w-full min-w-[860px] text-xs">
          <thead>
            <tr className="text-left text-muted-foreground">
              <th className="w-14 py-1.5 pr-3 text-right font-medium tabular-nums">Sr. No.</th>
              <th className="py-1.5 pr-3 font-medium">Modality / workflow</th>
              {data.features.map((f) => (
                <th key={f} className="px-1.5 py-1.5 font-medium">
                  {FEATURE_LABEL[f] ?? f}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border/60">
            {data.rows.map((r, i) => (
              <tr key={r.workflow} className="align-top">
                <td className="py-2 pr-3 text-right text-muted-foreground tabular-nums">{i + 1}</td>
                <td className="py-2 pr-3">
                  <span className="flex items-center gap-1.5">
                    <ModalityBadge code={r.code} /> <span className="font-medium">{r.modality}</span>
                  </span>
                  {r.scope && <span className="mt-0.5 block text-muted-foreground">{r.scope}</span>}
                </td>
                {data.features.map((f) => {
                  const [state, note] = r.features[f];
                  return (
                    <td key={f} className="px-1.5 py-2">
                      <Pill className={STATE_STYLE[state]} title={note}>
                        {state}
                      </Pill>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

function Models() {
  const { data: models } = useApi<{ models: ModelCard[] }>("/models");
  return (
    <>
      <CapabilityMatrix />
      <div className="mb-6 grid gap-4">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <FileSearch className="size-4" /> Evidence provenance and interpretation
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-muted-foreground">
            <p>
              <span className="text-foreground">AI-assisted analysis.</span> Findings come from imaging models listed below; each finding states how it
              was validated. They are decision support and need clinician review; a finding is shown as confirmed only after a clinician confirms it in
              Findings Review.
            </p>
            <p>
              <span className="text-foreground">Highlighted regions</span> come only from detection or segmentation outputs; findings that cannot be
              localised reliably are shown without an overlay.
            </p>
            <p>
              <span className="text-foreground">Generated text</span> (reports, answers, comparisons, treatment summaries) cites numbered sources: image
              findings, MedlinePlus, PubMed and FDA labels. Each sentence is checked against them and unsupported statements are flagged.
            </p>
            <p>
              <span className="text-foreground">Interpretation.</span> Model scores are not diagnoses; a negative analysis does not exclude disease.
            </p>
          </CardContent>
        </Card>
      </div>
      <h2 id="models" className="mb-3 flex items-center gap-2 text-base font-semibold">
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

function SettingsTabs() {
  const can = useCan();
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const tabs = [
    { id: "general", label: "General", show: true },
    { id: "system", label: "System & AI Infrastructure", show: SYSTEM_VIEWS.some(can) },
    { id: "models", label: "AI Transparency", show: true },
  ].filter((t) => t.show);
  const requested = params.get("tab") ?? "general";
  const tab = tabs.some((t) => t.id === requested) ? requested : "general";
  return (
    <>
      <PageHeader
        icon={Settings}
        title="Settings"
        description="Appearance and defaults, privacy configuration, live system and AI infrastructure status, and the analysis components with their measured performance."
      />
      <Tabs value={tab} onValueChange={(v) => router.replace(v === "general" ? pathname : `${pathname}?tab=${v}`, { scroll: false })}>
        <TabsList className="mb-4">
          {tabs.map((t) => (
            <TabsTrigger key={t.id} value={t.id}>
              {t.label}
            </TabsTrigger>
          ))}
        </TabsList>
        <TabsContent value="general">
          <General />
        </TabsContent>
        {SYSTEM_VIEWS.some(can) && (
          <TabsContent value="system">
            <Infrastructure />
          </TabsContent>
        )}
        <TabsContent value="models">
          <Models />
        </TabsContent>
      </Tabs>
    </>
  );
}

export default function SettingsPage() {
  return (
    <Suspense>
      <SettingsTabs />
    </Suspense>
  );
}
