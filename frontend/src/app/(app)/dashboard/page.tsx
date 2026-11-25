"use client";

import {
  Activity,
  BarChart3,
  BookOpenText,
  ClipboardCheck,
  Columns2,
  FileText,
  Images,
  LayoutDashboard,
  MessagesSquare,
  Radar,
  ScanSearch,
  Siren,
  Stethoscope,
  TrendingUp,
  Zap,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useId, useRef, useState } from "react";
import { HeroIllustration } from "@/components/medvision/hero-illustration";
import { Tilt } from "@/components/medvision/tilt";
import { useCan } from "@/components/medvision/providers";
import { UploadDialog } from "@/components/medvision/upload-dialog";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import { findingSwatches, modalityName, modalitySwatch, NEUTRAL_SWATCH, type Swatch } from "@/lib/modalities";
import type { Permission } from "@/lib/types";
import { cn } from "@/lib/utils";

interface DashboardData {
  studies: number;
  analyses_completed: number | null;
  urgent_studies: number | null;
  reports: number | null;
  comparisons: number | null;
  treatment_briefs: number | null;
  studies_by_modality: Record<string, number>;
  findings_overview: { name: string; studies: number }[] | null;
  findings_occurrences: number | null;
  total_studies_breakdown: { basis: "assessment" | "status"; parts: { key: string; count: number }[] };
  trends: Trends | null;
}
interface Trends {
  days: number;
  buckets: { label: string; start: string; end: string }[];
  series: { name: string; counts: number[]; total: number }[];
  studies_per_bucket: number[];
}

const SERIES_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)"];
const day = (iso: string) => new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });

/** Line chart of studies per finding per week (real counts). Crosshair + tooltip on hover; legend with totals. */
function TrendChart({ t }: { t: Trends }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(280, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const height = 220;
  const pad = { l: 30, r: 16, t: 12, b: 28 };
  const max = Math.max(1, ...t.series.flatMap((s) => s.counts));
  const step = max <= 5 ? 1 : Math.ceil(max / 5);
  const top = Math.ceil(max / step) * step;
  const ticks = Array.from({ length: top / step + 1 }, (_, i) => i * step);
  const n = t.buckets.length;
  const x = (i: number) => pad.l + ((width - pad.l - pad.r) * (i + 0.5)) / n;
  const y = (v: number) => pad.t + (height - pad.t - pad.b) * (1 - v / top);
  const b = hover === null ? null : t.buckets[hover];

  return (
    <div className="space-y-3">
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {t.series.map((s, k) => (
          <li key={s.name} className="flex items-center gap-2">
            <span className="h-0.5 w-4 rounded-full" style={{ background: SERIES_COLORS[k] }} />
            <span className="size-2 -ml-3 rounded-full ring-2 ring-card" style={{ background: SERIES_COLORS[k] }} />
            <span className="text-foreground/85">{s.name}</span>
            <span className="text-muted-foreground tabular-nums">({s.total})</span>
          </li>
        ))}
      </ul>
      <div ref={box} className="relative" onMouseLeave={() => setHover(null)}>
        <svg width={width} height={height} role="img" aria-label={`Studies per finding over the last ${t.days} days`} className="block">
          {ticks.map((v) => (
            <g key={v}>
              <line x1={pad.l} x2={width - pad.r} y1={y(v)} y2={y(v)} stroke="var(--border)" strokeDasharray={v ? "3 4" : undefined} />
              <text x={pad.l - 8} y={y(v)} dy="0.32em" textAnchor="end" className="fill-muted-foreground text-[11px] tabular-nums">
                {v}
              </text>
            </g>
          ))}
          {t.buckets.map((bk, i) => (
            <text key={bk.label} x={x(i)} y={height - 8} textAnchor="middle" className="fill-muted-foreground text-[11px]">
              {bk.label}
            </text>
          ))}
          {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={height - pad.b} stroke="var(--primary)" strokeOpacity={0.45} />}
          {t.series.map((s, k) => (
            <g key={s.name}>
              <polyline
                fill="none"
                stroke={SERIES_COLORS[k]}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
                points={s.counts.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
              />
              {s.counts.map((v, i) => (
                <circle key={i} cx={x(i)} cy={y(v)} r={hover === i ? 5.5 : 4} fill={SERIES_COLORS[k]} stroke="var(--card)" strokeWidth={2} />
              ))}
            </g>
          ))}
          {t.buckets.map((bk, i) => (
            <rect
              key={bk.label}
              x={x(i) - (width - pad.l - pad.r) / n / 2}
              y={0}
              width={(width - pad.l - pad.r) / n}
              height={height}
              fill="transparent"
              onMouseEnter={() => setHover(i)}
              onFocus={() => setHover(i)}
              tabIndex={0}
              aria-label={`${bk.label}: ${day(bk.start)} to ${day(bk.end)}`}
            />
          ))}
        </svg>
        {b && hover !== null && (
          <div
            className="pointer-events-none absolute top-2 z-10 min-w-44 rounded-lg border border-border bg-popover px-3 py-2 text-xs shadow-lg"
            style={x(hover) > width / 2 ? { right: width - x(hover) + 12 } : { left: x(hover) + 12 }}
          >
            <p className="mb-1 font-medium">
              {b.label} · {day(b.start)} – {day(b.end)}
            </p>
            {t.series.map((s, k) => (
              <p key={s.name} className="flex items-center gap-2">
                <span className="size-2 rounded-full" style={{ background: SERIES_COLORS[k] }} />
                <span className="flex-1 text-foreground/85">{s.name}</span>
                <span className="tabular-nums">{s.counts[hover]}</span>
              </p>
            ))}
            <p className="mt-1 border-t pt-1 text-muted-foreground">
              {t.studies_per_bucket[hover]} {t.studies_per_bucket[hover] === 1 ? "study" : "studies"} uploaded and analysed
            </p>
          </div>
        )}
      </div>
      <table className="sr-only">
        <caption>Studies per finding, last {t.days} days</caption>
        <thead>
          <tr>
            <th>Period</th>
            {t.series.map((s) => (
              <th key={s.name}>{s.name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {t.buckets.map((bk, i) => (
            <tr key={bk.label}>
              <td>
                {bk.label} ({day(bk.start)} – {day(bk.end)})
              </td>
              {t.series.map((s) => (
                <td key={s.name}>{s.counts[i]}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Stat({
  label,
  value,
  icon: Icon,
  href,
  alert,
}: {
  label: string;
  value?: number;
  icon: React.ComponentType<{ className?: string }>;
  href: string;
  alert?: boolean;
}) {
  const hot = alert && !!value;
  return (
    <Tilt className="h-full rounded-2xl" max={7}>
    <Link href={href} className="group block h-full rounded-2xl focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none">
      <Card className={cn("mv-glow h-full", hot && "bg-st-urgent/10 ring-st-urgent/40")}>
        <CardContent className="flex items-center gap-3">
          <span
            className={cn(
              "mv-orb grid size-11 shrink-0 place-items-center rounded-xl ring-1 transition-transform duration-300 group-hover:-translate-y-0.5",
              hot ? "bg-st-urgent/15 text-st-urgent ring-st-urgent/40" : "bg-accent text-primary ring-primary/25",
            )}
          >
            <Icon className="size-5" />
          </span>
          <div className="min-w-0">
            <p className="text-2xl leading-none font-semibold tabular-nums">{value ?? "—"}</p>
            <p className="mt-1 line-clamp-2 text-xs leading-tight text-muted-foreground">{label}</p>
          </div>
        </CardContent>
      </Card>
    </Link>
    </Tilt>
  );
}

/** Stat tiles fill every row, whatever number the user's permissions allow: a 60-column grid (divisible by 1-6)
 * with 2 tiles per row on phones, 3 on tablets and all in one row on wide screens; a shorter last row stretches. */
function tileSpans(i: number, n: number): React.CSSProperties {
  const span = (perRow: number) => {
    const lastRow = Math.floor((n - 1) / perRow) * perRow;
    return 60 / (i >= lastRow ? n - lastRow : perRow);
  };
  return { "--span-xs": span(2), "--span-sm": span(3), "--span-xl": span(n) } as React.CSSProperties;
}

/* Total Studies has its own validated palette (globals.css --as-*): assessment outcome, never a modality hue */
const solid = (color: string): Swatch => ({ color, striped: false });
const PART_LABEL: Record<string, [string, Swatch]> = {
  abnormal: ["Abnormality found", solid("var(--as-abnormal)")],
  indeterminate: ["Indeterminate", solid("var(--as-indeterminate)")],
  normal: ["No abnormality", solid("var(--as-normal)")],
  not_assessed: ["Description only", solid("var(--as-description)")],
  analysed: ["Analysed", solid("var(--as-normal)")],
  not_analysed: ["Not analysed yet", NEUTRAL_SWATCH],
};

interface Part {
  label: string;
  count: number;
  swatch: Swatch;
  hint?: string;
}

/** Legend / tooltip swatch: the hue, with the same stripe texture as its ring segment when striped. */
function swatchStyle(s: Swatch): React.CSSProperties {
  return { background: s.striped ? `repeating-linear-gradient(45deg, var(--cat-stripe) 0 1.4px, transparent 1.4px 3.6px), ${s.color}` : s.color };
}

/** Large donut with the total in the centre and a legend of counts and percentages (parts of one whole). */
/** Whole-number percentages that add up to exactly 100 (largest-remainder method), so the legend never reads 99% or
 * 101% because of rounding. */
function roundedShares(counts: number[], total: number): number[] {
  if (!total) return counts.map(() => 0);
  const raw = counts.map((n) => (n / total) * 100);
  const out = raw.map(Math.floor);
  let left = 100 - out.reduce((a, b) => a + b, 0);
  raw
    .map((v, i) => [v - Math.floor(v), i] as const)
    .sort((a, b) => b[0] - a[0])
    .forEach(([, i]) => {
      if (left > 0) {
        out[i] += 1;
        left -= 1;
      }
    });
  return out;
}

/** Donut with depth (soft shadow, bevel highlight, recessed centre - decoration only: segment lengths are exactly
 * proportional to the counts). Ring and legend share one order (most frequent first); each part keeps its own swatch. */
function Donut({ parts, total, center, unit }: { parts: Part[]; total: number; center: string; unit: string }) {
  const [hover, setHover] = useState<number | null>(null);
  const uid = useId().replace(/:/g, "");
  const r = 54;
  const c = 2 * Math.PI * r;
  const shown = parts.filter((p) => p.count > 0);
  const gap = shown.length > 1 ? 2.5 : 0;
  const lens = shown.map((p) => (p.count / Math.max(total, 1)) * c);
  const shares = roundedShares(shown.map((p) => p.count), total);
  const pct = (p: Part) => {
    const v = shares[shown.indexOf(p)] ?? 0;
    return !total ? "0%" : v === 0 && p.count > 0 ? "<1%" : `${v}%`;
  };
  return (
    <div className="flex flex-col items-center gap-5 sm:flex-row lg:flex-col min-[1680px]:flex-row">
      <div className="relative size-44 shrink-0">
        <svg viewBox="0 0 132 132" className="size-full -rotate-90 overflow-visible" role="img" aria-label={`${total} ${unit}: ${shown.map((p) => `${p.label} ${p.count}`).join(", ")}`}>
          <defs>
            {shown.map((p, i) =>
              p.swatch.striped ? (
                <pattern key={i} id={`${uid}-s${i}`} patternUnits="userSpaceOnUse" width="3.6" height="3.6" patternTransform="rotate(45)">
                  <rect width="3.6" height="3.6" style={{ fill: p.swatch.color }} />
                  <rect width="1.4" height="3.6" style={{ fill: "var(--cat-stripe)" }} />
                </pattern>
              ) : null,
            )}
            <linearGradient id={`${uid}-bevel`} x1="0" y1="1" x2="0" y2="0">
              <stop offset="0" stopColor="white" stopOpacity="0.34" />
              <stop offset="0.5" stopColor="white" stopOpacity="0" />
              <stop offset="1" stopColor="black" stopOpacity="0.22" />
            </linearGradient>
            <radialGradient id={`${uid}-well`}>
              <stop offset="0.72" stopColor="black" stopOpacity="0" />
              <stop offset="1" stopColor="black" stopOpacity="0.22" />
            </radialGradient>
          </defs>
          <circle cx="66" cy="66" r="46" fill={`url(#${uid}-well)`} />
          <circle cx="66" cy="66" r={r} fill="none" stroke="var(--muted)" strokeWidth="16" />
          <g className="mv-ring-shadow">
            {shown.map((p, i) => (
              <circle
                key={p.label}
                cx="66"
                cy="66"
                r={r}
                fill="none"
                style={{ stroke: p.swatch.striped ? `url(#${uid}-s${i})` : p.swatch.color }}
                strokeWidth={hover === i ? 19 : 16}
                strokeDasharray={`${Math.max(lens[i] - gap, 0.6)} ${c}`}
                strokeDashoffset={-lens.slice(0, i).reduce((x, y) => x + y, 0)}
                className="transition-[stroke-width] duration-150"
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
              >
                <title>{`${p.label}: ${p.count} (${pct(p)})`}</title>
              </circle>
            ))}
          </g>
          {/* bevel: light from the top, shade at the bottom, over the whole ring (pointer-transparent) */}
          <circle cx="66" cy="66" r={r} fill="none" stroke={`url(#${uid}-bevel)`} strokeWidth="16" className="pointer-events-none" transform="rotate(90 66 66)" />
        </svg>
        <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
          <div>
            <p className="text-4xl leading-none font-semibold tabular-nums">{center}</p>
            <p className="mt-1 text-[11px] text-muted-foreground">{unit}</p>
          </div>
        </div>
      </div>
      {/* every part is listed; a long legend scrolls instead of hiding entries */}
      <ul className="max-h-72 w-full min-w-0 space-y-1 overflow-y-auto pr-1 text-sm">
        {parts.map((p) => {
          const i = shown.indexOf(p);
          return (
            <li
              key={p.label}
              title={p.hint}
              className={cn("grid grid-cols-[auto_minmax(0,1fr)_auto_3rem] items-start gap-2 [&>span:first-child]:mt-1.5 rounded-lg px-2 py-1 transition-colors", hover === i && i >= 0 && "bg-muted")}
              onMouseEnter={() => i >= 0 && setHover(i)}
              onMouseLeave={() => setHover(null)}
            >
              <span className="size-3 rounded-full shadow-[inset_0_1px_0_rgb(255_255_255/0.35),0_1px_2px_rgb(0_0_0/0.3)]" style={swatchStyle(p.swatch)} />
              <span className="min-w-0 leading-snug break-words text-foreground/85" title={p.label}>
                {p.label}
              </span>
              <span className="tabular-nums">{p.count}</span>
              <span className="text-right text-xs tabular-nums text-muted-foreground">{pct(p)}</span>
            </li>
          );
        })}
      </ul>
      <table className="sr-only">
        <tbody>
          {parts.map((p) => (
            <tr key={p.label}>
              <td>{p.label}</td>
              <td>{p.count}</td>
              <td>{pct(p)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const QUICK: { href: string; label: string; icon: React.ComponentType<{ className?: string }>; perm: Permission }[] = [
  { href: "/analysis", label: "New Analysis", icon: ScanSearch, perm: "analysis.run" },
  { href: "/comparative-analysis", label: "Compare Studies", icon: Columns2, perm: "comparisons.create" },
  { href: "/reports", label: "Generate Report", icon: FileText, perm: "reports.create" },
  { href: "/findings-review", label: "Review Findings", icon: ClipboardCheck, perm: "findings.review" },
  { href: "/ask", label: "Ask Medical AI", icon: MessagesSquare, perm: "assistant.use" },
  { href: "/knowledge", label: "Search Knowledge", icon: BookOpenText, perm: "knowledge.view" },
];

function SectionCard({ icon: Icon, title, description, children, className }: { icon: React.ComponentType<{ className?: string }>; title: string; description: string; children: React.ReactNode; className?: string }) {
  return (
    <Card className={cn("mv-glow", className)}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Icon className="size-4.5 text-primary" /> {title}
        </CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  );
}

export default function DashboardPage() {
  const can = useCan();
  const { data, reload } = useApi<DashboardData>("/dashboard");
  const tiles = [
    can("studies.view") && <Stat key="s" label="Studies" value={data?.studies} icon={Images} href="/library" />,
    can("analysis.view") && <Stat key="a" label="Analyses completed" value={data?.analyses_completed ?? undefined} icon={ScanSearch} href="/analysis/history" />,
    can("reports.view") && <Stat key="r" label="Reports" value={data?.reports ?? undefined} icon={FileText} href="/reports/all" />,
    can("comparisons.view") && <Stat key="c" label="Comparisons" value={data?.comparisons ?? undefined} icon={Columns2} href="/comparative-analysis/history" />,
    can("treatment.view") && <Stat key="t" label="Treatment summaries" value={data?.treatment_briefs ?? undefined} icon={Stethoscope} href="/treatment/summaries" />,
    can("diagnosis.view") && <Stat key="u" label="Urgent studies" value={data?.urgent_studies ?? undefined} icon={Siren} href="/urgent-studies" alert />,
  ].filter(Boolean);
  const quick = QUICK.filter((q) => can(q.perm));
  const breakdown = data?.total_studies_breakdown;
  const findings = data?.findings_overview ?? [];
  // every stored modality separately (never folded into "Other"); unknown codes arrive from the API as Unclassified
  // ring and legend share one order (most frequent first); each modality keeps its fixed swatch (modalitySwatch)
  const byModality = Object.entries(data?.studies_by_modality ?? {}).sort((a, b) => b[1] - a[1]);
  const modalities: Part[] = byModality.map(([m, n]) => ({ label: modalityName(m), count: n, hint: m, swatch: modalitySwatch(m) }));
  const findingSw = findingSwatches(findings.length);

  return (
    <>
      <section className="mv-surface relative mb-6 overflow-hidden rounded-3xl bg-card bg-gradient-to-br from-primary/14 via-card to-card ring-1 ring-primary/15 backdrop-blur-xl">
        <span aria-hidden className="pointer-events-none absolute -top-24 -left-16 size-72 rounded-full bg-primary/15 blur-3xl" />
        <div className="relative flex flex-col gap-4 p-5 sm:p-6 md:flex-row md:items-center">
          <div className="flex min-w-0 flex-1 items-start gap-3.5">
            <span className="mv-orb mt-0.5 grid size-12 shrink-0 place-items-center rounded-2xl bg-accent text-primary ring-1 ring-primary/25">
              <LayoutDashboard className="size-5.5" />
            </span>
            <div className="min-w-0">
              <h1 className="text-2xl font-semibold tracking-tight">MedVision Overview</h1>
              <p className="mt-1 max-w-xl text-sm text-muted-foreground">Your medical imaging intelligence workspace at a glance: studies, analyses, findings and their trends.</p>
              {can("studies.create") && (
                <div className="mt-4">
                  <UploadDialog onUploaded={reload} />
                </div>
              )}
            </div>
          </div>
          <HeroIllustration className="hidden h-40 w-auto shrink-0 md:block lg:h-44" />
        </div>
      </section>
      {tiles.length > 0 && (
        <div className="-mx-1.5 grid auto-rows-fr grid-cols-[repeat(60,minmax(0,1fr))] gap-y-3">
          {tiles.map((t, i) => (
            <div key={i} className="mv-tile" style={tileSpans(i, tiles.length)}>
              {t}
            </div>
          ))}
        </div>
      )}

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        {can("studies.view") && (
          <SectionCard
            icon={Radar}
            title="Total Studies"
            description={breakdown?.basis === "assessment" ? "Every uploaded study, by the overall assessment of its analysis." : "Every uploaded study, by processing status."}
            className="h-full"
          >
            {!data || !breakdown ? (
              <Skeleton className="h-44" />
            ) : (
              <Donut
                total={data.studies}
                center={String(data.studies)}
                unit={data.studies === 1 ? "study" : "studies"}
                parts={breakdown.parts.map((p) => ({ label: PART_LABEL[p.key][0], count: p.count, swatch: PART_LABEL[p.key][1] }))}
              />
            )}
          </SectionCard>
        )}
        {can("diagnosis.view") && (
          <SectionCard
            icon={Activity}
            title="Most Frequent Findings"
            description="Share of all findings reported on the analysed studies. A study with two findings counts once for each."
            className="h-full"
          >
            {!data ? (
              <Skeleton className="h-44" />
            ) : findings.length ? (
              <Donut
                total={data.findings_occurrences ?? 0}
                center={String(data.findings_occurrences ?? 0)}
                unit="findings"
                parts={findings.map((f, i) => ({ label: f.name, count: f.studies, swatch: findingSw[i] }))}
              />
            ) : (
              <p className="text-sm text-muted-foreground">No finding reported on the analysed studies.</p>
            )}
          </SectionCard>
        )}
        {can("studies.view") && (
          <SectionCard icon={BarChart3} title="Studies by Modality" description="Uploaded studies per imaging modality." className="h-full">
            {!data ? (
              <Skeleton className="h-44" />
            ) : modalities.length ? (
              <Donut total={data.studies} center={String(modalities.length)} unit={modalities.length === 1 ? "modality" : "modalities"} parts={modalities} />
            ) : (
              <p className="text-sm text-muted-foreground">No studies yet.</p>
            )}
          </SectionCard>
        )}
      </div>

      {can("diagnosis.view") && (
        <Card className="mv-glow mt-4">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <TrendingUp className="size-4.5 text-primary" /> Disease Trends
              <span className="text-sm font-normal text-muted-foreground">(Last {data?.trends?.days ?? 30} days)</span>
            </CardTitle>
            <CardDescription>Study count trend for key findings: studies uploaded in each week that show each of the most frequently detected diseases.</CardDescription>
          </CardHeader>
          <CardContent>
            {!data ? (
              <Skeleton className="h-56" />
            ) : data.trends?.series.length ? (
              <TrendChart t={data.trends} />
            ) : (
              <p className="text-sm text-muted-foreground">No disease finding among the studies uploaded in the last {data.trends?.days ?? 30} days.</p>
            )}
          </CardContent>
        </Card>
      )}

      {quick.length > 0 && (
        <Card className="mv-glow mt-4">
          <CardContent className="flex flex-col gap-4 lg:flex-row lg:items-center">
            <div className="flex items-center gap-3 lg:border-r lg:pr-6">
              <span className="grid size-10 place-items-center rounded-xl bg-accent text-primary ring-1 ring-primary/25">
                <Zap className="size-5" />
              </span>
              <div>
                <p className="font-medium">Quick Actions</p>
                <p className="text-xs text-muted-foreground">Common tasks to get started.</p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              {quick.map((q, i) => (
                <Button
                  key={q.href}
                  variant={i === 0 ? "default" : "outline"}
                  className="rounded-full transition-[transform,box-shadow] duration-200 hover:-translate-y-0.5 hover:shadow-[0_8px_22px_-10px] hover:shadow-primary/60"
                  render={<Link href={q.href} />}
                >
                  <q.icon /> {q.label}
                </Button>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
      <p className="mt-4 text-center text-[11px] text-muted-foreground">
        All figures are counts of the records you can access. Findings come from automated image analysis and are not a diagnosis until a clinician has
        assessed the patient.
      </p>
    </>
  );
}
