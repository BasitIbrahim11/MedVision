"use client";

import { ArrowLeft, CircleCheck, CircleExclamationPoint, CircleX, Download, LoaderCircle, Siren } from "lucide-react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { modalityName } from "@/lib/modalities";
import type { Detail, EvidenceKind, Finding, Review, Strength } from "@/lib/types";

export function PageHeader({
  title,
  description,
  actions,
  icon: Icon,
  back,
}: {
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  icon?: React.ComponentType<{ className?: string }>;
  /** secondary / detail pages: the parent page the Back arrow returns to */
  back?: { href: string; label: string };
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div className="flex min-w-0 items-start gap-3.5">
        {back && (
          <Link
            href={back.href}
            aria-label={`Back to ${back.label}`}
            title={`Back to ${back.label}`}
            className="mv-raised mt-1.5 grid size-9 shrink-0 place-items-center rounded-xl border border-border bg-card text-muted-foreground backdrop-blur transition-colors hover:border-primary/40 hover:text-primary focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          >
            <ArrowLeft className="size-4.5" />
          </Link>
        )}
        {Icon && (
          <span className="mv-orb mt-0.5 grid size-11 shrink-0 place-items-center rounded-xl bg-accent text-primary ring-1 ring-primary/25">
            <Icon className="size-5" />
          </span>
        )}
        <div className="min-w-0">
          <h1 className="text-[22px] font-semibold tracking-tight">{title}</h1>
          {description && <div className="mt-0.5 max-w-3xl text-sm text-muted-foreground">{description}</div>}
        </div>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Pill({ className, children, title }: { className?: string; children: React.ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] leading-none font-medium whitespace-nowrap",
        className,
      )}
    >
      {children}
    </span>
  );
}

const KIND_STYLE: Record<EvidenceKind, string> = {
  image: "border-ev-image/30 bg-ev-image/10 text-ev-image",
  literature: "border-ev-literature/30 bg-ev-literature/10 text-ev-literature",
  guideline: "border-ev-guideline/30 bg-ev-guideline/10 text-ev-guideline",
  unverified: "border-ev-unverified/35 bg-ev-unverified/10 text-ev-unverified",
};
export const KIND_LABEL: Record<EvidenceKind, string> = {
  image: "Imaging finding",
  literature: "Medical literature",
  guideline: "Clinical guideline",
  unverified: "Unverified",
};

export function KindBadge({ kind, short }: { kind: EvidenceKind; short?: boolean }) {
  return <Pill className={KIND_STYLE[kind]}>{short ? kind : KIND_LABEL[kind]}</Pill>;
}

const STRENGTH_STYLE: Record<Strength, string> = {
  high: "border-st-confirmed/30 text-st-confirmed",
  moderate: "border-ev-image/30 text-ev-image",
  low: "border-st-suspected/30 text-st-suspected",
  insufficient: "border-st-rejected/30 text-st-rejected",
};

export function StrengthBadge({ strength, basis }: { strength: Strength; basis?: string }) {
  return (
    <Pill className={STRENGTH_STYLE[strength]} title={basis}>
      {strength} strength
    </Pill>
  );
}

export function FindingStatus({ finding, review }: { finding: Finding; review?: Review }) {
  if (review?.decision === "confirmed")
    return (
      <Pill className="border-st-confirmed/30 bg-st-confirmed/10 text-st-confirmed" title={`Confirmed by ${review.reviewer}`}>
        <CircleCheck className="size-3" /> Clinician-confirmed
      </Pill>
    );
  if (review?.decision === "rejected")
    return (
      <Pill className="border-st-rejected/30 bg-st-rejected/10 text-st-rejected" title={`Rejected by ${review.reviewer}`}>
        <CircleX className="size-3" /> Rejected by clinician
      </Pill>
    );
  const map: Record<Finding["status"], [string, string]> = {
    suspected: ["AI-detected", "border-st-suspected/35 bg-st-suspected/10 text-st-suspected"],
    present: ["AI finding", "border-ev-image/30 bg-ev-image/10 text-ev-image"],
    indeterminate: ["Indeterminate", "border-st-indeterminate/35 bg-st-indeterminate/10 text-st-indeterminate"],
    not_detected: ["Not detected", "border-border text-muted-foreground"],
  };
  const [label, style] = map[finding.status];
  return <Pill className={style}>{label}</Pill>;
}

export function UrgencyBadge({ urgency, basis }: { urgency?: Finding["urgency"]; basis?: string }) {
  if (!urgency || urgency === "routine") return null;
  return urgency === "urgent" ? (
    <Pill className="border-st-urgent/40 bg-st-urgent/12 text-st-urgent" title={basis}>
      <Siren className="size-3" /> Urgent review
    </Pill>
  ) : (
    <Pill className="border-st-suspected/30 text-st-suspected" title={basis}>
      Follow-up
    </Pill>
  );
}

export function JobStatus({ status, progress }: { status: string; progress?: string }) {
  if (status === "completed")
    return <Pill className="border-st-confirmed/30 text-st-confirmed">Completed</Pill>;
  if (status === "failed") return <Pill className="border-st-rejected/30 text-st-rejected">Failed</Pill>;
  return (
    <Pill className="border-ev-image/30 text-ev-image">
      <LoaderCircle className="size-3 animate-spin" /> {progress || status}
    </Pill>
  );
}

export function ModalityBadge({ code }: { code: string }) {
  return (
    <Pill className="border-primary/30 bg-primary/8 font-mono text-primary" title={modalityName(code)}>
      {code}
    </Pill>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  children,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed px-6 py-12 text-center">
      <Icon className="size-8 text-muted-foreground/70" />
      <p className="font-medium">{title}</p>
      {children && <div className="max-w-md text-sm text-muted-foreground">{children}</div>}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  size = "sm",
  label,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
  size?: "sm" | "xs";
  /** accessible name of the group */
  label?: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="mv-well inline-flex shrink-0 rounded-lg bg-muted p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={cn(
            "rounded-md font-medium transition-colors",
            size === "sm" ? "px-2.5 py-1 text-xs" : "px-2 py-0.5 text-[11px]",
            value === o.value ? "bg-background bg-(image:--sheen) text-foreground shadow-(--elev-1)" : "text-muted-foreground hover:text-foreground",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function DetailToggle({ value, onChange }: { value: Detail; onChange: (d: Detail) => void }) {
  return (
    <Segmented
      value={value}
      onChange={onChange}
      options={[
        { value: "short", label: "Short" },
        { value: "balanced", label: "Balanced" },
        { value: "detailed", label: "Detailed" },
      ]}
    />
  );
}

export function Notice({
  tone = "info",
  title,
  children,
  className,
}: {
  tone?: "info" | "warn" | "danger";
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  const style = {
    info: "border-ev-image/25 bg-ev-image/6",
    warn: "border-st-suspected/30 bg-st-suspected/8",
    danger: "border-st-urgent/35 bg-st-urgent/8",
  }[tone];
  const Icon = tone === "danger" ? Siren : CircleExclamationPoint;
  const iconStyle = { info: "text-ev-image", warn: "text-st-suspected", danger: "text-st-urgent" }[tone];
  return (
    <div className={cn("flex gap-2.5 rounded-xl border bg-(image:--sheen) px-3 py-2.5 text-sm shadow-(--bevel)", style, className)}>
      <Icon className={cn("mt-0.5 size-4 shrink-0", iconStyle)} />
      <div className="min-w-0 space-y-0.5">
        {title && <p className="font-medium">{title}</p>}
        <div className="text-muted-foreground">{children}</div>
      </div>
    </div>
  );
}

export function ScoreBar({ score, threshold }: { score?: number | null; threshold?: number | null }) {
  if (score === undefined || score === null) return null;
  const pct = Math.max(0, Math.min(1, score)) * 100;
  return (
    <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-muted" title={`score ${score.toFixed(3)}`}>
      <div
        className={cn("h-full rounded-full", score >= (threshold ?? 0.5) ? "bg-st-suspected" : "bg-st-indeterminate/60")}
        style={{ width: `${pct}%` }}
      />
      {threshold !== undefined && threshold !== null && threshold <= 1 && (
        <div className="absolute top-0 h-full w-px bg-foreground/60" style={{ left: `${threshold * 100}%` }} />
      )}
    </div>
  );
}

export function fmtDate(iso?: string | null) {
  if (!iso) return "";
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** PDF / DOCX download links for a stored document (no regeneration). */
export function ExportButtons({ base, compact = false }: { base: string; compact?: boolean }) {
  return (
    <>
      {(["pdf", "docx"] as const).map((f) =>
        compact ? (
          <Button
            key={f}
            size="icon-sm"
            variant="ghost"
            aria-label={`Download ${f.toUpperCase()}`}
            title={`Download ${f.toUpperCase()}`}
            render={<a href={`${base}/export?format=${f}`} download />}
          >
            <span className="text-[9.5px] font-semibold tracking-wide">{f.toUpperCase()}</span>
          </Button>
        ) : (
          <Button key={f} variant="outline" render={<a href={`${base}/export?format=${f}`} download />}>
            <Download /> {f.toUpperCase()}
          </Button>
        ),
      )}
    </>
  );
}

const DETAIL_LABEL: Record<string, string> = { short: "Short", balanced: "Balanced", detailed: "Detailed" };
export function DetailBadge({ detail }: { detail: string }) {
  return <Pill className="border-primary/25 text-foreground/80">{DETAIL_LABEL[detail] ?? detail}</Pill>;
}

const ROLE_STYLE: Record<string, string> = {
  admin: "border-primary/40 bg-primary/10 text-primary",
  manager: "border-chart-2/40 text-chart-2",
  standard: "border-border text-foreground/80",
  readonly: "border-border text-muted-foreground",
};
export function RoleBadge({ role, label }: { role: string; label: string }) {
  return <Pill className={ROLE_STYLE[role] ?? ROLE_STYLE.standard}>{label}</Pill>;
}
