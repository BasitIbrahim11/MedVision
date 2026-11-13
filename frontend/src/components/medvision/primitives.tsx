"use client";

import { CircleCheck, CircleExclamationPoint, CircleX, LoaderCircle, Siren } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Detail, EvidenceKind, Finding, Review, Strength } from "@/lib/types";

export function PageHeader({
  title,
  description,
  actions,
  icon: Icon,
}: {
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  icon?: React.ComponentType<{ className?: string }>;
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div className="flex items-start gap-3">
        {Icon && (
          <span className="mt-0.5 grid size-9 shrink-0 place-items-center rounded-lg bg-accent text-accent-foreground">
            <Icon className="size-4.5" />
          </span>
        )}
        <div>
          <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
          {description && <p className="mt-0.5 max-w-3xl text-sm text-muted-foreground">{description}</p>}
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
  return <Pill className="border-primary/30 bg-primary/8 font-mono text-primary">{code}</Pill>;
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
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
  size?: "sm" | "xs";
}) {
  return (
    <div role="radiogroup" className="inline-flex rounded-lg bg-muted p-0.5">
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
            value === o.value ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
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
    <div className={cn("flex gap-2.5 rounded-lg border px-3 py-2.5 text-sm", style, className)}>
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
