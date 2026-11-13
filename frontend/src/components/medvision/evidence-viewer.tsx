"use client";

import { ChevronRight, Crosshair, ExternalLink, ShieldCheck } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { EvidenceItem, EvidenceKind, Verification } from "@/lib/types";
import { KIND_LABEL, KindBadge, Pill, Segmented, StrengthBadge } from "./primitives";

const KINDS: EvidenceKind[] = ["image", "literature", "guideline", "unverified"];

function EvidenceCard({
  item,
  active,
  onShowOnImage,
}: {
  item: EvidenceItem;
  active: boolean;
  onShowOnImage?: (item: EvidenceItem) => void;
}) {
  const [toggled, setToggled] = useState(false);
  const open = toggled || active;
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (active) ref.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [active]);
  const maturity = item.limitations.find((l) => l.startsWith("Maturity: "))?.replace("Maturity: ", "");
  const otherLimits = item.limitations.filter((l) => !l.startsWith("Maturity: "));
  return (
    <div
      ref={ref}
      id={`ev-${item.id}`}
      className={cn(
        "rounded-lg border bg-card p-3 transition-shadow",
        active && "shadow-[0_0_0_2px_var(--ring)]",
      )}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] font-semibold">{item.id}</span>
        <KindBadge kind={item.kind} short />
        <StrengthBadge strength={item.strength} basis={item.strength_basis} />
        {maturity && <Pill className="text-muted-foreground">{maturity}</Pill>}
        {item.published && <span className="text-[11px] text-muted-foreground">{item.published.slice(0, 10)}</span>}
      </div>
      <div className="mt-1.5 text-sm leading-snug font-medium">
        {item.url ? (
          <a href={item.url} target="_blank" rel="noreferrer" className="hover:text-primary hover:underline">
            {item.title}
            <ExternalLink className="ml-1 inline size-3 -translate-y-px opacity-60" />
          </a>
        ) : (
          item.title
        )}
      </div>
      <div className="mt-0.5 text-xs text-muted-foreground">
        {item.source}
        {item.pmid && <> · PMID {item.pmid}</>}
        {item.strength_basis && <> · {item.strength_basis}</>}
      </div>
      {item.excerpt && (
        <p
          className={cn("mt-2 text-xs leading-relaxed whitespace-pre-line text-foreground/80", !open && "line-clamp-3")}
        >
          {item.excerpt}
        </p>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-2">
        {item.excerpt.length > 220 && (
          <button
            type="button"
            className="inline-flex items-center text-xs text-primary hover:underline"
            onClick={() => setToggled((o) => !o)}
          >
            <ChevronRight className={cn("size-3 transition-transform", open && "rotate-90")} />
            {open ? "Collapse" : "Full passage"}
          </button>
        )}
        {item.locator && item.locator.localization_ids.length > 0 && onShowOnImage && (
          <Button size="xs" variant="outline" onClick={() => onShowOnImage(item)}>
            <Crosshair /> Show on image
          </Button>
        )}
      </div>
      {open && otherLimits.length > 0 && (
        <ul className="mt-2 list-disc space-y-0.5 pl-4 text-[11px] text-muted-foreground">
          {otherLimits.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function VerificationSummary({
  verification,
  sufficiency,
}: {
  verification?: Verification | null;
  sufficiency?: string | null;
}) {
  if (!verification && !sufficiency) return null;
  const total = verification ? verification.supported + verification.weak + verification.unsupported : 0;
  const pct = (n: number) => (total ? (n / total) * 100 : 0);
  const suffTone =
    sufficiency === "sufficient"
      ? "border-st-confirmed/30 text-st-confirmed"
      : sufficiency === "limited"
        ? "border-st-suspected/30 text-st-suspected"
        : "border-st-rejected/30 text-st-rejected";
  return (
    <div className="space-y-2 rounded-lg border bg-muted/30 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs font-medium">
          <ShieldCheck className="size-3.5 text-primary" /> Evidence verification
        </span>
        {sufficiency && <Pill className={suffTone}>evidence {sufficiency}</Pill>}
      </div>
      {verification && total > 0 && (
        <>
          <div className="flex h-1.5 overflow-hidden rounded-full bg-muted">
            <div className="bg-st-confirmed" style={{ width: `${pct(verification.supported)}%` }} />
            <div className="bg-st-suspected" style={{ width: `${pct(verification.weak)}%` }} />
            <div className="bg-st-rejected" style={{ width: `${pct(verification.unsupported)}%` }} />
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
            <span>
              <b className="text-st-confirmed">{verification.supported}</b> supported
            </span>
            <span>
              <b className="text-st-suspected">{verification.weak}</b> weak
            </span>
            <span>
              <b className="text-st-rejected">{verification.unsupported}</b> unsupported
            </span>
            {verification.removed_content.length > 0 && (
              <span>{verification.removed_content.length} dosing statement(s) removed</span>
            )}
          </div>
          <p className="text-[11px] leading-snug text-muted-foreground">{verification.method}</p>
        </>
      )}
    </div>
  );
}

export function EvidenceViewer({
  items,
  verification,
  sufficiency,
  activeId,
  onShowOnImage,
  className,
}: {
  items: EvidenceItem[];
  verification?: Verification | null;
  sufficiency?: string | null;
  activeId?: string | null;
  onShowOnImage?: (item: EvidenceItem) => void;
  className?: string;
}) {
  const [filter, setFilter] = useState<"all" | EvidenceKind>("all");
  const counts = Object.fromEntries(KINDS.map((k) => [k, items.filter((i) => i.kind === k).length]));
  const effective =
    activeId && filter !== "all" && !items.find((i) => i.id === activeId && i.kind === filter) ? "all" : filter;
  const shown = effective === "all" ? items : items.filter((i) => i.kind === effective);
  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <VerificationSummary verification={verification} sufficiency={sufficiency} />
      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          size="xs"
          value={effective}
          onChange={setFilter}
          options={[
            { value: "all", label: `All ${items.length}` },
            ...KINDS.filter((k) => counts[k] > 0).map((k) => ({
              value: k,
              label: `${KIND_LABEL[k].split(" ")[0]} ${counts[k]}`,
            })),
          ]}
        />
      </div>
      {shown.length === 0 ? (
        <p className="text-sm text-muted-foreground">No evidence in this category.</p>
      ) : (
        <div className="flex flex-col gap-2">
          {shown.map((item) => (
            <EvidenceCard key={item.id} item={item} active={item.id === activeId} onShowOnImage={onShowOnImage} />
          ))}
        </div>
      )}
    </div>
  );
}
