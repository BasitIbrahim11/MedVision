import { ChevronDown } from "lucide-react";
import { MODALITIES, MODALITY_GROUPS, modalityName, SPECIMENS, SUPPORTED } from "@/lib/modalities";
import { cn } from "@/lib/utils";

export function NativeSelect({ className, children, ...props }: React.ComponentProps<"select">) {
  return (
    <div className={cn("relative", className)}>
      <select
        {...props}
        className="mv-well h-9 w-full appearance-none rounded-lg border border-input bg-background/40 py-1 pr-8 pl-2.5 text-sm outline-none transition-colors hover:border-primary/35 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/40 disabled:opacity-50 dark:bg-input/20 [&_option]:bg-popover [&_optgroup]:bg-popover"
      >
        {children}
      </select>
      <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
    </div>
  );
}

/** Modality <option>s grouped by family (radiographs are one family: chest and other body regions). */
export function ModalityOptions({ markUnsupported = false }: { markUnsupported?: boolean }) {
  return MODALITY_GROUPS.map((g) => (
    <optgroup key={g} label={g}>
      {MODALITIES.filter((m) => m.group === g).map((m) => (
        <option key={m.code} value={m.code}>
          {m.name}
          {markUnsupported && !SUPPORTED.has(m.code) ? " (viewing and description)" : ""}
        </option>
      ))}
    </optgroup>
  ));
}

/**
 * Modality filter of a table or list: "All modalities" plus the modalities present in the data, each with its complete
 * name (the value stays the internal code), sorted by name. Wide enough for the longest name; the full name is also
 * the option's tooltip.
 */
export function ModalityFilter({
  value,
  onChange,
  codes,
  className,
  allLabel = "All modalities",
}: {
  value: string;
  onChange: (code: string) => void;
  codes: (string | null | undefined)[];
  className?: string;
  allLabel?: string;
}) {
  const present = [...new Set(codes.filter((c): c is string => !!c))].sort((a, b) => modalityName(a).localeCompare(modalityName(b)));
  return (
    <NativeSelect aria-label="Filter by modality" value={value} onChange={(e) => onChange(e.target.value)} className={cn("col-span-full min-w-0 lg:col-span-1 lg:w-72", className)} title={value ? modalityName(value) : allLabel}>
      <option value="">{allLabel}</option>
      {present.map((c) => (
        <option key={c} value={c} title={modalityName(c)}>
          {modalityName(c)}
        </option>
      ))}
    </NativeSelect>
  );
}

/** Specimen / sample-type <option>s (microscopy and histopathology). */
export function SpecimenOptions() {
  return (
    <>
      <option value="">Not specified</option>
      {SPECIMENS.map((s) => (
        <option key={s} value={s}>
          {s}
        </option>
      ))}
    </>
  );
}
