"use client";

import { ArrowDownWideNarrow, ArrowUpNarrowWide, ChevronsUpDown, FilterX, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { TableCell, TableHead } from "@/components/ui/table";
import { cn } from "@/lib/utils";

/** Shared pieces of the data-heavy tables (library, reports, comparisons, treatment, users, audit logs). */

export interface SortState {
  sort: string;
  dir: "asc" | "desc";
}

export function sortRows<T>(rows: T[], s: SortState, by: Record<string, (r: T) => string | number>): T[] {
  const key = by[s.sort];
  if (!key) return rows;
  const dir = s.dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = key(a);
    const y = key(b);
    return (typeof x === "string" && typeof y === "string" ? x.localeCompare(y) : x < y ? -1 : x > y ? 1 : 0) * dir;
  });
}

/** Clickable column header: first click sorts by the column, the next reverses the order. */
export function SortHead({
  k,
  label,
  state,
  onSort,
  className,
}: {
  k: string;
  label: string;
  state: SortState;
  onSort: (s: SortState) => void;
  className?: string;
}) {
  const active = state.sort === k;
  const Icon = !active ? ChevronsUpDown : state.dir === "asc" ? ArrowUpNarrowWide : ArrowDownWideNarrow;
  return (
    <TableHead className={className} aria-sort={active ? (state.dir === "asc" ? "ascending" : "descending") : "none"}>
      <button
        type="button"
        className={cn("inline-flex items-center gap-1 hover:text-foreground", active && "text-foreground")}
        onClick={() => onSort(active ? { sort: k, dir: state.dir === "asc" ? "desc" : "asc" } : { sort: k, dir: /date|created/.test(k) ? "desc" : "asc" })}
      >
        {label}
        <Icon className={cn("size-3.5", !active && "opacity-40")} />
      </button>
    </TableHead>
  );
}

/** "Sr. No." column: the row's position in the table as displayed (after filtering and sorting; on paginated tables
 * pass the offset of the page), never a database id. */
export function SrHead({ className }: { className?: string }) {
  return <TableHead className={cn("w-14 text-right tabular-nums", className)}>Sr. No.</TableHead>;
}

export function SrCell({ n, className }: { n: number; className?: string }) {
  return <TableCell className={cn("w-14 text-right text-xs tabular-nums text-muted-foreground", className)}>{n}</TableCell>;
}

export function SearchBox({ value, onChange, placeholder, label }: { value: string; onChange: (v: string) => void; placeholder: string; label: string }) {
  return (
    <div className="relative min-w-0 flex-1">
      <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
      <Input value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} aria-label={label} className="h-9 pl-8" />
    </div>
  );
}

/** "n of m" count plus a clear-filters button when any filter is active. */
export function FilterSummary({ shown, total, active, onClear, noun }: { shown: number; total: number; active: boolean; onClear: () => void; noun: string }) {
  return (
    <span className="flex items-center gap-2 text-xs text-muted-foreground">
      <span aria-live="polite">
        {shown} of {total} {noun}
      </span>
      {active && (
        <Button size="sm" variant="ghost" onClick={onClear}>
          <FilterX /> Clear
        </Button>
      )}
    </span>
  );
}

export function matches(q: string, ...fields: (string | null | undefined)[]) {
  const t = q.trim().toLowerCase();
  return !t || fields.some((f) => (f ?? "").toLowerCase().includes(t));
}
