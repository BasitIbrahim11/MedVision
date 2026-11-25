"use client";

import { LoaderCircle, RotateCcw } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { api } from "@/lib/api";
import { useApi, usePolling } from "@/lib/hooks";
import { modalityName } from "@/lib/modalities";
import type { Analysis, Study } from "@/lib/types";
import { cn } from "@/lib/utils";
import { NativeSelect } from "./native-select";
import { Notice } from "./primitives";


/** Each section (and each selector within it) keeps its own study: choosing a study in one section never changes
 * another. The choice is remembered per section so it survives navigating away and back. */
function storageKey(pathname: string, param: string) {
  return `mv:study:${pathname.split("/")[1] || "home"}:${param}`;
}

function remember(key: string, id: string) {
  try {
    if (id) localStorage.setItem(key, id);
    else localStorage.removeItem(key);
  } catch {
    /* storage unavailable: the selection is still kept in the URL */
  }
}

function remembered(key: string): string {
  try {
    return localStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

/**
 * The study this section works on: `?<param>=` in the URL, else this section's own last choice (if that study still
 * exists). Links that still carry `?analysis=` are resolved to that analysis's study.
 */
export function useSelectedStudy(param = "study"): [string, (id: string) => void] {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const fromUrl = params.get(param) ?? "";
  const legacy = param === "study" ? params.get("analysis") : null;
  const { data: linked } = useApi<Analysis>(!fromUrl && legacy ? `/analyses/${legacy}` : null);
  const { data: studies } = useApi<Study[]>(fromUrl ? null : "/studies");
  const key = storageKey(pathname, param);

  const query = params.toString();
  const select = useCallback(
    (id: string) => {
      remember(key, id);
      const q = new URLSearchParams(query);
      q.delete("analysis");
      if (id) q.set(param, id);
      else q.delete(param);
      router.replace(q.size ? `${pathname}?${q}` : pathname, { scroll: false });
    },
    [router, pathname, query, key, param],
  );

  const fresh = params.has("fresh");
  useEffect(() => {
    if (fresh) return; // a fresh workspace was requested: nothing is restored (see useFreshWorkspace)
    if (fromUrl) remember(key, fromUrl);
    else if (linked) select(linked.study_id);
    else if (!legacy && studies) {
      const last = remembered(key);
      if (last && studies.some((s) => s.id === last)) select(last);
    }
  }, [fromUrl, linked, legacy, studies, select, key, fresh]);

  return [fromUrl, select];
}

/**
 * `?fresh=1` (Back from a detail page): forget this section's remembered study selections and return a new key, so
 * the workspace remounts with no selection, results, loading indicators or other transient state. Saved records
 * are untouched. Next.js keeps visited pages mounted, so this also resets a page that is merely revealed again.
 */
export function useFreshWorkspace(params: string[] = ["study"]): number {
  const router = useRouter();
  const pathname = usePathname();
  const search = useSearchParams();
  const fresh = search.get("fresh");
  const [epoch, setEpoch] = useState(0);
  const keys = params.map((p) => storageKey(pathname, p)).join("|");
  useEffect(() => {
    if (!fresh) return;
    keys.split("|").forEach((k) => remember(k, ""));
    // eslint-disable-next-line react-hooks/set-state-in-effect -- remount the workspace once the selections are cleared
    setEpoch((e) => e + 1);
    router.replace(pathname, { scroll: false });
  }, [fresh, keys, pathname, router]);
  return epoch;
}

/** Choose any study in the Image Library (all modalities). */
export function StudyPicker({
  value,
  onChange,
  className,
  label = "Study",
  placeholder = "Select a study from the Image Library…",
  exclude = [],
}: {
  value: string;
  onChange: (id: string) => void;
  className?: string;
  label?: string;
  placeholder?: string;
  exclude?: string[];
}) {
  const { data: studies } = useApi<Study[]>("/studies");
  const current = studies?.find((s) => s.id === value);
  return (
    <div className={cn("flex min-w-0 items-center gap-2", className)}>
      {current?.series[0] && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={`/api/series/${current.series[0].id}/thumbnail`}
          alt=""
          className="size-9 shrink-0 rounded-md border bg-viewer object-contain"
        />
      )}
      <NativeSelect value={value} onChange={(e) => onChange(e.target.value)} className="min-w-0 flex-1" aria-label={label}>
        <option value="">{studies && !studies.length ? "No studies yet: upload one in the Image Library" : placeholder}</option>
        {(studies ?? [])
          .filter((s) => s.id === value || !exclude.includes(s.id))
          .map((s) => (
            <option key={s.id} value={s.id}>
              {s.title} · {modalityName(s.modality)} · {new Date(s.created_at).toLocaleDateString()}
            </option>
          ))}
      </NativeSelect>
    </div>
  );
}

/**
 * The study's current analysis, shared by every section: reused when it exists, joined while it runs, started
 * only when there is none (POST /studies/{id}/analysis). Polls until the analysis is complete.
 */
export function useStudyAnalysis(studyId: string) {
  const [state, setState] = useState<{ key: string; id: string | null; error: string | null }>({
    key: "",
    id: null,
    error: null,
  });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!studyId) return;
    let cancelled = false;
    api<Analysis>(`/studies/${studyId}/analysis`, { method: "POST" })
      .then((a) => !cancelled && setState({ key: studyId, id: a.id, error: null }))
      .catch((e: Error) => !cancelled && setState({ key: studyId, id: null, error: e.message }));
    return () => {
      cancelled = true;
    };
  }, [studyId, tick]);
  const mine = state.key === studyId;
  const { data: analysis, active } = usePolling<Analysis>(mine && state.id ? `/analyses/${state.id}` : null, 1200);
  const ready = !!analysis && analysis.status === "completed" && analysis.id === state.id;
  return {
    analysis: ready ? analysis : undefined,
    running: analysis && analysis.id === state.id && (active || analysis.status === "queued") ? analysis : undefined,
    failed: analysis?.status === "failed" ? analysis : undefined,
    error: mine ? state.error : null,
    retry: () => setTick((t) => t + 1),
  };
}

/** Progress of the (shared) image analysis while a section waits for it. */
export function AnalysisProgress({
  state,
}: {
  state: ReturnType<typeof useStudyAnalysis>;
}) {
  if (state.error)
    return (
      <Notice tone="danger" title="The study could not be opened">
        {state.error}
      </Notice>
    );
  if (state.failed)
    return (
      <Notice tone="danger" title="Image analysis failed">
        <p>{state.failed.error}</p>
        <Button size="sm" variant="outline" className="mt-2" onClick={state.retry}>
          <RotateCcw /> Try again
        </Button>
      </Notice>
    );
  const a = state.running;
  return (
    <Card>
      <CardContent className="flex items-center gap-3 text-sm">
        <LoaderCircle className="size-5 shrink-0 animate-spin text-primary" />
        <div>
          <p className="font-medium" aria-live="polite">
            {a?.status === "running" ? `Analysing the image: ${a.progress || "starting"}…` : "Preparing the image analysis…"}
          </p>
          <p className="text-xs text-muted-foreground">
            Each study is analysed once; every section then reuses the same result.
          </p>
        </div>
      </CardContent>
    </Card>
  );
}
