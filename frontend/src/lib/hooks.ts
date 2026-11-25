"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type ApiError } from "./api";

interface State<T> {
  key: string | null;
  path: string | null;
  data?: T;
  error: string | null;
}

/** Fetch JSON from the API with loading/error state and a manual reload. */
export function useApi<T>(path: string | null) {
  const [tick, setTick] = useState(0);
  const key = path === null ? null : `${path}#${tick}`;
  const [state, setState] = useState<State<T>>({ key: null, path: null, error: null });

  useEffect(() => {
    if (path === null) return;
    let cancelled = false;
    api<T>(path)
      .then((d) => !cancelled && setState({ key, path, data: d, error: null }))
      .catch((e: ApiError) => !cancelled && setState((s) => ({ ...s, key, path, error: e.message })));
    return () => {
      cancelled = true;
    };
  }, [key, path]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const setData = useCallback((d: T) => setState((s) => ({ ...s, data: d })), []);
  // keep showing the previous data while the same resource reloads, but never another resource's data
  const data = state.path === path ? state.data : undefined;
  return { data, error: state.path === path ? state.error : null, loading: path !== null && state.key !== key, reload, setData };
}

const ACTIVE = new Set(["queued", "running"]);

/** Poll a job-like resource (anything with a `status`) until it leaves queued/running. */
export function usePolling<T extends { status: string }>(path: string | null, intervalMs = 1500) {
  const { data, error, loading, reload, setData } = useApi<T>(path);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (!path || !data || !ACTIVE.has(data.status)) return;
    timer.current = setTimeout(() => {
      api<T>(path)
        .then(setData)
        .catch(() => undefined);
    }, intervalMs);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [path, data, intervalMs, setData]);

  return { data, error, loading, reload, active: !!data && ACTIVE.has(data.status) };
}

/**
 * State remembered per viewer in localStorage (filters, sort order, view mode), so returning to a page restores it.
 * The saved value is applied after hydration; storage failures fall back to the initial value.
 */
export function usePersistentState<T extends object>(key: string, initial: T): [T, (patch: Partial<T>) => void] {
  const [state, setState] = useState<T>(initial);
  useEffect(() => {
    try {
      const saved = localStorage.getItem(key);
      // eslint-disable-next-line react-hooks/set-state-in-effect -- restore the viewer's saved state after hydration
      if (saved) setState((s) => ({ ...s, ...JSON.parse(saved) }));
    } catch {
      /* storage unavailable: defaults */
    }
  }, [key]);
  const update = useCallback(
    (patch: Partial<T>) =>
      setState((cur) => {
        const next = { ...cur, ...patch };
        try {
          localStorage.setItem(key, JSON.stringify(next));
        } catch {
          /* not persisted */
        }
        return next;
      }),
    [key],
  );
  return [state, update];
}
