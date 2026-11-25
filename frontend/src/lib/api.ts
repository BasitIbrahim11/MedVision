"use client";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    /** machine-readable reason when the API gives one (e.g. "invalid_password", "user_not_registered") */
    public code?: string,
  ) {
    super(message);
  }
}

function detailCode(body: unknown): string | undefined {
  const d = body && typeof body === "object" && "detail" in body ? (body as { detail: unknown }).detail : null;
  return d && typeof d === "object" && !Array.isArray(d) && "code" in d ? String((d as { code: unknown }).code) : undefined;
}

function detailMessage(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (d && typeof d === "object" && !Array.isArray(d) && "message" in d) return String((d as { message: unknown }).message);
    if (Array.isArray(d))
      return d
        .map((e) => (typeof e === "object" && e && "msg" in e ? String((e as { msg: string }).msg) : String(e)))
        .join("; ");
  }
  return fallback;
}

let endingSession = false;

/**
 * The session cookie was rejected (expired, signed with another secret, or its account no longer exists).
 * Clear it before going to /login: the page gate only checks that a cookie exists and would otherwise send the
 * browser straight back, looping between /login and the app. Runs once even when many requests fail together.
 */
async function endSession() {
  if (endingSession) return;
  endingSession = true;
  try {
    await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
  } catch {
    /* navigation below still leaves the app */
  }
  // a full navigation also discards any stale client state
  // eslint-disable-next-line @next/next/no-location-assign-relative-destination
  window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
}

export async function api<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init;
  const res = await fetch(`/api${path}`, {
    credentials: "same-origin",
    ...rest,
    headers: { ...(json !== undefined ? { "Content-Type": "application/json" } : {}), ...headers },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (res.status === 401 && typeof window !== "undefined" && !path.startsWith("/auth/")) {
    void endSession();
  }
  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(res.status, detailMessage(body, `${res.status} ${res.statusText}`), detailCode(body));
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

/** Upload with progress (fetch has no upload progress events). */
export function uploadWithProgress<T>(path: string, form: FormData, onProgress: (pct: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api${path}`);
    xhr.withCredentials = true;
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as T);
      else reject(new ApiError(xhr.status, detailMessage(body, `Upload failed (${xhr.status})`)));
    };
    xhr.onerror = () => reject(new ApiError(0, "Network error during upload"));
    xhr.send(form);
  });
}

export function sliceUrl(seriesId: string, plane: string, index: number, wc?: number, ww?: number) {
  const q = new URLSearchParams({ plane, index: String(index) });
  if (wc !== undefined && ww !== undefined) {
    q.set("wc", wc.toFixed(1));
    q.set("ww", ww.toFixed(1));
  }
  return `/api/series/${seriesId}/slice?${q}`;
}

export function overlayUrl(analysisId: string, locId: string, plane: string, index: number, style = "fill") {
  return `/api/analyses/${analysisId}/overlay/${locId}?plane=${plane}&index=${index}&style=${style}`;
}
