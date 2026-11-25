"use client";

import {
  Contrast,
  Eye,
  EyeOff,
  Layers,
  LoaderCircle,
  Move,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { api, overlayUrl, sliceUrl } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Box, Localization, SeriesInfo } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Pill, Segmented } from "./primitives";

export interface ViewerHandle {
  /** Make a localisation visible, jump to its slice and briefly highlight it. */
  focus: (localizationId: string) => void;
}

/** One model-produced region to show on its own (Diagnosis evidence, comparison change rows). */
export interface Highlight {
  key: string;
  localizationId: string;
  /** label value inside a mask localisation (one lesion / one tumour sub-region) */
  maskValue?: number | null;
  /** 2D image-pixel box [x0, y0, x1, y1] drawn around the region (masks and 2D boxes) */
  box?: number[] | null;
  slices?: number[] | null;
  label: string;
}

/** A labelled, model-localised region (disease-name badge drawn on the image beside its outline). */
export interface Annotation {
  key: string;
  /** disease / finding name shown in the badge */
  label: string;
  localizationId: string;
  maskValue?: number | null;
  /** 2D image-pixel box [x0, y0, x1, y1] or 3D voxel box [i0, j0, k0, i1, j1, k1] */
  box?: number[] | null;
  slices?: number[] | null;
  /** the selected region: emphasised, and the viewer jumps to its slice */
  active?: boolean;
  /** anatomy mode: outline and badge colour of this structure */
  color?: string;
}

type Rect = [number, number, number, number];

/** Name-badge positions beside their regions (display pixels), nudged so badges never overlap one another. */
function placeBadges(items: { key: string; label: string; rect: number[] }[], scale: number, width: number) {
  const fs = 11.5 / scale;
  const bh = fs + 6 / scale;
  const gap = 3 / scale;
  const placed: Rect[] = [];
  return items.map(({ key, label, rect }) => {
    const bw = label.length * fs * 0.56 + 10 / scale;
    const x = Math.max(0, Math.min((rect[0] + rect[2]) / 2 - bw / 2, width - bw));
    let y = rect[1] - bh - gap >= 0 ? rect[1] - bh - gap : rect[3] + gap;
    for (let tries = 0; tries < 8; tries++) {
      const hit = placed.find((p) => x < p[2] && p[0] < x + bw && y < p[3] && p[1] < y + bh);
      if (!hit) break;
      y = hit[3] + gap;
    }
    placed.push([x, y, x + bw, y + bh]);
    return { key, x, y, w: bw, h: bh, fs, anchor: [(rect[0] + rect[2]) / 2, y < rect[1] ? rect[1] : rect[3]] as [number, number] };
  });
}

/** Voxel box -> display-pixel rectangle of one slice (mirror of backend render.box3d_to_display). */
function box3dToDisplay(box: number[], shape: number[], spacing: number[], plane: string, index: number): number[] | null {
  const [i0, j0, k0, i1, j1, k1] = box;
  const [bi, bj, bk] = shape;
  const [sx, sy, sz] = spacing;
  let x0, x1, y0, y1, rowScale;
  if (plane === "axial") {
    if (!(k0 <= index + 0.5 && index + 0.5 <= k1)) return null;
    [x0, x1, y0, y1, rowScale] = [bi - i1, bi - i0, bj - j1, bj - j0, sy / sx];
  } else if (plane === "coronal") {
    if (!(j0 <= index + 0.5 && index + 0.5 <= j1)) return null;
    [x0, x1, y0, y1, rowScale] = [bi - i1, bi - i0, bk - k1, bk - k0, sz / sx];
  } else {
    if (!(i0 <= index + 0.5 && index + 0.5 <= i1)) return null;
    [x0, x1, y0, y1, rowScale] = [bj - j1, bj - j0, bk - k1, bk - k0, sz / sy];
  }
  const f = Math.abs(rowScale - 1) > 1e-3 ? rowScale : 1;
  return [x0, y0 * f, x1, y1 * f];
}

export interface ViewState {
  plane: string;
  index: number;
  zoom: number;
  panX: number;
  panY: number;
}

const SOURCE_LABEL: Record<Localization["source"], string> = {
  detection: "Detection",
  segmentation: "Segmentation",
  patch_classification: "Tile classification",
  attribution: "Explanation (Grad-CAM)",
};

export function sourceStyle(source: Localization["source"]) {
  return source === "attribution"
    ? "border-ev-unverified/40 text-ev-unverified"
    : "border-ev-image/35 text-ev-image";
}

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return { ref, size };
}

export function ImageViewer({
  seriesId,
  analysisId,
  layers = [],
  defaultVisible,
  initialFocus,
  ref: handleRef,
  view: controlledView,
  onViewChange,
  mapIndex,
  imageUrl,
  extraOverlay,
  height = 560,
  title,
  showOverlays = true,
  highlight = null,
  annotations = [],
  anatomy = false,
}: {
  seriesId: string;
  analysisId?: string;
  layers?: Localization[];
  defaultVisible?: string[];
  /** localisation to show and centre on first render */
  initialFocus?: string | null;
  ref?: React.Ref<ViewerHandle>;
  view?: ViewState;
  onViewChange?: (v: ViewState) => void;
  /** map the shared (synced) slice index to this viewer's slice index */
  mapIndex?: (i: number) => number;
  /** override the slice source (e.g. registered prior image) */
  imageUrl?: string;
  extraOverlay?: { url: string; label: string } | null;
  height?: number;
  title?: React.ReactNode;
  showOverlays?: boolean;
  /** show only this region (other layers hidden) and jump to its slices */
  highlight?: Highlight | null;
  /** labelled regions drawn together (outline + disease-name badge); ignored while `highlight` is set */
  annotations?: Annotation[];
  /** anatomy mode: each annotation is one structure - only its own label of the mask is drawn, in its colour, with
   * its name badge on the structure's extent in the CURRENT slice and plane (server-measured, never estimated) */
  anatomy?: boolean;
}) {
  const { data: info } = useApi<SeriesInfo>(`/series/${seriesId}/info`);
  const { ref, size } = useSize<HTMLDivElement>();
  const is3d = info?.ndim === 3;

  // index -1 / plane "auto" mean "not chosen yet": resolved from the series info below
  const [localView, setLocalView] = useState<ViewState>({ plane: "auto", index: -1, zoom: 1, panX: 0, panY: 0 });
  const rawView = controlledView ?? localView;
  const plane = is3d ? (rawView.plane in (info?.planes ?? {}) ? rawView.plane : "axial") : "image";
  const nSlices = info?.planes[plane]?.slices ?? 1;
  const defaultIndex = useMemo(() => {
    if (!info || info.ndim !== 3) return 0;
    const target = layers.find((l) => l.id === initialFocus) ?? layers.find((l) => l.slices && l.slices.length);
    if (target?.slices?.length) return target.slices[Math.floor(target.slices.length / 2)];
    if (target?.kind === "bbox3d" && target.box) return Math.round((target.box[2] + target.box[5]) / 2);
    return Math.floor(info.planes.axial.slices / 2);
  }, [info, layers, initialFocus]);
  const view = useMemo<ViewState>(
    () => ({ ...rawView, plane, index: rawView.index < 0 ? defaultIndex : rawView.index }),
    [rawView, plane, defaultIndex],
  );
  const setView = useCallback(
    (fn: (v: ViewState) => ViewState) => {
      const next = fn(view);
      if (onViewChange) onViewChange(next);
      else setLocalView(next);
    },
    [view, onViewChange],
  );
  const [shownHighlight, setShownHighlight] = useState<string | null>(null);
  const activeAnn = annotations.find((a) => a.active);
  const focusTarget = highlight ?? activeAnn ?? null;
  if (focusTarget && focusTarget.key !== shownHighlight && info) {
    // adjust state while rendering (React's documented pattern for reacting to a prop change)
    setShownHighlight(focusTarget.key);
    const sl = focusTarget.slices?.length
      ? focusTarget.slices
      : focusTarget.box?.length === 6
        ? [Math.round((focusTarget.box[2] + focusTarget.box[5]) / 2)]
        : null;
    if (!controlledView && is3d && sl) {
      setLocalView((v) => ({ ...v, plane: "axial", index: sl[Math.floor(sl.length / 2)] }));
    }
  }
  const ownIndex = Math.max(0, Math.min(nSlices - 1, mapIndex ? mapIndex(view.index) : view.index));
  const displayShape = info?.planes[plane]?.display_shape;
  const display = useMemo<[number, number]>(() => displayShape ?? [512, 512], [displayShape]);

  const [win, setWin] = useState<{ c: number; w: number } | null>(null);
  const [debWin, setDebWin] = useState<{ c: number; w: number } | null>(null);
  useEffect(() => {
    const t = setTimeout(() => setDebWin(win), 140);
    return () => clearTimeout(t);
  }, [win]);

  const [visible, setVisible] = useState<Set<string>>(() => {
    const v = new Set(defaultVisible ?? layers.filter((l) => l.source !== "attribution").map((l) => l.id));
    if (initialFocus) v.add(initialFocus);
    return v;
  });
  const [style, setStyle] = useState<"fill" | "contour">(annotations.length ? "contour" : "fill");
  const [opacity, setOpacity] = useState(0.75);
  const [overlaysOn, setOverlaysOn] = useState(showOverlays);
  const [tool, setTool] = useState<"pan" | "window">("pan");
  const [loadedSrc, setLoadedSrc] = useState("");
  const [flash, setFlash] = useState<string | null>(initialFocus ?? null);
  const flashTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useImperativeHandle(
    handleRef,
    () => ({
      focus(id: string) {
        const loc = layers.find((l) => l.id === id);
        if (!loc) return;
        setVisible((v) => new Set(v).add(loc.id));
        setOverlaysOn(true);
        if (is3d && loc.slices?.length) {
          setView((v) => ({ ...v, plane: "axial", index: loc.slices![Math.floor(loc.slices!.length / 2)] }));
        } else if (is3d && loc.kind === "bbox3d" && loc.box) {
          setView((v) => ({ ...v, plane: "axial", index: Math.round((loc.box![2] + loc.box![5]) / 2) }));
        }
        setFlash(loc.id);
        if (flashTimer.current) clearTimeout(flashTimer.current);
        flashTimer.current = setTimeout(() => setFlash(null), 1800);
      },
    }),
    [layers, is3d, setView],
  );

  const hasBoxes = layers.some((l) => l.kind === "bbox" || l.kind === "bbox3d");
  const [boxes, setBoxes] = useState<Box[]>([]);
  useEffect(() => {
    if (!analysisId || !hasBoxes) return;
    let cancelled = false;
    api<Box[]>(`/analyses/${analysisId}/boxes?series_id=${seriesId}&plane=${plane}&index=${ownIndex}`)
      .then((b) => !cancelled && setBoxes(b))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [analysisId, seriesId, plane, ownIndex, hasBoxes]);

  // fit to container
  const fit = useMemo(() => {
    if (!size.w || !size.h) return 1;
    return Math.min(size.w / display[1], size.h / display[0]);
  }, [size, display]);
  const scale = fit * view.zoom;

  const src = imageUrl
    ? imageUrl + (debWin ? `${imageUrl.includes("?") ? "&" : "?"}wc=${debWin.c.toFixed(1)}&ww=${debWin.w.toFixed(1)}` : "")
    : sliceUrl(seriesId, plane, ownIndex, debWin?.c, debWin?.w);
  const loaded = loadedSrc === src;

  // anatomy mode: where each structure's label lies on this slice, per mask localisation (display pixels)
  const anatomyMode = anatomy && !highlight && annotations.length > 0;
  const sliceKey = `${plane}:${ownIndex}`;
  const maskLocIds = anatomyMode ? [...new Set(annotations.filter((a) => a.maskValue != null).map((a) => a.localizationId))].sort() : [];
  const maskLocKey = maskLocIds.join(",");
  const [labelRects, setLabelRects] = useState<{ slice: string; rects: Record<string, Record<number, number[]>> } | null>(null);
  useEffect(() => {
    if (!analysisId || !maskLocKey || !info) return;
    let cancelled = false;
    Promise.all(
      maskLocKey.split(",").map((id) =>
        api<{ value: number; rect: number[] }[]>(`/analyses/${analysisId}/label-boxes/${id}?plane=${plane}&index=${ownIndex}`).then(
          (r) => [id, Object.fromEntries(r.map((x) => [x.value, x.rect]))] as const,
        ),
      ),
    )
      .then((e) => !cancelled && setLabelRects({ slice: `${plane}:${ownIndex}`, rects: Object.fromEntries(e) }))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [analysisId, maskLocKey, plane, ownIndex, info]);
  // only rectangles measured on the slice now shown (none while the new slice's are loading)
  const rectsNow = labelRects?.slice === sliceKey ? labelRects.rects : null;
  const anatomyMarks =
    anatomyMode && info && overlaysOn
      ? annotations.flatMap((a) => {
          if (a.maskValue != null) {
            const r = rectsNow?.[a.localizationId]?.[a.maskValue];
            return r ? [{ a, rect: r, outline: false }] : [];
          }
          if (a.box?.length === 4 && !is3d) return [{ a, rect: a.box.map((v) => (v * display[0]) / info.shape[0]), outline: true }];
          return [];
        })
      : [];
  const badges = placeBadges(
    anatomyMarks.map(({ a, rect }) => ({ key: a.key, label: a.label, rect })),
    scale,
    display[1],
  );

  const hlLoc = highlight ? layers.find((l) => l.id === highlight.localizationId) : undefined;
  const annMode = !anatomy && !highlight && annotations.length > 0;
  const annLocIds = new Set(annotations.map((a) => a.localizationId));
  const rasterLayers = highlight
    ? hlLoc && (hlLoc.kind === "mask" || hlLoc.kind === "heatmap") && overlaysOn
      ? [hlLoc]
      : []
    : annMode
      ? layers.filter((l) => l.kind === "mask" && annLocIds.has(l.id) && overlaysOn)
      : anatomy
        ? [] // anatomy mode draws one overlay per selected structure below
        : layers.filter((l) => (l.kind === "mask" || l.kind === "heatmap") && visible.has(l.id) && overlaysOn);
  // labelled regions on the current slice, in display pixels
  const annRects =
    annMode && info && overlaysOn
      ? annotations.flatMap((a) => {
          if (!a.box) return [];
          const rect =
            a.box.length === 6
              ? box3dToDisplay(a.box, info.shape, info.spacing, plane, ownIndex)
              : !is3d
                ? a.box.map((v) => (v * display[0]) / info.shape[0])
                : null;
          return rect ? [{ a, rect }] : [];
        })
      : [];
  const boxLayerIds = highlight
    ? new Set([highlight.localizationId])
    : annMode || anatomyMode
      ? new Set<string>() // annotation / structure outlines replace the generic detection boxes
      : new Set(layers.filter((l) => visible.has(l.id)).map((l) => l.id));
  const shownBoxes = overlaysOn ? boxes.filter((b) => boxLayerIds.has(b.id)) : [];
  // 2D highlight box (image pixels -> display pixels); 3D boxes come from the boxes endpoint above
  const hlRect =
    highlight?.box && !is3d && info && overlaysOn && hlLoc?.kind !== "bbox"
      ? highlight.box.map((v) => (v * display[0]) / info.shape[0])
      : null;
  const attributionOn = rasterLayers.some((l) => l.source === "attribution");

  // pointer interactions
  const drag = useRef<{ x: number; y: number; button: number; start: ViewState; win: { c: number; w: number } } | null>(
    null,
  );
  const onPointerDown = (e: React.PointerEvent) => {
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    drag.current = {
      x: e.clientX,
      y: e.clientY,
      button: e.button,
      start: view,
      win: win ?? { c: info?.window.center ?? 0, w: info?.window.width ?? 1 },
    };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (tool === "window" || d.button === 2) {
      const range = info ? info.intensity_range[1] - info.intensity_range[0] || 1 : 1;
      setWin({ c: d.win.c - (dy * range) / 600, w: Math.max(1, d.win.w + (dx * range) / 300) });
    } else {
      setView((v) => ({ ...v, panX: d.start.panX + dx, panY: d.start.panY + dy }));
    }
  };
  const onPointerUp = () => {
    drag.current = null;
  };
  const onWheel = (e: React.WheelEvent) => {
    if (is3d && !e.ctrlKey) {
      const step = e.deltaY > 0 ? 1 : -1;
      setView((v) => ({ ...v, index: Math.max(0, Math.min(nSlices - 1, v.index + step)) }));
    } else {
      const f = e.deltaY > 0 ? 0.9 : 1.1;
      setView((v) => ({ ...v, zoom: Math.max(0.5, Math.min(12, v.zoom * f)) }));
    }
  };
  const containerRef = ref;
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const prevent = (e: WheelEvent) => e.preventDefault();
    el.addEventListener("wheel", prevent, { passive: false });
    return () => el.removeEventListener("wheel", prevent);
  }, [containerRef]);

  const legend = anatomyMode
    ? annotations.map((a) => ({ name: a.label, color: a.color ?? "#22d3ee" }))
    : rasterLayers
        .filter((l) => l.kind === "mask" && l.labels)
        .flatMap((l) => Object.entries(l.labels!).map(([k, name]) => ({ name, color: l.colors?.[k] ?? "#22d3ee" })));

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border bg-card">
      {/* toolbar */}
      <div className="flex flex-wrap items-center gap-1.5 border-b px-2 py-1.5">
        {title && <div className="mr-1 min-w-0 truncate pl-1 text-xs font-medium">{title}</div>}
        <div className="flex-1" />
        {is3d && (
          <Segmented
            size="xs"
            value={plane}
            onChange={(p) =>
              setView((v) => ({ ...v, plane: p, index: Math.floor((info?.planes[p]?.slices ?? 1) / 2) }))
            }
            options={[
              { value: "axial", label: "Axial" },
              { value: "coronal", label: "Coronal" },
              { value: "sagittal", label: "Sagittal" },
            ]}
          />
        )}
        <Button
          size="icon-sm"
          variant={tool === "pan" ? "secondary" : "ghost"}
          title="Pan (drag)"
          onClick={() => setTool("pan")}
        >
          <Move />
        </Button>
        <Button
          size="icon-sm"
          variant={tool === "window" ? "secondary" : "ghost"}
          title="Window / level (drag; right-drag works in any mode)"
          onClick={() => setTool("window")}
        >
          <Contrast />
        </Button>
        <Button size="icon-sm" variant="ghost" title="Zoom in" onClick={() => setView((v) => ({ ...v, zoom: Math.min(12, v.zoom * 1.25) }))}>
          <ZoomIn />
        </Button>
        <Button size="icon-sm" variant="ghost" title="Zoom out" onClick={() => setView((v) => ({ ...v, zoom: Math.max(0.5, v.zoom / 1.25) }))}>
          <ZoomOut />
        </Button>
        <Button
          size="icon-sm"
          variant="ghost"
          title="Reset view and window"
          onClick={() => {
            setView((v) => ({ ...v, zoom: 1, panX: 0, panY: 0 }));
            setWin(null);
          }}
        >
          <RotateCcw />
        </Button>
        {(layers.length > 0 || extraOverlay) && (
          <Button
            size="icon-sm"
            variant={overlaysOn ? "secondary" : "ghost"}
            title={overlaysOn ? "Hide overlays (show original)" : "Show overlays"}
            onClick={() => setOverlaysOn((o) => !o)}
          >
            {overlaysOn ? <Eye /> : <EyeOff />}
          </Button>
        )}
        {layers.length > 0 && (
          <Popover>
            <PopoverTrigger render={<Button size="sm" variant="outline" className="h-7" />}>
              <Layers /> Layers
            </PopoverTrigger>
            <PopoverContent align="end" className="w-80 space-y-3">
              <div className={cn("space-y-2", anatomy && "hidden")}>
                {layers.map((l) => (
                  <label key={l.id} className="flex items-start gap-2 text-sm">
                    <Switch
                      checked={visible.has(l.id)}
                      onCheckedChange={(on) =>
                        setVisible((v) => {
                          const n = new Set(v);
                          if (on) n.add(l.id);
                          else n.delete(l.id);
                          return n;
                        })
                      }
                    />
                    <span className="min-w-0">
                      <span className="block truncate font-medium">{l.label}</span>
                      <Pill className={sourceStyle(l.source)}>{SOURCE_LABEL[l.source]}</Pill>
                    </span>
                  </label>
                ))}
              </div>
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>Overlay opacity</span>
                  <span>{Math.round(opacity * 100)}%</span>
                </div>
                <Slider value={[opacity]} min={0.1} max={1} step={0.05} onValueChange={(v) => setOpacity((v as number[])[0])} />
              </div>
              <Segmented
                size="xs"
                value={style}
                onChange={setStyle}
                options={[
                  { value: "fill", label: "Filled masks" },
                  { value: "contour", label: "Contours" },
                ]}
              />
              {info && Object.keys(info.presets).length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {Object.entries(info.presets).map(([name, [c, w]]) => (
                    <Button key={name} size="xs" variant="outline" onClick={() => setWin({ c, w })}>
                      {name}
                    </Button>
                  ))}
                </div>
              )}
            </PopoverContent>
          </Popover>
        )}
      </div>

      {/* canvas */}
      <div
        ref={ref}
        className="relative touch-none overflow-hidden bg-viewer select-none"
        style={{ height, cursor: tool === "window" ? "ns-resize" : "grab" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
        onWheel={onWheel}
        onContextMenu={(e) => e.preventDefault()}
      >
        {info && size.w > 0 && (
          <div
            className="absolute top-1/2 left-1/2"
            style={{
              width: display[1],
              height: display[0],
              transform: `translate(-50%, -50%) translate(${view.panX}px, ${view.panY}px) scale(${scale})`,
              transformOrigin: "center",
            }}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={src}
              alt="medical image slice"
              draggable={false}
              onLoad={() => setLoadedSrc(src)}
              className="absolute inset-0 h-full w-full"
            />
            {rasterLayers.map((l) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                key={l.id + (highlight?.maskValue ?? "")}
                src={
                  overlayUrl(analysisId!, l.id, plane, ownIndex, style) +
                  (highlight?.maskValue != null ? `&value=${highlight.maskValue}` : "")
                }
                alt={l.label}
                draggable={false}
                className={cn("absolute inset-0 h-full w-full transition-opacity", flash === l.id && "animate-pulse")}
                style={{ opacity }}
              />
            ))}
            {anatomyMode &&
              overlaysOn &&
              annotations
                .filter((a) => a.maskValue != null)
                .map((a) => (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    key={a.key}
                    src={`${overlayUrl(analysisId!, a.localizationId, plane, ownIndex, style)}&value=${a.maskValue}`}
                    alt={a.label}
                    draggable={false}
                    className="absolute inset-0 h-full w-full"
                    style={{ opacity }}
                  />
                ))}
            {anatomyMarks.length > 0 && (
              <svg className="pointer-events-none absolute inset-0 h-full w-full overflow-visible" viewBox={`0 0 ${display[1]} ${display[0]}`}>
                {anatomyMarks.map(({ a, rect, outline }, i) => {
                  const b = badges[i];
                  const color = a.color ?? "#22d3ee";
                  return (
                    <g key={a.key} data-structure={a.label}>
                      {outline && (
                        <rect
                          x={rect[0]}
                          y={rect[1]}
                          width={rect[2] - rect[0]}
                          height={rect[3] - rect[1]}
                          rx={2 / scale}
                          fill="none"
                          stroke={color}
                          strokeWidth={(a.active ? 2.4 : 1.6) / scale}
                        />
                      )}
                      <line x1={b.anchor[0]} y1={b.anchor[1]} x2={b.x + b.w / 2} y2={b.y < b.anchor[1] ? b.y + b.h : b.y} stroke={color} strokeWidth={1 / scale} />
                      <rect
                        x={b.x}
                        y={b.y}
                        width={b.w}
                        height={b.h}
                        rx={b.h / 2}
                        fill="rgba(2,6,23,0.82)"
                        stroke={color}
                        strokeWidth={(a.active ? 1.8 : 1) / scale}
                      />
                      <text x={b.x + b.w / 2} y={b.y + b.h / 2} textAnchor="middle" dominantBaseline="central" fill="#fff" fontSize={b.fs} fontWeight={600}>
                        {a.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
            {overlaysOn && extraOverlay && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={extraOverlay.url} alt={extraOverlay.label} draggable={false} className="absolute inset-0 h-full w-full" style={{ opacity }} />
            )}
            {hlRect && (
              <svg className="pointer-events-none absolute inset-0 h-full w-full overflow-visible" viewBox={`0 0 ${display[1]} ${display[0]}`}>
                <rect
                  x={hlRect[0] - 4 / scale}
                  y={hlRect[1] - 4 / scale}
                  width={hlRect[2] - hlRect[0] + 8 / scale}
                  height={hlRect[3] - hlRect[1] + 8 / scale}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth={2.4 / scale}
                  strokeDasharray={`${6 / scale} ${4 / scale}`}
                  className="animate-pulse"
                />
                <text x={hlRect[0]} y={hlRect[1] - 9 / scale} fill="#f59e0b" fontSize={13 / scale} fontWeight={600}>
                  {highlight!.label}
                </text>
              </svg>
            )}
            {shownBoxes.length > 0 && (
              <svg className="absolute inset-0 h-full w-full overflow-visible" viewBox={`0 0 ${display[1]} ${display[0]}`}>
                {shownBoxes.map((b) => {
                  const [x0, y0, x1, y1] = b.rect;
                  const color = b.status === "indeterminate" ? "#94a3b8" : "#f59e0b";
                  const sw = 2 / scale;
                  return (
                    <g key={b.id} className={cn(flash === b.id && "animate-pulse")}>
                      <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke={color} strokeWidth={sw * 1.2} />
                      <text x={x0} y={y0 - 4 / scale} fill={color} fontSize={12 / scale} fontWeight={600}>
                        {b.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
            {annRects.length > 0 && (
              <svg className="pointer-events-none absolute inset-0 h-full w-full overflow-visible" viewBox={`0 0 ${display[1]} ${display[0]}`}>
                {annRects
                  .slice()
                  .sort((p, q) => Number(!!p.a.active) - Number(!!q.a.active))
                  .map(({ a, rect }) => {
                    const [x0, y0, x1, y1] = rect;
                    const color = a.active ? "#f59e0b" : "#38bdf8";
                    const fs = 11.5 / scale;
                    const padX = 5 / scale;
                    const bh = fs + 6 / scale;
                    const bw = a.label.length * fs * 0.56 + padX * 2;
                    const above = y0 - bh - 3 / scale >= 0;
                    const by = above ? y0 - bh - 3 / scale : y1 + 3 / scale;
                    const bx = Math.max(0, Math.min(x0, display[1] - bw));
                    return (
                      <g key={a.key} data-annotation={a.label}>
                        <rect
                          x={x0 - 3 / scale}
                          y={y0 - 3 / scale}
                          width={x1 - x0 + 6 / scale}
                          height={y1 - y0 + 6 / scale}
                          rx={3 / scale}
                          fill="none"
                          stroke={color}
                          strokeWidth={(a.active ? 2.2 : 1.4) / scale}
                          strokeDasharray={a.active ? undefined : `${5 / scale} ${3 / scale}`}
                        />
                        <rect x={bx} y={by} width={bw} height={bh} rx={4 / scale} fill="rgba(2,6,23,0.78)" stroke={color} strokeWidth={1 / scale} />
                        <text x={bx + padX} y={by + bh / 2} dominantBaseline="central" fill="#fff" fontSize={fs} fontWeight={600}>
                          {a.label}
                        </text>
                      </g>
                    );
                  })}
              </svg>
            )}
          </div>
        )}
        {(!info || !loaded) && (
          <div className="absolute inset-0 grid place-items-center">
            <LoaderCircle className="size-6 animate-spin text-white/50" />
          </div>
        )}
        {attributionOn && (
          <div className="absolute top-2 left-2 rounded-md bg-black/70 px-2 py-1 text-[11px] text-amber-300">
            Explanatory heatmap — shows what drove the score, not a detected lesion
          </div>
        )}
        {legend.length > 0 && (
          <div className="absolute bottom-2 left-2 flex max-w-[70%] flex-wrap gap-x-2 gap-y-0.5 rounded-md bg-black/65 px-2 py-1 text-[10.5px] text-white/85">
            {legend.map((l) => (
              <span key={l.name} className="flex items-center gap-1">
                <span className="size-2 rounded-full" style={{ background: l.color }} />
                {l.name}
              </span>
            ))}
          </div>
        )}
        <div className="absolute right-2 bottom-2 rounded-md bg-black/65 px-2 py-1 font-mono text-[10.5px] text-white/80">
          {is3d ? `${plane} ${ownIndex + 1}/${nSlices} · ` : ""}
          {Math.round(view.zoom * 100)}%{win ? ` · W ${win.w.toFixed(0)} L ${win.c.toFixed(0)}` : ""}
        </div>
      </div>
      {is3d && (
        <div className="flex items-center gap-3 border-t px-3 py-2">
          <span className="w-16 font-mono text-[11px] text-muted-foreground">
            {ownIndex + 1}/{nSlices}
          </span>
          <Slider
            value={[view.index]}
            min={0}
            max={Math.max(0, nSlices - 1)}
            step={1}
            onValueChange={(v) => setView((s) => ({ ...s, index: (v as number[])[0] }))}
          />
        </div>
      )}
    </div>
  );
}
