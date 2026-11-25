"use client";

import { Bone, Check, MapPinOff } from "lucide-react";
import { Suspense, useState } from "react";
import { type Annotation, ImageViewer } from "@/components/medvision/image-viewer";
import { EmptyState, PageHeader } from "@/components/medvision/primitives";
import { AnalysisProgress, StudyPicker, useSelectedStudy, useStudyAnalysis } from "@/components/medvision/study-picker";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/lib/hooks";
import type { Analysis, ImageDescription, Structure, Study } from "@/lib/types";
import { cn } from "@/lib/utils";

/** colours for structures without a mask colour of their own (detected cells) */
const PALETTE = ["#38bdf8", "#a78bfa", "#f472b6", "#facc15", "#34d399", "#fb923c"];

/**
 * Anatomical Structures: the study, the image, the structures this analysis could genuinely outline, and nothing
 * else. Every outline and badge comes from a stored localisation of the analysis (model segmentation, cell detection
 * or a stated image-processing outline); a structure that could not be outlined is never listed.
 */
function Workspace({ analysis, study }: { analysis: Analysis; study: Study }) {
  const { data: d, error } = useApi<ImageDescription>(`/analyses/${analysis.id}/description`);
  const [picked, setPicked] = useState<string[]>([]); // structure ids, most recently chosen last
  if (error) return <p className="text-sm text-st-rejected">{error}</p>;
  if (!d) return <Skeleton className="h-[680px] rounded-2xl" />;

  const locs = new Map(analysis.result!.localizations.map((l) => [l.id, l]));
  const color = (s: Structure, i: number) => (s.mask_value != null && locs.get(s.localization_id)?.colors?.[String(s.mask_value)]) || PALETTE[i % PALETTE.length];
  const byId = new Map(d.structures.map((s, i) => [s.id, { s, color: color(s, i) }]));
  const chosen = picked.map((id) => byId.get(id)!).filter(Boolean);
  const active = chosen.at(-1)?.s;
  const seriesId = active?.series_id ?? d.structures[0]?.series_id ?? study.series[0]?.id;
  const anatomy = new Set(d.anatomy_localization_ids);
  const layers = analysis.result!.localizations.filter((l) => l.series_id === seriesId && anatomy.has(l.id));
  const annotations: Annotation[] = chosen
    .filter(({ s }) => s.series_id === seriesId)
    .map(({ s, color }) => ({
      key: s.id,
      label: s.name,
      localizationId: s.localization_id,
      maskValue: s.mask_value,
      box: s.box,
      slices: s.slices,
      active: s.id === active?.id,
      color,
    }));
  const toggle = (id: string) => setPicked((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_360px]">
      <div className="min-w-0 xl:sticky xl:top-20 xl:self-start">
        {seriesId && (
          <ImageViewer
            key={seriesId}
            seriesId={seriesId}
            analysisId={analysis.id}
            layers={layers}
            defaultVisible={[]}
            annotations={annotations}
            anatomy
            title={chosen.length ? `${chosen.length} structure${chosen.length === 1 ? "" : "s"} highlighted` : study.title}
            height={680}
          />
        )}
      </div>
      <Card className="min-w-0 self-start">
        <CardHeader className="flex flex-row items-center justify-between gap-2">
          <CardTitle className="text-sm">Anatomical structures {d.structures.length > 0 && <span className="text-muted-foreground">({d.structures.length})</span>}</CardTitle>
          {d.structures.length > 1 && (
            <span className="flex gap-1">
              <Button size="xs" variant="ghost" onClick={() => setPicked(d.structures.map((s) => s.id))}>
                Select all
              </Button>
              <Button size="xs" variant="ghost" disabled={!picked.length} onClick={() => setPicked([])}>
                Clear
              </Button>
            </span>
          )}
        </CardHeader>
        <CardContent className="space-y-3">
          {d.structures.length ? (
            <>
              <ul className="max-h-[560px] space-y-1 overflow-y-auto pr-1" aria-label="Anatomical structures">
                {d.structures.map((s) => {
                  const on = picked.includes(s.id);
                  return (
                    <li key={s.id}>
                      <button
                        type="button"
                        aria-pressed={on}
                        onClick={() => toggle(s.id)}
                        className={cn(
                          "flex w-full items-center gap-2.5 rounded-lg border px-2.5 py-2 text-left text-sm transition-colors hover:bg-muted",
                          on ? "border-primary/60 bg-primary/10" : "border-border/70",
                        )}
                      >
                        <span
                          className="grid size-4 shrink-0 place-items-center rounded-full ring-2 ring-offset-1 ring-offset-card"
                          style={{ background: on ? byId.get(s.id)!.color : "transparent", ["--tw-ring-color" as string]: byId.get(s.id)!.color }}
                        >
                          {on && <Check className="size-2.5 text-slate-950" strokeWidth={3.5} />}
                        </span>
                        <span className="min-w-0 flex-1 truncate">{s.name}</span>
                        {s.slices && s.slices.length > 0 && (
                          <span className="shrink-0 font-mono text-[10.5px] text-muted-foreground">
                            {s.slices.length === 1 ? `slice ${s.slices[0] + 1}` : `slices ${s.slices[0] + 1}–${s.slices.at(-1)! + 1}`}
                          </span>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
              <p className="text-xs leading-relaxed text-muted-foreground">
                {active ? active.description || "Outlined on the image." : "Select one or more structures to outline them on the image."}
              </p>
            </>
          ) : (
            <p className="flex items-start gap-1.5 text-sm text-muted-foreground">
              <MapPinOff className="mt-0.5 size-4 shrink-0" /> {d.structures_note || "No anatomical structure could be outlined on this image."}
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function AnatomySection() {
  const [studyId, setStudyId] = useSelectedStudy();
  const state = useStudyAnalysis(studyId);
  const { data: study } = useApi<Study>(studyId ? `/studies/${studyId}` : null);
  return (
    <>
      <PageHeader
        icon={Bone}
        title="Anatomical Structures"
        description="The anatomical and cellular structures outlined on the selected image. Select structures to highlight them; each outline comes from the image's own segmentation or detection."
        actions={<StudyPicker value={studyId} onChange={setStudyId} className="w-full sm:w-[420px]" />}
      />
      {!studyId ? (
        <EmptyState icon={Bone} title="Select a study">
          Choose any study from the Image Library above to see its anatomical structures.
        </EmptyState>
      ) : state.analysis && study ? (
        <Workspace key={state.analysis.id} analysis={state.analysis} study={study} />
      ) : (
        <AnalysisProgress state={state} />
      )}
    </>
  );
}

export default function AnatomyPage() {
  return (
    <Suspense>
      <AnatomySection />
    </Suspense>
  );
}
