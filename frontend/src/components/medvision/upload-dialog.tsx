"use client";

import { CircleCheck, FileUp, LoaderCircle, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Textarea } from "@/components/ui/textarea";
import { uploadWithProgress } from "@/lib/api";
import { RADIOGRAPH_CODES, SPECIMEN_MODALITIES, SUPPORT_SCOPE, SUPPORTED } from "@/lib/modalities";
import type { Study } from "@/lib/types";
import { cn } from "@/lib/utils";
import { BodyPartPicker } from "./body-part-picker";
import { ModalityOptions, NativeSelect, SpecimenOptions } from "./native-select";
import { Notice } from "./primitives";

const ACCEPT = ".dcm,.dicom,.zip,.nii,.gz,.png,.jpg,.jpeg,.tif,.tiff,.bmp";

type Phase = { kind: "idle" } | { kind: "uploading"; pct: number } | { kind: "processing" } | { kind: "error"; message: string };

/**
 * Upload one study. The user stays where they are (Image Library, Dashboard): on success the dialog closes, the
 * caller refreshes its list and the new study is announced; nothing navigates away.
 */
export function UploadDialog({ onUploaded }: { onUploaded: (s: Study) => void }) {
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [drag, setDrag] = useState(false);
  const [modality, setModality] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const busy = phase.kind === "uploading" || phase.kind === "processing";
  const radiograph = RADIOGRAPH_CODES.has(modality);

  const total = files.reduce((s, f) => s + f.size, 0);

  function reset() {
    setFiles([]);
    setModality("");
    setPhase({ kind: "idle" });
  }

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!files.length) return toast.error("Choose at least one file");
    const form = new FormData(e.currentTarget);
    form.delete("files");
    files.forEach((f) => form.append("files", f, f.name));
    setPhase({ kind: "uploading", pct: 0 });
    try {
      const study = await uploadWithProgress<Study>("/studies", form, (pct) =>
        setPhase(pct < 100 ? { kind: "uploading", pct } : { kind: "processing" }),
      );
      toast.success(`${study.title} added to the Image Library`, {
        description: `${study.modality} · ${study.series.length} series · ready to analyse`,
      });
      study.warnings?.forEach((w) => toast.warning(w));
      onUploaded(study);
      setOpen(false);
      reset();
    } catch (err) {
      setPhase({ kind: "error", message: (err as Error).message });
      toast.error("Upload failed", { description: (err as Error).message });
    }
  }

  return (
    <Dialog open={open} onOpenChange={(o) => !busy && (setOpen(o), o || reset())}>
      <DialogTrigger render={<Button />}>
        <Upload /> Upload study
      </DialogTrigger>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>Upload medical images</DialogTitle>
          <DialogDescription>
            DICOM (single file, series or .zip), NIfTI (.nii/.nii.gz), PNG, JPEG, TIFF or BMP. DICOM headers are
            reduced to technical tags; images are encrypted at rest. Use anonymised data only.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              setFiles(Array.from(e.dataTransfer.files));
              setPhase({ kind: "idle" });
            }}
            onClick={() => input.current?.click()}
            className={cn(
              "flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed px-4 py-7 text-center transition-colors",
              drag ? "border-primary bg-primary/5" : "hover:bg-muted/50",
            )}
          >
            <FileUp className="size-6 text-muted-foreground" />
            <p className="text-sm font-medium">
              {files.length ? `${files.length} file(s) · ${(total / 1e6).toFixed(1)} MB` : "Drop files here or click to browse"}
            </p>
            <p className="max-w-sm truncate text-xs text-muted-foreground">
              {files.length ? files.map((f) => f.name).join(", ") : "Multiple DICOM slices of one series can be selected together"}
            </p>
            <input
              ref={input}
              name="files"
              type="file"
              multiple
              accept={ACCEPT}
              className="hidden"
              onChange={(e) => {
                setFiles(Array.from(e.target.files ?? []));
                setPhase({ kind: "idle" });
              }}
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5 sm:col-span-2">
              <Label htmlFor="title">Title</Label>
              <Input id="title" name="title" placeholder="e.g. Chest PA follow-up" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="modality">Modality</Label>
              <NativeSelect id="modality" name="modality" value={modality} onChange={(e) => setModality(e.target.value)}>
                <option value="">From DICOM tag (auto)</option>
                <ModalityOptions markUnsupported />
              </NativeSelect>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="body_part">Body part</Label>
              <BodyPartPicker key={modality} id="body_part" name="body_part" modality={modality} value={modality === "CXR" ? "Chest" : ""} />
            </div>
            {SPECIMEN_MODALITIES.has(modality) && (
              <div className="space-y-1.5 sm:col-span-2">
                <Label htmlFor="specimen">Specimen / sample type</Label>
                <NativeSelect id="specimen" name="specimen" defaultValue="">
                  <SpecimenOptions />
                </NativeSelect>
                <p className="text-xs text-muted-foreground">
                  Cells and specimens are not body parts: this selects the analysis (e.g. blood film cell typing, malaria
                  parasite detection, breast or lung tissue).
                </p>
              </div>
            )}
            <div className="space-y-1.5">
              <Label htmlFor="patient_ref">Pseudonymous patient ref</Label>
              <Input id="patient_ref" name="patient_ref" maxLength={64} placeholder="e.g. P-0042 (no names)" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="acquired_on">Acquisition label / date</Label>
              <Input id="acquired_on" name="acquired_on" maxLength={32} placeholder="e.g. 2025-03 baseline" />
            </div>
            {(modality === "MR" || files.some((f) => /\.nii/i.test(f.name))) && (
              <div className="space-y-1.5 sm:col-span-2">
                <Label htmlFor="channel_labels">Sequence labels (comma-separated, in channel/file order)</Label>
                <Input id="channel_labels" name="channel_labels" placeholder="e.g. FLAIR, T1, T1c, T2" />
                <p className="text-xs text-muted-foreground">
                  Single images and slices are analysed directly. With four co-registered sequences (T1c, T1, T2, FLAIR)
                  the tumour is also segmented in 3D.
                </p>
              </div>
            )}
            <div className="space-y-1.5 sm:col-span-2">
              <Label htmlFor="notes">Notes</Label>
              <Textarea id="notes" name="notes" className="min-h-16" placeholder="Clinical context (no identifiers)" />
            </div>
          </div>
          {radiograph && (
            <Notice tone="info">
              Chest radiographs are analysed by MedVision&apos;s validated chest models. Radiographs of other body regions
              are stored, viewed and described anatomically; no diagnostic findings are reported for them.
            </Notice>
          )}
          {modality && !radiograph && SUPPORTED.has(modality) && SUPPORT_SCOPE[modality] && (
            <Notice tone="info">Disease analysis covers: {SUPPORT_SCOPE[modality]}</Notice>
          )}
          {modality && !radiograph && !SUPPORTED.has(modality) && (
            <Notice tone="warn">
              No disease-detection model covers this type of image. It is stored, viewed and described in every section,
              but no diagnostic findings are reported.
            </Notice>
          )}
          {phase.kind === "uploading" && (
            <div className="space-y-1" aria-live="polite">
              <Progress value={phase.pct} />
              <p className="text-xs text-muted-foreground">Uploading {phase.pct}%</p>
            </div>
          )}
          {phase.kind === "processing" && (
            <p className="flex items-center gap-2 rounded-lg border border-primary/25 bg-primary/5 px-3 py-2 text-xs" aria-live="polite">
              <LoaderCircle className="size-3.5 animate-spin text-primary" />
              Upload complete. Decoding, de-identifying and encrypting the images…
            </p>
          )}
          {phase.kind === "error" && (
            <Notice tone="danger" title="The study was not added">
              {phase.message}
            </Notice>
          )}
          <DialogFooter>
            <Button type="submit" disabled={busy || !files.length}>
              {busy ? <LoaderCircle className="animate-spin" /> : <CircleCheck />}
              {phase.kind === "uploading" ? "Uploading…" : phase.kind === "processing" ? "Processing…" : "Upload"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
