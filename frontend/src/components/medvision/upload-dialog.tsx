"use client";

import { FileUp, Upload } from "lucide-react";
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
import { MODALITIES, SUPPORTED } from "@/lib/modalities";
import type { Study } from "@/lib/types";
import { cn } from "@/lib/utils";
import { NativeSelect } from "./native-select";
import { Notice } from "./primitives";

const ACCEPT = ".dcm,.dicom,.zip,.nii,.gz,.png,.jpg,.jpeg,.tif,.tiff,.bmp";

export function UploadDialog({ onUploaded }: { onUploaded: (s: Study) => void }) {
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [progress, setProgress] = useState<number | null>(null);
  const [drag, setDrag] = useState(false);
  const [modality, setModality] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const total = files.reduce((s, f) => s + f.size, 0);

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!files.length) return toast.error("Choose at least one file");
    const form = new FormData(e.currentTarget);
    form.delete("files");
    files.forEach((f) => form.append("files", f, f.name));
    setProgress(0);
    try {
      const study = await uploadWithProgress<Study>("/studies", form, setProgress);
      toast.success(`Uploaded ${study.title} (${study.modality}, ${study.series.length} series)`);
      study.warnings?.forEach((w) => toast.warning(w));
      onUploaded(study);
      setOpen(false);
      setFiles([]);
    } catch (err) {
      toast.error((err as Error).message);
    } finally {
      setProgress(null);
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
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
              onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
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
                {MODALITIES.map((m) => (
                  <option key={m.code} value={m.code}>
                    {m.code} — {m.name}
                    {SUPPORTED.has(m.code) ? "" : " (viewing only)"}
                  </option>
                ))}
              </NativeSelect>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="body_part">Body part</Label>
              <Input id="body_part" name="body_part" placeholder="e.g. CHEST" />
            </div>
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
          {modality && !SUPPORTED.has(modality) && (
            <Notice tone="warn">
              No disease-detection model covers this type of image. It is stored, viewed and described in every section,
              but no diagnostic findings are reported.
            </Notice>
          )}
          {progress !== null && (
            <div className="space-y-1">
              <Progress value={progress} />
              <p className="text-xs text-muted-foreground">
                {progress < 100 ? `Uploading ${progress}%` : "Decoding, de-identifying and encrypting…"}
              </p>
            </div>
          )}
          <DialogFooter>
            <Button type="submit" disabled={progress !== null || !files.length}>
              {progress !== null ? "Processing…" : "Upload"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
