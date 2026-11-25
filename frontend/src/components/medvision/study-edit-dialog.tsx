"use client";

import { Pencil } from "lucide-react";
import { useState } from "react";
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
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import { SPECIMEN_MODALITIES, SPECIMENS } from "@/lib/modalities";
import type { Study } from "@/lib/types";
import { BodyPartPicker } from "./body-part-picker";
import { ModalityOptions, NativeSelect, SpecimenOptions } from "./native-select";
import { Notice } from "./primitives";

type Form = Pick<Study, "title" | "notes" | "modality" | "body_part" | "specimen" | "patient_ref" | "acquired_on">;

const SPECIMENS_SET = new Set(SPECIMENS);

function initial(s: Study): Form {
  return {
    title: s.title,
    notes: s.notes ?? "",
    modality: s.modality,
    body_part: s.body_part ?? "",
    specimen: s.specimen ?? "",
    patient_ref: s.patient_ref ?? "",
    acquired_on: s.acquired_on ?? "",
  };
}

/**
 * Edit the user-entered details of a study. Only these fields are sent; the image files, their DICOM metadata and
 * existing analyses are never changed (a corrected modality makes the study be re-analysed on next use).
 */
export function StudyEditDialog({ study, onSaved }: { study: Study; onSaved: (s: Study) => void }) {
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState<Form>(() => initial(study));
  const [saving, setSaving] = useState(false);
  const set = (k: keyof Form) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>) => {
    const value = e.target.value; // read during the event, not later inside the updater
    setForm((f) => ({ ...f, [k]: value }));
  };
  const titleError = !form.title.trim() ? "A title is required." : form.title.length > 255 ? "At most 255 characters." : "";
  const changed = (Object.keys(form) as (keyof Form)[]).filter((k) => form[k] !== initial(study)[k]);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (titleError || !changed.length) return;
    setSaving(true);
    try {
      const body = Object.fromEntries(changed.map((k) => [k, k === "title" ? form.title.trim() : form[k]]));
      const updated = await api<Study>(`/studies/${study.id}`, { method: "PATCH", json: body });
      toast.success("Study details saved");
      onSaved(updated);
      setOpen(false);
    } catch (err) {
      toast.error((err as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (o) setForm(initial(study)); // always start from the saved values; Cancel discards edits
      }}
    >
      <DialogTrigger
        render={
          <Button size="icon-sm" variant="ghost" aria-label="Edit study details" title="Edit study details" />
        }
      >
        <Pencil />
      </DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Edit study details</DialogTitle>
          <DialogDescription>
            Update the information entered for this study. The images and their original metadata are not changed.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={save} className="space-y-3" noValidate>
          <div className="space-y-1.5">
            <Label htmlFor="edit-title">Title</Label>
            <Input id="edit-title" value={form.title} onChange={set("title")} maxLength={255} aria-invalid={!!titleError} />
            {titleError && <p className="text-xs text-st-rejected">{titleError}</p>}
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="edit-modality">Modality</Label>
              <NativeSelect id="edit-modality" value={form.modality} onChange={set("modality")}>
                <ModalityOptions />
              </NativeSelect>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="edit-body">Body part</Label>
              <BodyPartPicker
                key={form.modality}
                id="edit-body"
                modality={form.modality}
                value={form.body_part}
                onChange={(v) => setForm((f) => ({ ...f, body_part: v }))}
              />
            </div>
            {SPECIMEN_MODALITIES.has(form.modality) && (
              <div className="space-y-1.5 sm:col-span-2">
                <Label htmlFor="edit-specimen">Specimen / sample type</Label>
                <NativeSelect id="edit-specimen" value={form.specimen} onChange={set("specimen")}>
                  <SpecimenOptions />
                  {form.specimen && !SPECIMENS_SET.has(form.specimen) && <option value={form.specimen}>{form.specimen}</option>}
                </NativeSelect>
              </div>
            )}
            <div className="space-y-1.5">
              <Label htmlFor="edit-ref">Patient reference</Label>
              <Input id="edit-ref" value={form.patient_ref} onChange={set("patient_ref")} maxLength={64} placeholder="No identifiers" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="edit-date">Acquired</Label>
              <Input id="edit-date" value={form.acquired_on} onChange={set("acquired_on")} maxLength={32} placeholder="e.g. 2025-03 baseline" />
            </div>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="edit-notes">Description</Label>
            <Textarea id="edit-notes" value={form.notes} onChange={set("notes")} maxLength={4000} className="min-h-20" placeholder="Clinical context (no identifiers)" />
          </div>
          {form.modality !== study.modality && (
            <Notice tone="info">
              Changing the modality makes MedVision analyse this study again for the new image type the next time it is
              opened. Earlier results are kept in Analysis History.
            </Notice>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={saving || !!titleError || !changed.length}>
              {saving ? "Saving…" : "Save changes"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
