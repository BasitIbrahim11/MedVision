"use client";

import { Combobox } from "@base-ui/react/combobox";
import { Check, ChevronDown } from "lucide-react";
import { useState } from "react";
import { Input } from "@/components/ui/input";
import { bodyPartOptions, OTHER_BODY_PART } from "@/lib/modalities";
import { cn } from "@/lib/utils";

/**
 * Searchable body-part dropdown (modality-specific regions first) with "Other" for uncommon regions. Values outside
 * the list (studies uploaded before this field existed) open as "Other" with the stored text, so nothing is lost.
 * Submits as a plain form field `name` and/or reports the value through `onChange`.
 */
export function BodyPartPicker({
  id,
  name,
  modality,
  value,
  onChange,
}: {
  id?: string;
  name?: string;
  modality: string;
  value?: string;
  onChange?: (v: string) => void;
}) {
  const options = bodyPartOptions(modality);
  const initial = value ?? "";
  const known = !initial || options.includes(initial);
  const [choice, setChoice] = useState<string | null>(known ? initial || null : OTHER_BODY_PART);
  const [other, setOther] = useState(known ? "" : initial);
  const final = choice === OTHER_BODY_PART ? other.trim() : (choice ?? "");

  function pick(v: string | null) {
    setChoice(v);
    onChange?.(v === OTHER_BODY_PART ? other.trim() : (v ?? ""));
  }

  return (
    <div className="space-y-2">
      <Combobox.Root items={options} value={choice} onValueChange={(v) => pick((v as string | null) ?? null)}>
        <div className="relative">
          <Combobox.Input
            id={id}
            placeholder="Search or choose a body part…"
            className="h-9 w-full rounded-lg border border-input bg-background/40 pr-8 pl-2.5 text-sm outline-none transition-colors hover:border-primary/35 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/40 dark:bg-input/20"
          />
          <Combobox.Trigger aria-label="Show body parts" className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground">
            <ChevronDown className="size-4" />
          </Combobox.Trigger>
        </div>
        <Combobox.Portal>
          <Combobox.Positioner sideOffset={4} className="z-50">
            <Combobox.Popup className="max-h-72 w-(--anchor-width) overflow-auto rounded-lg border border-border bg-popover p-1 text-sm shadow-lg">
              <Combobox.Empty className="px-2 py-1.5 text-muted-foreground empty:hidden">No body part matches.</Combobox.Empty>
              <Combobox.List>
                {(item: string) => (
                  <Combobox.Item
                    key={item}
                    value={item}
                    className={cn(
                      "flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 outline-none data-highlighted:bg-accent data-highlighted:text-accent-foreground",
                      item === OTHER_BODY_PART && "border-t border-border/60",
                    )}
                  >
                    <Combobox.ItemIndicator className="w-4">
                      <Check className="size-3.5" />
                    </Combobox.ItemIndicator>
                    {item === OTHER_BODY_PART ? "Other (specify)" : item}
                  </Combobox.Item>
                )}
              </Combobox.List>
            </Combobox.Popup>
          </Combobox.Positioner>
        </Combobox.Portal>
      </Combobox.Root>
      {choice === OTHER_BODY_PART && (
        <Input
          aria-label="Other body part"
          placeholder="Specify the body part"
          maxLength={64}
          required
          value={other}
          onChange={(e) => {
            setOther(e.target.value);
            onChange?.(e.target.value.trim());
          }}
        />
      )}
      {name && <input type="hidden" name={name} value={final} />}
    </div>
  );
}
