"use client";

import { ExternalLink } from "lucide-react";
import { Fragment } from "react";
import { cn } from "@/lib/utils";
import type { EvidenceItem, Verification } from "@/lib/types";

/**
 * Read-only generated text with unobtrusive source citations.
 *
 * Literature / guideline / drug-label citations become small superscript numbers that refer to a short source list
 * below the text. Image-analysis citations (IMG-n) are not shown: those statements describe the selected image
 * itself. Sentence-level verification is summarised in one quiet note instead of decorating the text (the earlier
 * wavy underlines looked like spelling errors).
 */

const CITE_TOKEN =
  /(\[(?:IMG|LIT|GDL|VLM|FDA)-\d+(?:\s*[,;]\s*(?:IMG|LIT|GDL|VLM|FDA)-\d+)*\]|\*\*[^*]+\*\*|(?<![\w*])\*[^*\s][^*\n]*?\*(?![\w*])|(?<![\w])_[^_\n]+_(?![\w]))/g;
const CITE_ALL = /\[((?:IMG|LIT|GDL|VLM|FDA)-\d+(?:\s*[,;]\s*(?:IMG|LIT|GDL|VLM|FDA)-\d+)*)\]/g;
const SOURCE_KINDS = new Set(["literature", "guideline"]);

function citedSources(text: string, evidence: Map<string, EvidenceItem>): string[] {
  const order: string[] = [];
  for (const m of text.matchAll(CITE_ALL)) {
    for (const id of m[1].split(/\s*[,;]\s*/)) {
      const ev = evidence.get(id);
      if (ev && (SOURCE_KINDS.has(ev.kind) || id.startsWith("FDA")) && !order.includes(id)) order.push(id);
    }
  }
  return order;
}

function inline(text: string, numbers: Map<string, number>, keyBase: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  text.split(CITE_TOKEN).forEach((tok, i) => {
    const key = `${keyBase}-${i}`;
    if (!tok) return;
    const cite = tok.match(/^\[(.+)\]$/);
    if (cite && /^(IMG|LIT|GDL|VLM|FDA)-/.test(cite[1])) {
      const nums = [...new Set(cite[1].split(/\s*[,;]\s*/).map((id) => numbers.get(id)).filter((n): n is number => !!n))];
      if (nums.length)
        out.push(
          <sup key={key} className="ml-0.5 text-[10px] font-medium text-primary">
            {nums.sort((a, b) => a - b).join(",")}
          </sup>,
        );
    } else if (tok.startsWith("**") && tok.endsWith("**")) {
      out.push(<strong key={key}>{tok.slice(2, -2)}</strong>);
    } else if ((tok.startsWith("_") && tok.endsWith("_")) || (tok.startsWith("*") && tok.endsWith("*") && !tok.startsWith("**"))) {
      if (tok.length <= 2) {
        out.push(<Fragment key={key}>{tok}</Fragment>);
        return;
      }
      out.push(<em key={key}>{tok.slice(1, -1)}</em>);
    } else {
      out.push(<Fragment key={key}>{tok.replace(/\s+([.,;:])/g, "$1")}</Fragment>);
    }
  });
  return out;
}

export function GroundedText({
  text,
  evidence = [],
  verification,
  className,
  showSources = true,
}: {
  text: string;
  evidence?: EvidenceItem[];
  verification?: Verification | null;
  className?: string;
  showSources?: boolean;
}) {
  const byId = new Map(evidence.map((e) => [e.id, e]));
  const sources = citedSources(text, byId);
  const numbers = new Map(sources.map((id, i) => [id, i + 1]));
  const blocks: React.ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = (k: string) => {
    if (!list) return;
    const Tag = list.ordered ? "ol" : "ul";
    blocks.push(
      <Tag key={k}>
        {list.items.map((it, i) => (
          <li key={i}>{inline(it, numbers, `${k}-${i}`)}</li>
        ))}
      </Tag>,
    );
    list = null;
  };
  text.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    const bullet = line.match(/^([-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      const ordered = /\d/.test(bullet[1]);
      if (list && list.ordered !== ordered) flush(`l${i}`);
      list = list ?? { ordered, items: [] };
      list.items.push(bullet[2]);
      return;
    }
    flush(`l${i}`);
    if (!line) return;
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      blocks.push(h[1].length <= 2 ? <h2 key={i}>{h[2].replace(/\*\*/g, "")}</h2> : <h3 key={i}>{h[2]}</h3>);
      return;
    }
    blocks.push(<p key={i}>{inline(line, numbers, `p${i}`)}</p>);
  });
  flush("end");
  const unmatched = (verification?.unsupported ?? 0) + (verification?.weak ?? 0);
  return (
    <div className={cn("space-y-3", className)}>
      <div className="prose-mv text-sm text-foreground/90" spellCheck={false}>
        {blocks}
      </div>
      {showSources && sources.length > 0 && (
        <ol className="space-y-0.5 border-t pt-2 text-[11px] text-muted-foreground">
          {sources.map((id, i) => {
            const ev = byId.get(id)!;
            const meta = [ev.source, ev.published?.slice(0, 4)].filter(Boolean).join(", ");
            return (
              <li key={id} className="flex gap-1.5">
                <span className="font-medium text-primary">{i + 1}.</span>
                {ev.url ? (
                  <a href={ev.url} target="_blank" rel="noreferrer" className="hover:text-foreground">
                    {ev.title}
                    {meta && ` (${meta})`}
                    <ExternalLink className="ml-1 inline size-3 -translate-y-px" />
                  </a>
                ) : (
                  <span>
                    {ev.title}
                    {meta && ` (${meta})`}
                  </span>
                )}
              </li>
            );
          })}
        </ol>
      )}
      {showSources && unmatched > 0 && (
        <p className="text-[11px] text-muted-foreground">
          {unmatched === 1 ? "One statement is" : `${unmatched} statements are`} general medical knowledge not matched to a
          specific cited source.
        </p>
      )}
    </div>
  );
}
