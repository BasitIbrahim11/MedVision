"use client";

import {
  ArrowUpRight,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  LoaderCircle,
  MessageSquarePlus,
  Send,
  Trash,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { usePreferredDetail } from "./providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { AgentStep, Conversation, Detail, Message } from "@/lib/types";
import { cn } from "@/lib/utils";
import { GroundedText } from "./grounded-text";
import { DetailToggle, Notice } from "./primitives";

const STEP_ICON = {
  running: <LoaderCircle className="size-3.5 animate-spin text-primary" />,
  done: <CircleCheck className="size-3.5 text-st-confirmed" />,
  failed: <CircleAlert className="size-3.5 text-st-urgent" />,
  needs_input: <CircleDashed className="size-3.5 text-st-suspected" />,
};

function Steps({ steps, live }: { steps: AgentStep[]; live: boolean }) {
  const [open, setOpen] = useState(false);
  if (!steps.length) return null;
  const total = Math.max(...steps.map((s) => s.done_s ?? s.start_s ?? 0));
  if (!live && !open)
    return (
      <button type="button" className="text-[11px] text-muted-foreground hover:text-foreground" onClick={() => setOpen(true)}>
        Worked through {steps.length} steps{total ? ` in ${total.toFixed(1)} s` : ""} · show
      </button>
    );
  return (
    <ol className="space-y-1" aria-live="polite">
      {steps.map((s) => (
        <li key={s.key} className="flex items-start gap-2 text-xs">
          <span className="mt-0.5">{STEP_ICON[s.status]}</span>
          <span className="min-w-0">
            <span className={cn(s.status === "running" ? "text-foreground" : "text-muted-foreground")}>{s.label}</span>
            {s.detail && <span className="block text-[11px] text-muted-foreground/80">{s.detail}</span>}
          </span>
          {s.done_s != null && s.start_s != null && (
            <span className="ml-auto font-mono text-[10px] text-muted-foreground">{(s.done_s - s.start_s).toFixed(1)} s</span>
          )}
        </li>
      ))}
      {!live && (
        <li>
          <button type="button" className="text-[11px] text-muted-foreground hover:text-foreground" onClick={() => setOpen(false)}>
            hide steps
          </button>
        </li>
      )}
    </ol>
  );
}

function AssistantMessage({ m, onChoose }: { m: Message; onChoose: (studyId: string, title: string) => void }) {
  const p = m.payload;
  const live = m.status === "queued" || m.status === "running";
  if (m.status === "failed")
    return (
      <div className="space-y-2">
        <Steps steps={p.steps ?? []} live={false} />
        <Notice tone="danger">{m.content}</Notice>
      </div>
    );
  return (
    <div className="space-y-3 rounded-xl border bg-card px-4 py-3">
      <Steps steps={p.steps ?? []} live={live} />
      {live && !m.content && (p.steps ?? []).length === 0 && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin text-primary" /> Starting…
        </p>
      )}
      {live && m.content && (
        <p className="text-sm leading-relaxed whitespace-pre-wrap">
          {m.content}
          <span className="ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 animate-pulse bg-primary/70" />
        </p>
      )}
      {!live && (
        <>
          {(p.warnings ?? []).map((w) => (
            <p key={w} className="text-[11px] text-st-suspected">
              ⚠ {w}
            </p>
          ))}
          <GroundedText text={m.content} evidence={p.evidence ?? []} verification={p.verification} />
          {(p.choices ?? []).length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {p.choices!.map((c) => (
                <Button key={c.study_id} size="sm" variant="outline" onClick={() => onChoose(c.study_id, c.title)}>
                  Compare with “{c.title}” ({c.date})
                </Button>
              ))}
            </div>
          )}
          {(p.artifacts ?? []).length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {p.artifacts!.map((a) => (
                <Button key={a.id} size="sm" render={<Link href={a.url} />}>
                  Open {a.title} <ArrowUpRight />
                </Button>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

export function ChatWorkspace({
  kind,
  studyId,
  suggestions,
  header,
}: {
  kind: "assistant" | "knowledge";
  studyId?: string;
  suggestions: string[];
  header?: React.ReactNode;
}) {
  const listPath = `/conversations?kind=${kind}${studyId ? `&study_id=${studyId}` : ""}`;
  const { data: conversations, reload: reloadList } = useApi<Conversation[]>(listPath);
  const [convId, setConvId] = useState<string | null>(null);
  const [conv, setConv] = useState<Conversation | null>(null);
  const [question, setQuestion] = useState("");
  const preferred = usePreferredDetail();
  const [chosen, setDetail] = useState<Detail | null>(null);
  const detail = chosen ?? preferred;
  const [busy, setBusy] = useState(false);
  const [pollNonce, setPollNonce] = useState(0);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!convId) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        const c = await api<Conversation>(`/conversations/${convId}`);
        if (stop) return;
        setConv(c);
        const pending = c.messages.some((m) => m.status === "queued" || m.status === "running");
        if (pending) timer = setTimeout(load, 600); // streamed text and steps arrive in place
      } catch {
        /* handled by api() */
      }
    };
    void load();
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
    };
  }, [convId, pollNonce]);

  const lastLen = conv?.messages.at(-1)?.content.length ?? 0;
  // Block body on purpose: Element.scrollIntoView() returns a Promise in current Chromium; an expression-bodied
  // effect would hand it to React as a "cleanup" function and crash the page on the next re-render.
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [conv?.messages.length, lastLen]);

  async function ask(q: string, compareWith?: string) {
    if (!q.trim()) return;
    setBusy(true);
    try {
      const c = await api<Conversation>(kind === "assistant" ? "/ask" : "/knowledge/ask", {
        method: "POST",
        json: { question: q, detail, conversation_id: convId, study_id: studyId ?? null, compare_with: compareWith ?? null },
      });
      setQuestion("");
      setConv(c);
      if (c.id !== convId) {
        setConvId(c.id);
        reloadList();
      } else {
        setPollNonce((n) => n + 1);
      }
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: string) {
    await api(`/conversations/${id}`, { method: "DELETE" });
    if (id === convId) {
      setConvId(null);
      setConv(null);
    }
    reloadList();
  }

  const pending = conv?.messages.some((m) => m.status === "queued" || m.status === "running");

  return (
    <div className="grid gap-4 lg:grid-cols-[230px_minmax(0,1fr)]">
      <Card className="self-start">
        <CardHeader className="flex-row items-center justify-between">
          <CardTitle className="text-sm">Conversations</CardTitle>
          <Button
            size="icon-sm"
            variant="ghost"
            aria-label="New conversation"
            onClick={() => {
              setConvId(null);
              setConv(null);
            }}
          >
            <MessageSquarePlus />
          </Button>
        </CardHeader>
        <CardContent className="space-y-0.5">
          {!conversations?.length && <p className="text-xs text-muted-foreground">No conversations yet.</p>}
          {conversations?.map((c) => (
            <div
              key={c.id}
              className={cn(
                "group flex items-center gap-1 rounded-md px-2 py-1.5 text-xs hover:bg-muted",
                c.id === convId && "bg-muted font-medium",
              )}
            >
              <button type="button" className="min-w-0 flex-1 truncate text-left" onClick={() => setConvId(c.id)}>
                {c.title}
              </button>
              <button
                type="button"
                aria-label="Delete conversation"
                className="opacity-0 group-hover:opacity-100 focus:opacity-100"
                onClick={() => void remove(c.id)}
              >
                <Trash className="size-3.5 text-muted-foreground" />
              </button>
            </div>
          ))}
        </CardContent>
      </Card>

      <div className="flex min-w-0 flex-col gap-3">
        {header}
        <div className="min-h-[320px] space-y-3">
          {!conv && (
            <div className="rounded-xl border border-dashed p-5">
              <p className="mb-3 text-sm font-medium">Try asking</p>
              <div className="flex flex-wrap gap-2">
                {suggestions.map((s) => (
                  <Button key={s} size="sm" variant="outline" className="h-auto py-1.5 whitespace-normal" onClick={() => void ask(s)}>
                    {s}
                  </Button>
                ))}
              </div>
            </div>
          )}
          {conv?.messages.map((m) =>
            m.role === "user" ? (
              <div key={m.id} className="ml-auto max-w-[85%] rounded-xl bg-primary px-4 py-2.5 text-sm text-primary-foreground">
                {m.content}
              </div>
            ) : (
              <AssistantMessage key={m.id} m={m} onChoose={(sid, title) => void ask(`Compare with “${title}”`, sid)} />
            ),
          )}
          <div ref={bottom} />
        </div>
        <Card className="sticky bottom-3">
          <CardContent className="space-y-2">
            <Textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={conv ? "Ask a follow-up…" : kind === "assistant" ? "Ask about the image, or ask for a report, a comparison or treatment options…" : "Ask a medical question…"}
              aria-label="Your question"
              className="min-h-20"
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void ask(question);
                }
              }}
            />
            <div className="flex flex-wrap items-center gap-3">
              <DetailToggle value={detail} onChange={setDetail} />
              <Button className="ml-auto" disabled={busy || pending || !question.trim()} onClick={() => void ask(question)}>
                <Send /> Ask
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

    </div>
  );
}
