"use client";

import { RotateCcwClock, Trash } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";
import { NativeSelect } from "@/components/medvision/native-select";
import { fmtDate, JobStatus, ModalityBadge, PageHeader, Pill } from "@/components/medvision/primitives";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { AnalysisSummary, Comparison, Conversation, Report, TreatmentBrief } from "@/lib/types";

function useDelete(reload: () => void) {
  return async (path: string, what: string) => {
    if (!confirm(`Delete this ${what}? This cannot be undone.`)) return;
    try {
      await api(path, { method: "DELETE" });
      toast.success(`${what} deleted`);
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  };
}

function Analyses() {
  const [status, setStatus] = useState("");
  const { data, reload } = useApi<AnalysisSummary[]>(`/analyses?limit=500${status ? `&status=${status}` : ""}`);
  const del = useDelete(reload);
  return (
    <div className="space-y-3">
      <NativeSelect value={status} onChange={(e) => setStatus(e.target.value)} className="w-48">
        <option value="">All statuses</option>
        <option value="completed">Completed</option>
        <option value="failed">Failed</option>
        <option value="running">Running</option>
        <option value="queued">Queued</option>
      </NativeSelect>
      <div className="overflow-x-auto rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Study</TableHead>
              <TableHead>Modality</TableHead>
              <TableHead>Result</TableHead>
              <TableHead>Started</TableHead>
              <TableHead className="text-right">Runtime</TableHead>
              <TableHead>Status</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {data?.map((a) => (
              <TableRow key={a.id}>
                <TableCell>
                  <Link href={`/analysis/${a.id}`} className="font-medium hover:text-primary">
                    {a.study_title}
                  </Link>
                </TableCell>
                <TableCell>
                  <ModalityBadge code={a.modality} />
                </TableCell>
                <TableCell>
                  <div className="flex gap-1">
                    {a.supported === false && <Pill className="text-muted-foreground">unsupported</Pill>}
                    {a.n_urgent > 0 && <Pill className="text-st-urgent">{a.n_urgent} urgent</Pill>}
                    {a.supported && <Pill className="text-muted-foreground">{a.n_suspected} positive</Pill>}
                  </div>
                </TableCell>
                <TableCell className="text-xs">{fmtDate(a.created_at)}</TableCell>
                <TableCell className="text-right font-mono text-xs">
                  {a.runtime_ms ? `${(a.runtime_ms / 1000).toFixed(1)} s` : "—"}
                </TableCell>
                <TableCell>
                  <JobStatus status={a.status} />
                </TableCell>
                <TableCell>
                  <Button size="icon-sm" variant="ghost" aria-label="Delete" onClick={() => void del(`/analyses/${a.id}`, "analysis")}>
                    <Trash />
                  </Button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}

function SimpleList<T extends { id: string; created_at: string; status?: string }>({
  path,
  href,
  label,
  what,
}: {
  path: string;
  href: (t: T) => string;
  label: (t: T) => React.ReactNode;
  what: string;
}) {
  const { data, reload } = useApi<T[]>(path);
  const del = useDelete(reload);
  if (!data?.length) return <p className="text-sm text-muted-foreground">Nothing here yet.</p>;
  return (
    <div className="divide-y rounded-lg border">
      {data.map((t) => (
        <div key={t.id} className="flex items-center gap-3 px-3 py-2 text-sm">
          <Link href={href(t)} className="min-w-0 flex-1 truncate hover:text-primary">
            {label(t)}
          </Link>
          <span className="hidden text-xs text-muted-foreground sm:block">{fmtDate(t.created_at)}</span>
          {t.status && <JobStatus status={t.status} />}
          <Button size="icon-sm" variant="ghost" aria-label="Delete" onClick={() => void del(`${path.split("?")[0]}/${t.id}`, what)}>
            <Trash />
          </Button>
        </div>
      ))}
    </div>
  );
}

export default function HistoryPage() {
  return (
    <>
      <PageHeader
        icon={RotateCcwClock}
        title="Analysis History"
        description="Every analysis, report, comparison, treatment brief and conversation you created. Deletions are audit-logged."
      />
      <Card>
        <CardContent>
          <Tabs defaultValue="analyses">
            <TabsList>
              <TabsTrigger value="analyses">Analyses</TabsTrigger>
              <TabsTrigger value="reports">Reports</TabsTrigger>
              <TabsTrigger value="comparisons">Comparisons</TabsTrigger>
              <TabsTrigger value="briefs">Management</TabsTrigger>
              <TabsTrigger value="conversations">Conversations</TabsTrigger>
            </TabsList>
            <TabsContent value="analyses" className="pt-3">
              <Analyses />
            </TabsContent>
            <TabsContent value="reports" className="pt-3">
              <SimpleList<Report>
                path="/reports"
                what="report"
                href={(r) => `/reports/${r.id}`}
                label={(r) => (
                  <>
                    {r.content.title ?? "Report"} <span className="text-xs text-muted-foreground capitalize">· {r.detail}</span>
                  </>
                )}
              />
            </TabsContent>
            <TabsContent value="comparisons" className="pt-3">
              <SimpleList<Comparison>
                path="/comparisons"
                what="comparison"
                href={(c) => `/comparative-analysis/${c.id}`}
                label={(c) => (c.result.analyses ?? []).map((a) => a.title).join(" → ") || `${c.analysis_ids.length} studies`}
              />
            </TabsContent>
            <TabsContent value="briefs" className="pt-3">
              <SimpleList<TreatmentBrief>
                path="/treatment"
                what="brief"
                href={(b) => `/treatment/${b.id}`}
                label={(b) => b.condition}
              />
            </TabsContent>
            <TabsContent value="conversations" className="pt-3">
              <SimpleList<Conversation>
                path="/conversations"
                what="conversation"
                href={(c) => (c.kind === "image_qa" ? `/ask?analysis=${c.analysis_id}` : "/knowledge")}
                label={(c) => (
                  <>
                    {c.title} <span className="text-xs text-muted-foreground">· {c.kind === "image_qa" ? "image Q&A" : "knowledge"}</span>
                  </>
                )}
              />
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>
    </>
  );
}
