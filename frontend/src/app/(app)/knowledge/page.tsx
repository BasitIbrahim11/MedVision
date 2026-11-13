"use client";

import { BookOpenText, DatabaseZap, Search } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { ChatWorkspace } from "@/components/medvision/chat";
import { EvidenceViewer } from "@/components/medvision/evidence-viewer";
import { PageHeader, Pill } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { EvidenceItem } from "@/lib/types";

const SUGGESTIONS = [
  "What is the recommended management of primary spontaneous pneumothorax?",
  "How is community-acquired pneumonia diagnosed in adults?",
  "What are the risk factors for lung cancer and who should be screened?",
  "What does breast density mean for mammography screening?",
  "What is the pathophysiology of glioblastoma?",
];

function KnowledgeBase() {
  const { user } = useAuth();
  const { data: stats, reload } = useApi<{ source: string; evidence_type: string; documents: number; chunks: number }[]>(
    "/knowledge/stats",
  );
  const [q, setQ] = useState("");
  const [live, setLive] = useState(false);
  const [result, setResult] = useState<{ evidence: EvidenceItem[]; pubmed_query: string; top_score: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [ingestQ, setIngestQ] = useState("");

  async function search() {
    setBusy(true);
    try {
      setResult(await api(`/knowledge/search?q=${encodeURIComponent(q)}&live=${live}`));
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function ingest() {
    try {
      await api("/knowledge/ingest/pubmed", { method: "POST", json: { query: ingestQ, max_results: 30 } });
      toast.success("PubMed ingestion queued; refresh statistics in a minute.");
      setIngestQ("");
      setTimeout(reload, 15000);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[360px_1fr]">
      <div className="space-y-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Indexed evidence</CardTitle>
            <CardDescription>Vector index (bge-small) of authoritative sources. PubMed is also searched live per question.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-1.5 text-xs">
            {stats?.map((s) => (
              <div key={s.source + s.evidence_type} className="flex justify-between">
                <span className="capitalize">
                  {s.source} · {s.evidence_type}
                </span>
                <span className="tabular-nums">
                  {s.documents} docs / {s.chunks} passages
                </span>
              </div>
            ))}
          </CardContent>
        </Card>
        {user && user.role !== "researcher" && (
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Add PubMed literature</CardTitle>
              <CardDescription>Indexes guidelines, systematic reviews and recent articles for a topic.</CardDescription>
            </CardHeader>
            <CardContent className="flex gap-2">
              <Input value={ingestQ} onChange={(e) => setIngestQ(e.target.value)} placeholder="e.g. pulmonary nodule follow-up" />
              <Button variant="outline" disabled={ingestQ.length < 3} onClick={() => void ingest()}>
                <DatabaseZap /> Index
              </Button>
            </CardContent>
          </Card>
        )}
      </div>
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Retrieval explorer</CardTitle>
          <CardDescription>See exactly which passages an answer would be grounded in — no generation.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search the evidence index" className="min-w-60 flex-1" onKeyDown={(e) => e.key === "Enter" && void search()} />
            <Button variant={live ? "secondary" : "outline"} onClick={() => setLive((l) => !l)}>
              {live ? "Index + live PubMed" : "Index only"}
            </Button>
            <Button disabled={q.length < 3 || busy} onClick={() => void search()}>
              <Search /> Search
            </Button>
          </div>
          {result && (
            <>
              <p className="text-xs text-muted-foreground">
                Top similarity {result.top_score} {result.pubmed_query && <>· PubMed query “{result.pubmed_query}”</>}
                {result.evidence.length === 0 && <Pill className="ml-2 text-st-rejected">no passage above relevance threshold</Pill>}
              </p>
              <EvidenceViewer items={result.evidence} />
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

export default function KnowledgePage() {
  return (
    <>
      <PageHeader
        icon={BookOpenText}
        title="Medical Knowledge"
        description="Retrieval-augmented answers from PubMed (guidelines, systematic reviews, research) and NIH MedlinePlus. Established knowledge, guidelines and emerging research are labelled separately."
      />
      <Tabs defaultValue="ask">
        <TabsList>
          <TabsTrigger value="ask">Ask</TabsTrigger>
          <TabsTrigger value="sources">Knowledge base</TabsTrigger>
        </TabsList>
        <TabsContent value="ask" className="pt-3">
          <ChatWorkspace kind="knowledge" suggestions={SUGGESTIONS} />
        </TabsContent>
        <TabsContent value="sources" className="pt-3">
          <KnowledgeBase />
        </TabsContent>
      </Tabs>
    </>
  );
}
