"use client";

import { Copy, FolderLock, KeyRound, Lock, RotateCcw, RotateCcwKey, Save, Share2, SlidersHorizontal } from "lucide-react";
import { useParams } from "next/navigation";
import { useMemo, useState } from "react";
import { toast } from "sonner";
import { matches, SearchBox } from "@/components/medvision/data-table";
import { fmtDate, ModalityBadge, Notice, PageHeader, Pill, RoleBadge } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { Permission, Role, User } from "@/lib/types";
import { cn } from "@/lib/utils";

interface RoleModel {
  roles: { id: Role; label: string; permissions: Permission[] }[];
  permissions: { id: Permission; section: string; action: string; description: string }[];
  admin_only: Permission[];
}
interface ShareRow {
  id: string;
  title: string;
  modality: string;
  owner: string;
  created_at: string;
}
interface Shares {
  studies: ShareRow[];
  comparisons: ShareRow[];
  scope: "own" | "shared" | "all";
}

const SCOPES = [
  { id: "own", label: "Own records", text: "Only records the user created." },
  { id: "shared", label: "Own + shared records", text: "Plus records an administrator explicitly shares (below)." },
  { id: "all", label: "All authorised records", text: "Every user's records in this workspace." },
] as const;

/** Records explicitly shared with the user: studies (with their analyses, reports and summaries) and comparisons. */
function SharedRecords({ userId, editable, scope }: { userId: string; editable: boolean; scope: string }) {
  const { data: shares, setData } = useApi<Shares>(`/admin/users/${userId}/shares`);
  const { data: pool } = useApi<{ studies: ShareRow[]; comparisons: ShareRow[] }>(editable ? "/admin/shareable" : null);
  const [draft, setDraft] = useState<{ studies: Set<string>; comparisons: Set<string> } | null>(null);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  if (!shares) return <Skeleton className="h-40 rounded-2xl" />;
  const current = draft ?? { studies: new Set(shares.studies.map((x) => x.id)), comparisons: new Set(shares.comparisons.map((x) => x.id)) };
  const dirty = !!draft;

  function toggle(kind: "studies" | "comparisons", id: string) {
    const next = { studies: new Set(current.studies), comparisons: new Set(current.comparisons) };
    if (next[kind].has(id)) next[kind].delete(id);
    else next[kind].add(id);
    setDraft(next);
  }
  async function save() {
    setBusy(true);
    try {
      setData(await api<Shares>(`/admin/users/${userId}/shares`, { method: "PUT", json: { studies: [...current.studies], comparisons: [...current.comparisons] } }));
      setDraft(null);
      toast.success("Shared records saved");
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const list = (kind: "studies" | "comparisons", rows: ShareRow[]) =>
    rows
      .filter((r) => matches(q, r.title, r.owner, r.modality))
      .map((r) => (
        <label key={r.id} className={cn("flex items-center gap-2 rounded-lg px-2 py-1.5 text-sm", editable && "cursor-pointer hover:bg-muted/60")}>
          <input type="checkbox" className="accent-[var(--primary)]" checked={current[kind].has(r.id)} disabled={!editable} onChange={() => toggle(kind, r.id)} />
          <span className="min-w-0 flex-1 truncate">{r.title}</span>
          {r.modality && <ModalityBadge code={r.modality.split("/")[0]} />}
          <span className="hidden text-xs text-muted-foreground sm:block">
            {r.owner} · {fmtDate(r.created_at)}
          </span>
        </label>
      ));
  const all = pool ?? { studies: shares.studies, comparisons: shares.comparisons };
  return (
    <Card className="lg:col-span-2 2xl:col-span-3">
      <CardHeader className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <CardTitle className="flex items-center gap-2 text-sm">
            <Share2 className="size-4 text-primary" /> Shared records
          </CardTitle>
          <CardDescription>
            Read-only access to specific records without regenerating them. A shared study includes its images, analyses, reports and treatment
            summaries. {current.studies.size} studies and {current.comparisons.size} comparisons selected.
          </CardDescription>
        </div>
        {editable && (
          <div className="flex gap-2">
            <Button variant="outline" disabled={!dirty || busy} onClick={() => setDraft(null)}>
              <RotateCcw /> Cancel
            </Button>
            <Button disabled={!dirty || busy} onClick={() => void save()}>
              <Save /> Save shared records
            </Button>
          </div>
        )}
      </CardHeader>
      <CardContent className="space-y-3">
        {scope === "own" && (
          <Notice tone="warn">The user&apos;s record access is “Own records”: shares only take effect with “Own + shared records”.</Notice>
        )}
        {scope === "all" && <Notice>The user can already open every record; shares are not needed.</Notice>}
        <SearchBox value={q} onChange={setQ} placeholder="Search studies or comparisons" label="Search records to share" />
        <div className="grid gap-4 lg:grid-cols-2">
          <div>
            <p className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">Studies</p>
            <div className="max-h-72 space-y-0.5 overflow-auto rounded-xl border p-1">{list("studies", all.studies)}</div>
          </div>
          <div>
            <p className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">Comparisons</p>
            <div className="max-h-72 space-y-0.5 overflow-auto rounded-xl border p-1">
              {all.comparisons.length ? list("comparisons", all.comparisons) : <p className="p-2 text-sm text-muted-foreground">No comparisons.</p>}
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

/**
 * One user's permissions, grouped by MedVision section, with record access scope and shared records. Each switch
 * shows the effective state; badges tell whether it comes from the role or is an individual override.
 */
export default function UserPermissionsPage() {
  const { id } = useParams<{ id: string }>();
  const { user: me } = useAuth();
  const { data: user, setData } = useApi<User>(`/admin/users/${id}`);
  const { data: model } = useApi<RoleModel>("/admin/roles");
  const [draft, setDraft] = useState<Set<Permission> | null>(null);
  const [busy, setBusy] = useState(false);
  const [temp, setTemp] = useState<string | null>(null);

  const defaults = useMemo(() => new Set(model?.roles.find((r) => r.id === user?.role)?.permissions ?? []), [model, user]);
  const sections = useMemo(() => {
    const out = new Map<string, RoleModel["permissions"]>();
    for (const p of model?.permissions ?? []) if (p.section !== "Record Access") out.set(p.section, [...(out.get(p.section) ?? []), p]);
    return [...out.entries()];
  }, [model]);
  if (!user || !model) return <Skeleton className="h-[600px] rounded-2xl" />;

  const saved = new Set(user.permissions);
  const current = draft ?? saved;
  const dirty = !!draft && (draft.size !== saved.size || [...draft].some((p) => !saved.has(p)));
  const isAdminTarget = user.role === "admin";
  const self = user.id === me?.id;
  const grantable = (p: Permission) => me?.role === "admin" || (!!me?.permissions.includes(p) && !model.admin_only.includes(p));
  const editable = !isAdminTarget && !self;
  const scope = current.has("records.all") ? "all" : current.has("records.shared") ? "shared" : "own";

  function toggle(p: Permission, on: boolean) {
    const next = new Set(current);
    if (on) next.add(p);
    else next.delete(p);
    setDraft(next);
  }
  function setScope(s: string) {
    const next = new Set(current);
    next.delete("records.all");
    next.delete("records.shared");
    if (s === "shared" || s === "all") next.add("records.shared");
    if (s === "all") next.add("records.all");
    setDraft(next);
  }
  async function save() {
    const grant = [...current].filter((p) => !defaults.has(p));
    const revoke = [...defaults].filter((p) => !current.has(p));
    setBusy(true);
    try {
      const u = await api<User>(`/admin/users/${id}/permissions`, { method: "PUT", json: { grant, revoke } });
      setData(u);
      setDraft(null);
      toast.success(`Permissions of ${u.full_name} saved`);
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function resetAccess() {
    if (!user || !confirm(`Reset access for ${user.full_name}? A new temporary password is issued and all their sessions end.`)) return;
    try {
      setTemp((await api<{ temporary_password: string }>(`/admin/users/${user.id}/reset-access`, { method: "POST" })).temporary_password);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  const badge = (p: Permission) => {
    const on = current.has(p);
    const role = defaults.has(p);
    if (role && on) return <Pill className="text-muted-foreground">Role default</Pill>;
    if (!role && on) return <Pill className="border-primary/40 text-primary">Added</Pill>;
    if (role && !on) return <Pill className="border-st-rejected/40 text-st-rejected">Removed</Pill>;
    return null;
  };

  return (
    <>
      <PageHeader
        back={{ href: "/account?tab=users", label: "User Management" }}
        icon={SlidersHorizontal}
        title="User Permissions"
        description={
          <span className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-foreground">{user.full_name}</span>
            <span>{user.email}</span>
            <RoleBadge role={user.role} label={user.role_label} />
            {!user.is_active && <Pill className="text-muted-foreground">{user.pending_approval ? "awaiting approval" : "deactivated"}</Pill>}
          </span>
        }
        actions={
          editable && (
            <>
              <Button variant="ghost" onClick={() => void resetAccess()} title="Issue a temporary password and end all sessions">
                <RotateCcwKey /> Reset access
              </Button>
              <Button variant="outline" disabled={!dirty || busy} onClick={() => setDraft(null)}>
                <RotateCcw /> Cancel
              </Button>
              <Button disabled={!dirty || busy} onClick={() => void save()}>
                <Save /> {busy ? "Saving…" : "Save"}
              </Button>
            </>
          )
        }
      />
      {isAdminTarget && <Notice className="mb-4">Administrators always hold every permission; their access cannot be narrowed.</Notice>}
      {self && <Notice className="mb-4">You cannot change your own permissions.</Notice>}
      {dirty && (
        <Notice tone="warn" className="mb-4">
          Unsaved changes. Save to apply them; the user&apos;s navigation and the server&apos;s checks change on their next request.
        </Notice>
      )}
      <p className="mb-3 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Pill className="text-muted-foreground">Role default</Pill> granted by the {user.role_label} role
        <Pill className="border-primary/40 text-primary">Added</Pill> individual grant
        <Pill className="border-st-rejected/40 text-st-rejected">Removed</Pill> role default switched off for this user
      </p>
      <div className="grid gap-4 lg:grid-cols-2 2xl:grid-cols-3">
        <Card className="mv-glow lg:col-span-2 2xl:col-span-3">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <FolderLock className="size-4 text-primary" /> Record access
            </CardTitle>
            <CardDescription>Which existing records the user can open. Feature permissions alone never reveal other users&apos; records.</CardDescription>
          </CardHeader>
          <CardContent>
            <div role="radiogroup" aria-label="Record access" className="grid gap-2 sm:grid-cols-3">
              {SCOPES.map((s) => {
                const disabled = !editable || (s.id === "all" && !grantable("records.all"));
                return (
                  <button
                    key={s.id}
                    type="button"
                    role="radio"
                    aria-checked={scope === s.id}
                    disabled={disabled}
                    onClick={() => setScope(s.id)}
                    className={cn(
                      "rounded-xl border p-3 text-left transition-colors",
                      scope === s.id ? "border-primary/60 bg-primary/10" : "hover:bg-muted/60",
                      disabled && "cursor-not-allowed opacity-60",
                    )}
                  >
                    <span className="flex items-center gap-1.5 text-sm font-medium">
                      {s.label} {s.id === "all" && !grantable("records.all") && <Lock className="size-3" />}
                    </span>
                    <span className="text-xs text-muted-foreground">{s.text}</span>
                  </button>
                );
              })}
            </div>
          </CardContent>
        </Card>
        {sections.map(([section, perms]) => (
          <Card key={section} className="mv-glow">
            <CardHeader>
              <CardTitle className="text-sm">{section}</CardTitle>
            </CardHeader>
            <CardContent className="divide-y">
              {perms.map((p) => {
                const locked = !editable || (!defaults.has(p.id) && !grantable(p.id));
                return (
                  <label key={p.id} className={cn("flex items-start gap-3 py-2.5 first:pt-0 last:pb-0", locked ? "cursor-not-allowed" : "cursor-pointer")}>
                    <span className="min-w-0 flex-1">
                      <span className="flex flex-wrap items-center gap-1.5 text-sm font-medium">
                        {p.action}
                        {badge(p.id)}
                        {!grantable(p.id) && !isAdminTarget && <Lock className="size-3 text-muted-foreground" aria-label="Only administrators can grant this" />}
                      </span>
                      <span className="block text-xs text-muted-foreground">{p.description}</span>
                    </span>
                    <Switch checked={current.has(p.id)} disabled={locked} onCheckedChange={(v) => toggle(p.id, v)} aria-label={`${section}: ${p.action}`} />
                  </label>
                );
              })}
            </CardContent>
          </Card>
        ))}
        {!isAdminTarget && <SharedRecords userId={user.id} editable={editable} scope={scope} />}
      </div>
      <Dialog open={!!temp} onOpenChange={(o) => !o && setTemp(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <KeyRound className="size-4 text-primary" /> Temporary password
            </DialogTitle>
            <DialogDescription>Give this one-time password to {user.full_name} through a secure channel. It is shown only now.</DialogDescription>
          </DialogHeader>
          <div className="flex items-center gap-2 rounded-lg border border-primary/30 bg-primary/5 p-3">
            <code className="flex-1 font-mono text-sm break-all select-all">{temp}</code>
            <Button size="icon-sm" variant="ghost" aria-label="Copy temporary password" onClick={() => void navigator.clipboard?.writeText(temp ?? "")}>
              <Copy />
            </Button>
          </div>
          <DialogFooter>
            <Button onClick={() => setTemp(null)}>Done</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
