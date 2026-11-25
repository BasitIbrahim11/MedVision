"use client";

import { Activity, Copy, KeyRound, Pencil, ShieldCheck, SlidersHorizontal, Trash, UserCheck, UserPlus, UserRound, UsersRound } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { toast } from "sonner";
import { FilterSummary, matches, SearchBox, SortHead, type SortState, sortRows, SrCell, SrHead } from "@/components/medvision/data-table";
import { NativeSelect } from "@/components/medvision/native-select";
import { fmtDate, PageHeader, Pill, RoleBadge } from "@/components/medvision/primitives";
import { useAuth, useCan } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, ApiError } from "@/lib/api";
import { useApi, usePersistentState } from "@/lib/hooks";
import type { Role, User } from "@/lib/types";

interface AuditRow {
  id: number;
  ts: string;
  user_id: string | null;
  action: string;
  resource_type: string;
  resource_id: string;
  ip: string;
  details: Record<string, unknown>;
}
interface TemporaryAccess {
  user: User;
  temporary_password: string;
}

const ROLES: { id: Role; label: string }[] = [
  { id: "admin", label: "Administrator" },
  { id: "manager", label: "Manager" },
  { id: "standard", label: "Standard User" },
  { id: "readonly", label: "Read-Only User" },
];

/* ---------------------------------------------------------------- tab 1: profile & user management */

function Profile() {
  const { user, refresh } = useAuth();
  const [name, setName] = useState<string | null>(null);
  const [pwError, setPwError] = useState<string | null>(null);
  if (!user) return null;

  async function saveProfile() {
    try {
      await api("/auth/me", { method: "PATCH", json: { full_name: name } });
      await refresh();
      setName(null);
      toast.success("Profile updated");
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  async function changePassword(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    if (f.get("new_password") !== f.get("confirm")) return toast.error("The new passwords do not match");
    setPwError(null);
    try {
      await api("/auth/password", { method: "POST", json: { current_password: f.get("current_password"), new_password: f.get("new_password") } });
      toast.success("Password changed. Other sessions of this account were signed out.");
      form.reset();
    } catch (err) {
      // the account is signed in, so a wrong current password can be named precisely (shown under that field)
      if (err instanceof ApiError && err.message === "Invalid Password") setPwError(err.message);
      else toast.error((err as Error).message);
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-sm">
            <UserRound className="size-4 text-primary" /> Profile
          </CardTitle>
          <CardDescription>
            {user.email} · member since {fmtDate(user.created_at)}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor="profile-name">Full name</Label>
            <div className="flex gap-2">
              <Input id="profile-name" value={name ?? user.full_name} onChange={(e) => setName(e.target.value)} />
              <Button disabled={!name?.trim() || name === user.full_name} onClick={() => void saveProfile()}>
                Save
              </Button>
            </div>
          </div>
          <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            Role <RoleBadge role={user.role} label={user.role_label} />
            {user.custom_permissions && <Pill className="text-muted-foreground">with individual permissions</Pill>}
          </p>
          <p className="text-xs text-muted-foreground">
            Record access:{" "}
            <span className="text-foreground">
              {user.permissions.includes("records.all")
                ? "all authorised records"
                : user.permissions.includes("records.shared")
                  ? "your own records and records shared with you"
                  : "your own records only"}
            </span>
            {user.last_login_at && <> · last sign-in {fmtDate(user.last_login_at)}</>}
          </p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-sm">
            <KeyRound className="size-4 text-primary" /> Password
          </CardTitle>
          <CardDescription>10+ characters with a letter and a number. Changing it signs out your other sessions.</CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={changePassword} className="grid gap-2 sm:grid-cols-3 sm:items-end">
            <div className="space-y-1.5">
              <Label htmlFor="current_password">Current</Label>
              <Input
                id="current_password"
                name="current_password"
                type="password"
                required
                autoComplete="current-password"
                aria-invalid={!!pwError}
                aria-describedby={pwError ? "current-password-error" : undefined}
                onChange={() => pwError && setPwError(null)}
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="new_password">New</Label>
              <Input id="new_password" name="new_password" type="password" minLength={10} required autoComplete="new-password" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="confirm_password">Repeat new</Label>
              <Input id="confirm_password" name="confirm" type="password" minLength={10} required autoComplete="new-password" />
            </div>
            {pwError && (
              <p id="current-password-error" role="alert" className="text-xs text-destructive sm:col-span-3">
                {pwError}: the current password you entered is not correct.
              </p>
            )}
            <Button type="submit" className="sm:col-span-3 sm:justify-self-end">
              Update password
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}

/** Edit / create: name, e-mail and role only. Permissions, activation and access reset have their own workflows. */
function UserForm({ initial, onSubmit, submitLabel }: { initial?: User; onSubmit: (b: Record<string, unknown>) => Promise<void>; submitLabel: string }) {
  const { user: me } = useAuth();
  const [busy, setBusy] = useState(false);
  const roles = ROLES.filter((r) => me?.role === "admin" || r.id === "standard" || r.id === "readonly" || r.id === initial?.role);
  const locked = initial?.id === me?.id;
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    const body: Record<string, unknown> = { full_name: String(f.get("full_name")).trim(), email: String(f.get("email")).trim() };
    if (!locked) body.role = f.get("role");
    setBusy(true);
    try {
      await onSubmit(body);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={submit} className="space-y-3">
      <div className="space-y-1.5">
        <Label htmlFor="u-name">Name</Label>
        <Input id="u-name" name="full_name" required minLength={2} defaultValue={initial?.full_name} />
      </div>
      <div className="space-y-1.5">
        <Label htmlFor="u-email">Email</Label>
        <Input id="u-email" name="email" type="email" required defaultValue={initial?.email} />
      </div>
      <div className="space-y-1.5">
        <Label htmlFor="u-role">Role</Label>
        <NativeSelect id="u-role" name="role" defaultValue={initial?.role ?? "standard"} disabled={locked}>
          {roles.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
            </option>
          ))}
        </NativeSelect>
        {locked && <p className="text-xs text-muted-foreground">You cannot change your own role.</p>}
      </div>
      <DialogFooter>
        <Button type="submit" disabled={busy}>
          {submitLabel}
        </Button>
      </DialogFooter>
    </form>
  );
}

function TemporaryPasswordDialog({ access, onClose }: { access: TemporaryAccess | null; onClose: () => void }) {
  return (
    <Dialog open={!!access} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <KeyRound className="size-4 text-primary" /> Temporary password
          </DialogTitle>
          <DialogDescription>
            Give this one-time password to {access?.user.full_name} through a secure channel. It is shown only now; they choose their own
            password at first sign-in, and every earlier session of the account has ended.
          </DialogDescription>
        </DialogHeader>
        <div className="flex items-center gap-2 rounded-lg border border-primary/30 bg-primary/5 p-3">
          <code className="flex-1 font-mono text-sm break-all select-all">{access?.temporary_password}</code>
          <Button
            size="icon-sm"
            variant="ghost"
            aria-label="Copy temporary password"
            onClick={() => {
              void navigator.clipboard?.writeText(access?.temporary_password ?? "");
              toast.success("Copied");
            }}
          >
            <Copy />
          </Button>
        </div>
        <DialogFooter>
          {access && (
            <Button variant="outline" render={<Link href={`/account/users/${access.user.id}`} />}>
              <SlidersHorizontal /> Set permissions
            </Button>
          )}
          <Button onClick={onClose}>Done</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function statusOf(u: User) {
  return u.pending_approval ? "pending" : u.is_active ? "active" : "inactive";
}
const STATUS_STYLE: Record<string, string> = {
  active: "border-st-confirmed/35 text-st-confirmed",
  inactive: "text-muted-foreground",
  pending: "border-st-suspected/40 text-st-suspected",
};

function UserManagement({ me }: { me: User }) {
  const { data: users, reload } = useApi<User[]>("/admin/users");
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState<User | null>(null);
  const [removing, setRemoving] = useState<User | null>(null);
  const [access, setAccess] = useState<TemporaryAccess | null>(null);
  const [f, set] = usePersistentState("mv:table:users", { q: "", role: "", status: "", sort: "name", dir: "asc" as SortState["dir"] });
  const isAdmin = me.role === "admin";
  const manageable = (u: User) => u.id !== me.id && (isAdmin || (u.role !== "admin" && u.role !== "manager"));
  const all = users ?? [];
  const rows = sortRows(
    all.filter((u) => matches(f.q, u.full_name, u.email) && (!f.role || u.role === f.role) && (!f.status || statusOf(u) === f.status)),
    f,
    { name: (u) => u.full_name.toLowerCase(), email: (u) => u.email, role: (u) => u.role_label, status: (u) => statusOf(u) },
  );
  const pending = all.filter((u) => u.pending_approval).length;

  async function activation(u: User, is_active: boolean) {
    try {
      await api(`/admin/users/${u.id}/activation`, { method: "POST", json: { is_active } });
      toast.success(u.pending_approval && is_active ? `${u.full_name} approved` : is_active ? "Account activated" : "Account deactivated; its sessions ended");
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  async function remove(u: User) {
    try {
      await api(`/admin/users/${u.id}`, { method: "DELETE" });
      toast.success(`${u.full_name} deleted`);
      setRemoving(null);
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <Card>
      <CardHeader className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <CardTitle className="flex items-center gap-2">
            <UsersRound className="size-4.5 text-primary" /> Users
          </CardTitle>
          <CardDescription>
            Access is enforced by the server on every request.
            {pending > 0 && <span className="ml-1 font-medium text-st-suspected">{pending} registration(s) awaiting approval.</span>}
          </CardDescription>
        </div>
        <Button onClick={() => setCreating(true)}>
          <UserPlus /> New user
        </Button>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
          <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search name or email" label="Search users" />
          <div className="grid grid-cols-2 gap-2 lg:flex">
            <NativeSelect value={f.role} onChange={(e) => set({ role: e.target.value })} aria-label="Role" className="lg:w-44">
              <option value="">All roles</option>
              {ROLES.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </NativeSelect>
            <NativeSelect value={f.status} onChange={(e) => set({ status: e.target.value })} aria-label="Account status" className="lg:w-44">
              <option value="">Any status</option>
              <option value="active">Active</option>
              <option value="inactive">Deactivated</option>
              <option value="pending">Awaiting approval</option>
            </NativeSelect>
          </div>
          <FilterSummary shown={rows.length} total={all.length} active={!!(f.q || f.role || f.status)} onClear={() => set({ q: "", role: "", status: "" })} noun="users" />
        </div>
        {!users ? (
          <Skeleton className="h-40" />
        ) : (
          <div className="overflow-x-auto rounded-xl border">
            <Table>
              <TableHeader>
                <TableRow>
                  <SrHead />
                  <SortHead k="name" label="Name" state={f} onSort={set} />
                  <SortHead k="email" label="Email" state={f} onSort={set} />
                  <SortHead k="role" label="Role" state={f} onSort={set} />
                  <SortHead k="status" label="Account Status" state={f} onSort={set} />
                  <TableHead>Activate/Deactivate</TableHead>
                  <TableHead>Permissions</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {rows.map((u, i) => (
                  <TableRow key={u.id}>
                    <SrCell n={i + 1} />
                    <TableCell className="font-medium whitespace-nowrap">
                      {u.full_name} {u.id === me.id && <span className="text-xs text-muted-foreground">(you)</span>}
                    </TableCell>
                    <TableCell className="text-xs">{u.email}</TableCell>
                    <TableCell>
                      <RoleBadge role={u.role} label={u.role_label} />
                    </TableCell>
                    <TableCell>
                      <Pill className={STATUS_STYLE[statusOf(u)]}>
                        {u.pending_approval ? "Awaiting approval" : u.is_active ? (u.must_change_password ? "Active · first sign-in pending" : "Active") : "Deactivated"}
                      </Pill>
                    </TableCell>
                    <TableCell>
                      {u.pending_approval ? (
                        <Button size="sm" disabled={!manageable(u)} onClick={() => void activation(u, true)}>
                          <UserCheck /> Approve
                        </Button>
                      ) : (
                        <label className="flex items-center gap-2 text-xs">
                          <Switch
                            checked={u.is_active}
                            disabled={!manageable(u)}
                            onCheckedChange={(v) => void activation(u, v)}
                            aria-label={`${u.is_active ? "Deactivate" : "Activate"} ${u.full_name}`}
                          />
                          {u.is_active ? "Active" : "Inactive"}
                        </label>
                      )}
                    </TableCell>
                    <TableCell>
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={!manageable(u)}
                        render={manageable(u) ? <Link href={`/account/users/${u.id}`} /> : undefined}
                        title={u.role === "admin" ? "Administrators hold every permission" : undefined}
                      >
                        <SlidersHorizontal /> Manage Permissions
                      </Button>
                    </TableCell>
                    <TableCell>
                      <div className="flex justify-end gap-0.5">
                        <Button size="icon-sm" variant="ghost" aria-label={`Edit ${u.full_name}`} title="Edit user" disabled={!manageable(u)} onClick={() => setEditing(u)}>
                          <Pencil />
                        </Button>
                        <Button size="icon-sm" variant="ghost" aria-label={`Delete ${u.full_name}`} title="Delete user" disabled={!manageable(u)} onClick={() => setRemoving(u)}>
                          <Trash />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
                {rows.length === 0 && (
                  <TableRow>
                    {/* only administrators managing users see this: an address search may say an account does not exist */}
                    <TableCell colSpan={8} className="py-6 text-center text-sm text-muted-foreground">
                      {/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(f.q.trim()) && !all.some((u) => u.email === f.q.trim().toLowerCase()) ? (
                        <>
                          <span className="font-medium text-foreground">User Not Registered</span>: no account uses {f.q.trim()}. Use New user to
                          create one.
                        </>
                      ) : (
                        "No users match the search and filters."
                      )}
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
      <Dialog open={creating} onOpenChange={setCreating}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>New user</DialogTitle>
            <DialogDescription>A one-time temporary password is generated. Permissions can be adjusted afterwards.</DialogDescription>
          </DialogHeader>
          <UserForm
            submitLabel="Create user"
            onSubmit={async (body) => {
              try {
                const out = await api<TemporaryAccess>("/admin/users", { method: "POST", json: body });
                setCreating(false);
                setAccess(out);
                reload();
              } catch (e) {
                toast.error((e as Error).message);
              }
            }}
          />
        </DialogContent>
      </Dialog>
      <Dialog open={!!editing} onOpenChange={(o) => !o && setEditing(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Edit user</DialogTitle>
            <DialogDescription>Name, email and role. Permissions are managed on the user&apos;s permissions page.</DialogDescription>
          </DialogHeader>
          {editing && (
            <UserForm
              key={editing.id}
              initial={editing}
              submitLabel="Save changes"
              onSubmit={async (body) => {
                try {
                  await api(`/admin/users/${editing.id}`, { method: "PATCH", json: body });
                  toast.success("User updated");
                  setEditing(null);
                  reload();
                } catch (e) {
                  toast.error((e as Error).message);
                }
              }}
            />
          )}
        </DialogContent>
      </Dialog>
      <Dialog open={!!removing} onOpenChange={(o) => !o && setRemoving(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Delete {removing?.full_name}?</DialogTitle>
            <DialogDescription>
              The account is deactivated and removed from user management; it can never sign in again. Its records and the audit history are
              kept (administrators can still open them). This cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRemoving(null)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={() => removing && void remove(removing)}>
              <Trash /> Delete user
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <TemporaryPasswordDialog access={access} onClose={() => setAccess(null)} />
    </Card>
  );
}

/* ---------------------------------------------------------------- user activity and audit logs (separate datasets) */

const ACTION_LABEL: Record<string, string> = {
  "user.login": "Signed in",
  "user.logout": "Signed out",
  "user.login_failed": "Failed sign-in",
  "user.login_pending": "Sign-in refused: awaiting approval",
  "user.register": "Registered",
  "user.password_changed": "Password changed",
  "study.upload": "Uploaded a study",
  "study.view": "Opened a study",
  "study.update": "Edited study details",
  "study.delete": "Deleted a study",
  "analysis.start": "Ran an image analysis",
  "analysis.view": "Viewed an analysis",
  "analysis.review": "Reviewed a finding",
  "analysis.delete": "Deleted an analysis",
  "report.create": "Generated a report",
  "report.export": "Downloaded a report",
  "report.finalise": "Signed off a report",
  "report.delete": "Deleted a report",
  "comparison.create": "Ran a comparative analysis",
  "comparison.export": "Downloaded a comparison",
  "comparison.delete": "Deleted a comparison",
  "treatment.create": "Prepared a treatment summary",
  "treatment.export": "Downloaded a treatment summary",
  "treatment.review": "Reviewed a treatment summary",
  "treatment.delete": "Deleted a treatment summary",
  "assistant.ask": "Asked Medical AI",
  "knowledge.ask": "Asked Medical Knowledge",
  "conversation.delete": "Deleted a conversation",
  "knowledge.ingest": "Indexed literature",
  "admin.user_created": "User created",
  "admin.user_updated": "User details or role changed",
  "admin.user_activated": "Account activated",
  "admin.user_deactivated": "Account deactivated",
  "admin.user_approved": "Registration approved",
  "admin.user_deleted": "User deleted",
  "admin.access_reset": "Access reset",
  "admin.permissions_changed": "Permissions changed",
  "share.changed": "Shared records changed",
  "record.shared_access": "Opened another user's record",
};
const SINCE: Record<string, number> = { "1d": 1, "7d": 7, "30d": 30 };
const AUDIT_GROUPS: Record<string, { label: string; test: (a: string) => boolean }> = {
  accounts: { label: "Accounts & roles", test: (a) => /^admin\.user_|^user\.register/.test(a) },
  permissions: { label: "Permissions & sharing", test: (a) => a === "admin.permissions_changed" || a.startsWith("share.") || a === "record.shared_access" },
  security: { label: "Security", test: (a) => /login_failed|login_pending|password_changed|access_reset/.test(a) },
  records: { label: "Record changes & sign-off", test: (a) => /\.(delete|update|review|finalise)$/.test(a) || a === "knowledge.ingest" },
  system: { label: "System", test: (a) => a.startsWith("system.") },
};
const ACTIVITY_GROUPS: Record<string, { label: string; test: (a: string) => boolean }> = {
  sessions: { label: "Sign-in & sign-out", test: (a) => a === "user.login" || a === "user.logout" },
  studies: { label: "Studies", test: (a) => a.startsWith("study.") },
  analyses: { label: "Image analyses", test: (a) => a.startsWith("analysis.") },
  reports: { label: "Reports", test: (a) => a.startsWith("report.") },
  comparisons: { label: "Comparative analyses", test: (a) => a.startsWith("comparison.") },
  treatment: { label: "Treatment summaries", test: (a) => a.startsWith("treatment.") },
  questions: { label: "Questions", test: (a) => a.endsWith(".ask") },
};

function describe(r: AuditRow, names: Map<string, string>) {
  const d = r.details ?? {};
  const list = (v: unknown) => (Array.isArray(v) && v.length ? (v as string[]).join(", ") : "");
  if (r.action === "admin.permissions_changed" || r.action === "share.changed")
    return [list(d.added) && `added ${list(d.added)}`, list(d.removed) && `removed ${list(d.removed)}`].filter(Boolean).join("; ");
  if (r.action === "admin.user_updated")
    return Object.entries(d)
      .map(([k, v]) => (Array.isArray(v) ? `${k}: ${v[0]} → ${v[1]}` : `${k}: ${String(v)}`))
      .join("; ");
  if (r.action === "user.login_failed") return String(d.email ?? "");
  const bits = Object.entries(d)
    .filter(([, v]) => typeof v !== "object" || v === null)
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${String(v)}`)
    .join(" · ");
  return bits || (r.resource_type ? `${r.resource_type} ${r.resource_type === "user" ? (names.get(r.resource_id) ?? "") : r.resource_id.slice(0, 8)}` : "");
}

function EventLog({ kind }: { kind: "activity" | "audit" }) {
  const can = useCan();
  const { user } = useAuth();
  const all = can("audit.view");
  const path = all ? `/admin/audit?kind=${kind}&limit=3000` : `/auth/activity?kind=${kind}&limit=1000`;
  const { data: rows, error } = useApi<AuditRow[]>(path);
  const { data: users } = useApi<User[]>(can("users.manage") ? "/admin/users" : null);
  const [now] = useState(() => Date.now());
  const groups = kind === "audit" ? AUDIT_GROUPS : ACTIVITY_GROUPS;
  const [f, set] = usePersistentState(`mv:table:${kind}`, { q: "", group: "", who: "", since: "" });
  const names = new Map((users ?? []).map((u) => [u.id, u.full_name]));
  if (user) names.set(user.id, user.full_name);
  const who = (r: AuditRow) => (r.user_id ? (names.get(r.user_id) ?? r.user_id.slice(0, 8)) : "anonymous");
  const shown = (rows ?? []).filter(
    (r) =>
      (!f.group || groups[f.group]?.test(r.action)) &&
      (!f.who || r.user_id === f.who) &&
      (!SINCE[f.since] || new Date(r.ts).getTime() >= now - SINCE[f.since] * 864e5) &&
      matches(f.q, r.action, ACTION_LABEL[r.action], who(r), describe(r, names)),
  );
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {kind === "audit" ? <ShieldCheck className="size-4.5 text-primary" /> : <Activity className="size-4.5 text-primary" />}
          {kind === "audit" ? "Audit Logs" : all ? "User Activity" : "Your activity"}
        </CardTitle>
        <CardDescription>
          {kind === "audit"
            ? "Account creation, role and permission changes, sharing, administrative actions, record modifications and deletions, and security events."
            : "Sign-ins and sign-outs, study interactions, analyses, reports, comparative analyses, treatment summaries and questions."}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
          <SearchBox value={f.q} onChange={(q) => set({ q })} placeholder="Search events, users, details" label={`Search ${kind}`} />
          <div className="grid grid-cols-2 gap-2 lg:flex">
            <NativeSelect value={f.group} onChange={(e) => set({ group: e.target.value })} aria-label="Category" className="lg:w-52">
              <option value="">All categories</option>
              {Object.entries(groups).map(([k, g]) => (
                <option key={k} value={k}>
                  {g.label}
                </option>
              ))}
            </NativeSelect>
            {all && (
              <NativeSelect value={f.who} onChange={(e) => set({ who: e.target.value })} aria-label="User" className="lg:w-48">
                <option value="">All users</option>
                {(users ?? []).map((u) => (
                  <option key={u.id} value={u.id}>
                    {u.full_name}
                  </option>
                ))}
              </NativeSelect>
            )}
            <NativeSelect value={f.since} onChange={(e) => set({ since: e.target.value })} aria-label="Period" className="lg:w-40">
              <option value="">Any time</option>
              <option value="1d">Last 24 hours</option>
              <option value="7d">Last 7 days</option>
              <option value="30d">Last 30 days</option>
            </NativeSelect>
          </div>
          <FilterSummary shown={shown.length} total={rows?.length ?? 0} active={!!(f.q || f.group || f.who || f.since)} onClear={() => set({ q: "", group: "", who: "", since: "" })} noun="events" />
        </div>
        {error ? (
          <p className="text-sm text-muted-foreground">{error}</p>
        ) : !rows ? (
          <Skeleton className="h-48" />
        ) : (
          <div className="max-h-[640px] overflow-auto rounded-xl border">
            <Table>
              <TableHeader>
                <TableRow>
                  <SrHead />
                  <TableHead>Time</TableHead>
                  {all && <TableHead>User</TableHead>}
                  <TableHead>Event</TableHead>
                  <TableHead>Details</TableHead>
                  {all && kind === "audit" && <TableHead>IP</TableHead>}
                </TableRow>
              </TableHeader>
              <TableBody>
                {shown.map((r, i) => (
                  <TableRow key={r.id}>
                    <SrCell n={i + 1} />
                    <TableCell className="text-xs whitespace-nowrap">{fmtDate(r.ts)}</TableCell>
                    {all && <TableCell className="text-xs">{who(r)}</TableCell>}
                    <TableCell>
                      <span className="block text-sm">{ACTION_LABEL[r.action] ?? r.action.replace(/[._]/g, " ")}</span>
                      <span className="font-mono text-[10.5px] text-muted-foreground">{r.action}</span>
                    </TableCell>
                    <TableCell className="max-w-96 text-xs whitespace-normal text-muted-foreground">
                      {r.resource_type === "user" && r.action.startsWith("admin.") && (
                        <span className="text-foreground">{names.get(r.resource_id) ?? r.resource_id.slice(0, 8)}: </span>
                      )}
                      {describe(r, names)}
                    </TableCell>
                    {all && kind === "audit" && <TableCell className="font-mono text-[11px] text-muted-foreground">{r.ip}</TableCell>}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function Account() {
  const { user } = useAuth();
  const can = useCan();
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  if (!user) return null;
  const tabs = [
    { id: "profile", label: "Profile", show: true },
    { id: "users", label: "User Management", show: can("users.manage") },
    { id: "activity", label: "User Activity", show: true },
    { id: "audit", label: "Audit Logs", show: can("audit.view") },
  ].filter((t) => t.show);
  const requested = params.get("tab") ?? "profile";
  const tab = tabs.some((t) => t.id === requested) ? requested : "profile";
  return (
    <>
      <PageHeader icon={UserRound} title="Account" />
      <Tabs value={tab} onValueChange={(v) => router.replace(v === "profile" ? pathname : `${pathname}?tab=${v}`, { scroll: false })}>
        <TabsList className="mb-4 grid h-auto w-full grid-cols-2 sm:inline-flex sm:w-fit">
          {tabs.map((t) => (
            <TabsTrigger key={t.id} value={t.id} className="h-auto py-1.5 whitespace-normal sm:flex-none sm:px-3 sm:whitespace-nowrap">
              {t.label}
            </TabsTrigger>
          ))}
        </TabsList>
        <TabsContent value="profile">
          <Profile />
        </TabsContent>
        {can("users.manage") && (
          <TabsContent value="users">
            <UserManagement me={user} />
          </TabsContent>
        )}
        <TabsContent value="activity">
          <EventLog kind="activity" />
        </TabsContent>
        {can("audit.view") && (
          <TabsContent value="audit">
            <EventLog kind="audit" />
          </TabsContent>
        )}
      </Tabs>
    </>
  );
}

export default function AccountPage() {
  return (
    <Suspense>
      <Account />
    </Suspense>
  );
}
