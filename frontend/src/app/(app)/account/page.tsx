"use client";

import { KeyRound, ShieldCheck, UserRound } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { NativeSelect } from "@/components/medvision/native-select";
import { fmtDate, PageHeader, Pill } from "@/components/medvision/primitives";
import { useAuth } from "@/components/medvision/providers";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import type { User } from "@/lib/types";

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

function Admin({ me }: { me: User }) {
  const { data: users, reload } = useApi<User[]>("/admin/users");
  const [filter, setFilter] = useState("");
  const { data: audit } = useApi<AuditRow[]>(`/admin/audit?limit=150${filter ? `&action=${filter}` : ""}`);
  const names = new Map((users ?? []).map((u) => [u.id, u.full_name]));

  async function update(u: User, body: Partial<Pick<User, "role" | "is_active">>) {
    try {
      await api(`/admin/users/${u.id}`, { method: "PATCH", json: body });
      reload();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  return (
    <>
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-sm">
            <ShieldCheck className="size-4" /> Users and roles
          </CardTitle>
          <CardDescription>
            Clinicians can confirm findings and sign off treatment briefs; researchers have read/analyse access only.
          </CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Name</TableHead>
                <TableHead>Email</TableHead>
                <TableHead>Role</TableHead>
                <TableHead>Active</TableHead>
                <TableHead>Last login</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {users?.map((u) => (
                <TableRow key={u.id}>
                  <TableCell className="font-medium">{u.full_name}</TableCell>
                  <TableCell className="text-xs">{u.email}</TableCell>
                  <TableCell>
                    <NativeSelect
                      value={u.role}
                      disabled={u.id === me.id}
                      onChange={(e) => void update(u, { role: e.target.value as User["role"] })}
                      className="w-36"
                    >
                      <option value="admin">admin</option>
                      <option value="clinician">clinician</option>
                      <option value="researcher">researcher</option>
                    </NativeSelect>
                  </TableCell>
                  <TableCell>
                    <Switch checked={u.is_active} disabled={u.id === me.id} onCheckedChange={(v) => void update(u, { is_active: v })} />
                  </TableCell>
                  <TableCell className="text-xs">{fmtDate(u.last_login_at)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Audit log</CardTitle>
          <CardDescription>Access to and changes of medical data. Most recent first.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <Input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter by action prefix, e.g. study." className="max-w-xs" />
          <div className="max-h-[480px] overflow-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Time</TableHead>
                  <TableHead>User</TableHead>
                  <TableHead>Action</TableHead>
                  <TableHead>Resource</TableHead>
                  <TableHead>Details</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {audit?.map((r) => (
                  <TableRow key={r.id}>
                    <TableCell className="text-xs whitespace-nowrap">{fmtDate(r.ts)}</TableCell>
                    <TableCell className="text-xs">{r.user_id ? (names.get(r.user_id) ?? r.user_id.slice(0, 8)) : "system"}</TableCell>
                    <TableCell>
                      <Pill className="font-mono">{r.action}</Pill>
                    </TableCell>
                    <TableCell className="font-mono text-[11px]">
                      {r.resource_type} {r.resource_id.slice(0, 8)}
                    </TableCell>
                    <TableCell className="max-w-80 truncate font-mono text-[11px] text-muted-foreground">
                      {JSON.stringify(r.details)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>
    </>
  );
}

export default function AccountPage() {
  const { user, refresh } = useAuth();
  const [name, setName] = useState<string | null>(null);
  if (!user) return null;

  async function saveProfile() {
    try {
      await api("/auth/me", { method: "PATCH", json: { full_name: name } });
      await refresh();
      toast.success("Profile updated");
    } catch (e) {
      toast.error((e as Error).message);
    }
  }
  async function changePassword(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    try {
      await api("/auth/password", { method: "POST", json: Object.fromEntries(f.entries()) });
      toast.success("Password changed");
      form.reset();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

  return (
    <>
      <PageHeader icon={UserRound} title="Account" description="Your profile, credentials and — for administrators — users and audit trail." />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Profile</CardTitle>
            <CardDescription>
              {user.email} · <span className="capitalize">{user.role}</span> · member since {fmtDate(user.created_at)}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex gap-2">
            <Input value={name ?? user.full_name} onChange={(e) => setName(e.target.value)} />
            <Button disabled={!name || name === user.full_name} onClick={() => void saveProfile()}>
              Save
            </Button>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <KeyRound className="size-4" /> Change password
            </CardTitle>
          </CardHeader>
          <CardContent>
            <form onSubmit={changePassword} className="grid gap-2 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
              <div className="space-y-1.5">
                <Label htmlFor="current_password">Current</Label>
                <Input id="current_password" name="current_password" type="password" required autoComplete="current-password" />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="new_password">New (10+ chars)</Label>
                <Input id="new_password" name="new_password" type="password" minLength={10} required autoComplete="new-password" />
              </div>
              <Button type="submit">Update</Button>
            </form>
          </CardContent>
        </Card>
      </div>
      {user.role === "admin" && (
        <div className="mt-4 space-y-4">
          <Admin me={user} />
        </div>
      )}
    </>
  );
}
