"use client";

import {
  Activity,
  BookOpenText,
  Bone,
  ClipboardCheck,
  Columns2,
  Crosshair,
  FileText,
  Images,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Menu,
  MessagesSquare,
  Moon,
  RotateCcwClock,
  ScanSearch,
  ShieldX,
  Settings,
  Stethoscope,
  Sun,
  UserRound,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import { Suspense, useState } from "react";
import { toast } from "sonner";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import type { Permission } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAuth, useCan } from "./providers";

type NavItem = { href: string; label: string; icon: React.ComponentType<{ className?: string }>; perm?: Permission[] };

const NAV: { group: string; items: NavItem[] }[] = [
  {
    group: "Workspace",
    items: [
      { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard, perm: ["dashboard.view"] },
      { href: "/library", label: "Image Library", icon: Images, perm: ["studies.view"] },
    ],
  },
  {
    group: "Imaging AI",
    items: [
      { href: "/analysis", label: "Image Analysis", icon: ScanSearch, perm: ["analysis.view"] },
      { href: "/anatomy", label: "Anatomical Structures", icon: Bone, perm: ["analysis.view"] },
      { href: "/diagnosis", label: "Disease Diagnosis", icon: Crosshair, perm: ["diagnosis.view"] },
      { href: "/reports", label: "Imaging Reports", icon: FileText, perm: ["reports.view"] },
      { href: "/findings-review", label: "Findings Review", icon: ClipboardCheck, perm: ["findings.view", "findings.review"] },
      { href: "/comparative-analysis", label: "Comparative Analysis", icon: Columns2, perm: ["comparisons.view"] },
    ],
  },
  {
    group: "Clinical support",
    items: [
      { href: "/ask", label: "Ask Medical AI", icon: MessagesSquare, perm: ["assistant.use"] },
      { href: "/treatment", label: "Treatment", icon: Stethoscope, perm: ["treatment.view"] },
      { href: "/knowledge", label: "Medical Knowledge", icon: BookOpenText, perm: ["knowledge.view"] },
    ],
  },
  {
    group: "Records",
    items: [{ href: "/history", label: "Analysis History", icon: RotateCcwClock, perm: ["history.view"] }],
  },
];

/** Who may open which route (any one permission suffices). Navigation and direct URLs follow the same rules; the
 * API enforces them again on every request. Routes not listed are open to every signed-in user. */
const ROUTES: [string, Permission[]][] = [
  ["/account/users", ["users.manage"]],
  ["/technical", ["findings.view", "findings.review"]],
  ["/compare", ["comparisons.view"]],
  ["/reports", ["reports.view", "findings.view", "findings.review"]],
  ["/treatment", ["treatment.view", "findings.view", "findings.review"]],
  ["/urgent-studies", ["diagnosis.view"]],
  ...NAV.flatMap((g) => g.items.filter((i) => i.perm).map((i): [string, Permission[]] => [i.href, i.perm!])),
];

function requiredFor(pathname: string): Permission[] | null {
  const hit = ROUTES.filter(([p]) => pathname === p || pathname.startsWith(`${p}/`)).sort((a, b) => b[0].length - a[0].length)[0];
  return hit ? hit[1] : null;
}

/** A page the signed-in user's permissions do not include renders an explanation instead of the page. */
function RouteGuard({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { user } = useAuth();
  const can = useCan();
  const need = requiredFor(pathname);
  if (!user || !need || need.some(can)) return children;
  return (
    <div className="mx-auto mt-16 max-w-lg rounded-2xl border border-border bg-card p-8 text-center backdrop-blur-xl" role="alert">
      <span className="mx-auto mb-4 grid size-12 place-items-center rounded-xl bg-st-rejected/15 text-st-rejected ring-1 ring-st-rejected/30">
        <ShieldX className="size-6" />
      </span>
      <h1 className="text-lg font-semibold">Permission required</h1>
      <p className="mt-1.5 text-sm text-muted-foreground">
        Your role ({user.role_label}) does not include access to this page. Ask an administrator if you need it.
      </p>
      <Button className="mt-5" render={<Link href="/dashboard" />}>
        Go to the dashboard
      </Button>
    </div>
  );
}

/** The MedVision logo mark (shared by the header brand and the sidebar card). */
function LogoMark({ className }: { className?: string }) {
  return (
    <span
      className={cn(
        "mv-orb grid size-9 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-primary to-primary/60 text-primary-foreground",
        className,
      )}
    >
      <Activity className="size-5" strokeWidth={2.4} />
    </span>
  );
}

function Brand() {
  return (
    <Link href="/dashboard" className="flex shrink-0 items-center gap-2.5" aria-label="MedVision dashboard">
      <LogoMark />
      <span className="leading-tight">
        <span className="block text-base font-semibold tracking-tight">MedVision</span>
        <span className="hidden text-[10.5px] text-muted-foreground sm:block">Imaging AI · Decision support</span>
      </span>
    </Link>
  );
}

/** Branding card at the foot of the sidebar: logo, name and tagline on a softly lit teal surface. */
function SidebarBrandCard() {
  return (
    <div className="mv-surface relative overflow-hidden rounded-2xl border border-primary/20 bg-gradient-to-br from-primary/12 via-background/40 to-background/20 px-3.5 py-3">
      <span aria-hidden className="pointer-events-none absolute -top-8 -right-6 size-24 rounded-full bg-primary/20 blur-2xl" />
      <div className="relative flex items-center gap-3">
        <LogoMark className="size-10" />
        <span className="min-w-0 leading-tight">
          <span className="block text-[15px] font-semibold tracking-tight">MedVision</span>
          <span className="block truncate text-[11px] text-primary/85">Intelligent Medical Imaging</span>
        </span>
      </div>
    </div>
  );
}

function NavList({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname();
  const can = useCan();
  return (
    <nav className="flex flex-col gap-5" aria-label="Main">
      {NAV.map((g) => (
        <div key={g.group}>
          <div className="mb-1.5 px-3 text-[10.5px] font-medium tracking-[0.12em] text-muted-foreground uppercase">{g.group}</div>
          <ul className="flex flex-col gap-0.5">
            {g.items
              .filter((item) => !item.perm || item.perm.some(can))
              .map((item) => {
                const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
                return (
                  <li key={item.href}>
                    <Link
                      href={item.href}
                      onClick={onNavigate}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "relative flex items-center gap-2.5 rounded-xl px-3 py-2 text-[13.5px] transition-colors",
                        active
                          ? "mv-raised bg-sidebar-accent font-medium text-sidebar-accent-foreground ring-1 ring-primary/25"
                          : "text-sidebar-foreground/75 transition-transform hover:translate-x-0.5 hover:bg-sidebar-accent/70 hover:text-sidebar-foreground",
                      )}
                    >
                      <item.icon className={cn("size-4", active && "text-primary")} />
                      {item.label}
                    </Link>
                  </li>
                );
              })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

function HeaderIcon({ label, children }: { label: string; children: React.ReactElement }) {
  return (
    <Tooltip>
      <TooltipTrigger render={children} />
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <HeaderIcon label="Toggle light / dark theme">
      <Button
        variant="ghost"
        size="icon"
        aria-label="Toggle colour theme"
        onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
      >
        <Sun className="hidden size-[18px] dark:block" />
        <Moon className="size-[18px] dark:hidden" />
      </Button>
    </HeaderIcon>
  );
}

function SettingsLink() {
  const active = usePathname().startsWith("/settings");
  return (
    <HeaderIcon label="Settings">
      <Button
        variant="ghost"
        size="icon"
        aria-label="Settings"
        className={cn(active && "bg-accent text-primary")}
        render={<Link href="/settings" />}
      >
        <Settings className="size-[18px]" />
      </Button>
    </HeaderIcon>
  );
}

function UserMenu() {
  const { user, logout } = useAuth();
  if (!user) return null;
  const initials = user.full_name
    .split(" ")
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <Button variant="ghost" className="h-10 gap-2 rounded-xl px-1.5" aria-label="Account menu">
            <Avatar className="size-8 ring-1 ring-primary/40">
              <AvatarFallback className="bg-accent text-[11px] font-semibold text-accent-foreground">{initials}</AvatarFallback>
            </Avatar>
            <span className="hidden text-left leading-tight md:block">
              <span className="block max-w-36 truncate text-[13px] font-medium">{user.full_name}</span>
              <span className="block text-[11px] text-muted-foreground">{user.role_label}</span>
            </span>
          </Button>
        }
      />
      <DropdownMenuContent align="end" className="w-60">
        <DropdownMenuGroup>
          <DropdownMenuLabel>
            <span className="block truncate text-foreground">{user.full_name}</span>
            <span className="block truncate text-[11px] font-normal">{user.email}</span>
          </DropdownMenuLabel>
        </DropdownMenuGroup>
        <DropdownMenuSeparator />
        <DropdownMenuItem render={<Link href="/account" />}>
          <UserRound /> Account
        </DropdownMenuItem>
        <DropdownMenuItem render={<Link href="/settings" />}>
          <Settings /> Settings
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onClick={() => void logout()}>
          <LogOut /> Sign out
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** An administrator issued a temporary password: the API refuses everything else until it is replaced. */
function PasswordChangeGate() {
  const { user, refresh, logout } = useAuth();
  const [busy, setBusy] = useState(false);
  if (!user?.must_change_password) return null;

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    if (f.get("new_password") !== f.get("confirm")) return toast.error("The new passwords do not match");
    setBusy(true);
    try {
      await api("/auth/password", {
        method: "POST",
        json: { current_password: f.get("current_password"), new_password: f.get("new_password") },
      });
      toast.success("Password set. Welcome to MedVision.");
      await refresh();
      window.location.reload(); // every section reloads its data with the now-unlocked session
    } catch (err) {
      toast.error((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open disablePointerDismissal>
      <DialogContent showCloseButton={false} className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <KeyRound className="size-4 text-primary" /> Choose your password
          </DialogTitle>
          <DialogDescription>
            Your administrator issued a temporary password. Set your own password (10 characters or more) to continue.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor="pw-current">Temporary password</Label>
            <Input id="pw-current" name="current_password" type="password" required autoComplete="current-password" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="pw-new">New password</Label>
            <Input id="pw-new" name="new_password" type="password" minLength={10} required autoComplete="new-password" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="pw-confirm">Repeat new password</Label>
            <Input id="pw-confirm" name="confirm" type="password" minLength={10} required autoComplete="new-password" />
          </div>
          <div className="flex justify-between gap-2 pt-1">
            <Button type="button" variant="ghost" onClick={() => void logout()}>
              Sign out
            </Button>
            <Button type="submit" disabled={busy}>
              Set password
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 flex h-16 items-center gap-3 border-b border-sidebar-border bg-background/70 px-4 shadow-(--elev-1) backdrop-blur-xl lg:px-5">
        <Button variant="ghost" size="icon" className="lg:hidden" aria-label="Open navigation" onClick={() => setOpen(true)}>
          <Menu className="size-5" />
        </Button>
        <div className="lg:w-[15.5rem]">
          <Brand />
        </div>
        <div className="hidden min-w-0 flex-1 justify-center md:flex">
          <p className="flex items-center gap-3 truncate text-[13px] font-medium tracking-[0.04em] lg:text-sm">
            <span aria-hidden className="h-px w-8 bg-gradient-to-r from-transparent to-primary/60 xl:w-14" />
            <span className="mv-tagline truncate">
              Intelligent Medical Imaging.<span className="hidden lg:inline"> Meaningful Clinical Insights.</span>
            </span>
            <span aria-hidden className="h-px w-8 bg-gradient-to-l from-transparent to-primary/60 xl:w-14" />
          </p>
        </div>
        <div className="ml-auto flex items-center gap-1 md:ml-0">
          <ThemeToggle />
          <Suspense
            fallback={
              <Button variant="ghost" size="icon" aria-label="Settings" render={<Link href="/settings" />}>
                <Settings className="size-[18px]" />
              </Button>
            }
          >
            <SettingsLink />
          </Suspense>
          <span aria-hidden className="mx-1 hidden h-6 w-px bg-border sm:block" />
          <UserMenu />
        </div>
      </header>
      <div className="flex min-h-0 flex-1">
        <aside className="sticky top-16 hidden h-[calc(100vh-4rem)] w-64 shrink-0 flex-col gap-4 border-r border-sidebar-border bg-sidebar bg-(image:--sheen) px-3 py-5 shadow-(--elev-2) backdrop-blur-xl lg:flex">
          <div className="min-h-0 flex-1 overflow-y-auto">
            <Suspense>
              <NavList />
            </Suspense>
          </div>
          <SidebarBrandCard />
        </aside>
        <Sheet open={open} onOpenChange={setOpen}>
          <SheetContent side="left" className="w-72 bg-popover p-4">
            <SheetTitle className="sr-only">Navigation</SheetTitle>
            <div className="flex flex-col gap-6">
              <Brand />
              <Suspense>
                <NavList onNavigate={() => setOpen(false)} />
              </Suspense>
            </div>
          </SheetContent>
        </Sheet>
        <main className="mx-auto w-full max-w-[1560px] min-w-0 flex-1 px-4 py-6 lg:px-8">
          <Suspense>
            <RouteGuard>{children}</RouteGuard>
          </Suspense>
        </main>
      </div>
      <PasswordChangeGate />
    </div>
  );
}
