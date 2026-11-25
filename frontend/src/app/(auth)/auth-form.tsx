"use client";

import { ArrowRight, CircleAlert, CircleCheckBig, Clock3, Eye, EyeOff, LoaderCircle, LockKeyhole, LogIn, Mail } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError } from "@/lib/api";
import { cn } from "@/lib/utils";

/** Same shape the server accepts (it validates again): one @, no spaces, a dot in the domain. */
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
/** The registration form leaves the new address here so the Sign In page can fill it in (never in the URL). */
export const REGISTERED_EMAIL_KEY = "mv:registered-email";

type FieldErrors = { email?: string; password?: string; notRegistered?: boolean };
type FormError = { tone: "error" | "pending"; text: string };

/** Input with a leading icon (sign-in and registration fields). */
export function IconInput({ icon: Icon, className, ...props }: React.ComponentProps<typeof Input> & { icon: React.ComponentType<{ className?: string }> }) {
  return (
    <div className="relative">
      <Icon className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
      <Input className={cn("h-11 rounded-xl pl-9.5 text-[15px] md:text-sm", className)} {...props} />
    </div>
  );
}

/** Password field with a Show / Hide toggle (the value never leaves the field; the toggle only changes its type). */
export function PasswordInput({ className, ...props }: Omit<React.ComponentProps<typeof Input>, "type">) {
  const [shown, setShown] = useState(false);
  return (
    <div className="relative">
      <LockKeyhole className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
      <Input type={shown ? "text" : "password"} className={cn("h-11 rounded-xl pr-11 pl-9.5 text-[15px] md:text-sm", className)} {...props} />
      <button
        type="button"
        onClick={() => setShown((s) => !s)}
        aria-label={shown ? "Hide password" : "Show password"}
        aria-pressed={shown}
        title={shown ? "Hide password" : "Show password"}
        className="absolute top-1/2 right-1.5 grid size-8 -translate-y-1/2 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
      >
        {shown ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
      </button>
    </div>
  );
}

export function FieldError({ id, text, children }: { id: string; text?: string; children?: React.ReactNode }) {
  if (!text) return null;
  return (
    <div id={id} role="alert" className="space-y-1 text-xs text-destructive">
      <p className="flex items-center gap-1.5">
        <CircleAlert className="size-3.5 shrink-0" /> {text}
      </p>
      {children}
    </div>
  );
}

/** What went wrong, in words a user can act on. The API names the failure (code); field failures go under their
 * field, everything else (approval, deactivation, attempt limits, server and network failures) above the button. */
function describe(err: unknown): { fields?: FieldErrors; form?: FormError } {
  if (!(err instanceof ApiError) || err.status === 0)
    return { form: { tone: "error", text: "Cannot reach MedVision. Check your network connection and try again." } };
  if (err.status === 422) return { fields: { email: "Invalid Email" } };
  if (err.code === "user_not_registered") return { fields: { email: "User Not Registered", notRegistered: true } };
  if (err.code === "invalid_password") return { fields: { password: "Invalid Password" } };
  if (err.code === "pending_approval") return { form: { tone: "pending", text: err.message } };
  if (err.status >= 500) return { form: { tone: "error", text: "The MedVision sign-in service is not responding right now. Please try again in a moment." } };
  // account_disabled, rate_limited, sign_in_failed (generic mode) and anything else: the server's own words
  return { form: { tone: "error", text: err.message } };
}

export function LoginForm() {
  const router = useRouter();
  const params = useSearchParams();
  const registered = params.get("registered"); // "1" (can sign in now) or "pending" (awaiting approval)
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [remember, setRemember] = useState(true);
  const [fields, setFields] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<FormError | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(REGISTERED_EMAIL_KEY);
      sessionStorage.removeItem(REGISTERED_EMAIL_KEY);
      // eslint-disable-next-line react-hooks/set-state-in-effect -- one-off prefill after registering
      if (saved && registered) setEmail(saved);
    } catch {
      /* storage unavailable: the user types the address */
    }
  }, [registered]);

  // any edit makes every earlier message outdated (e.g. "Invalid Password" no longer applies to a new address)
  function clearErrors() {
    setFields({});
    setFormError(null);
  }

  function validate(): FieldErrors {
    const e: FieldErrors = {};
    const value = email.trim();
    if (!value) e.email = "Enter your email address";
    else if (!EMAIL.test(value)) e.email = "Invalid Email";
    if (!password) e.password = "Enter your password";
    return e;
  }

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (busy) return;
    const invalid = validate();
    setFields(invalid);
    setFormError(null);
    if (invalid.email || invalid.password) return;
    setBusy(true);
    try {
      await api("/auth/login", { method: "POST", json: { email: email.trim(), password, remember } });
      const next = params.get("next");
      router.replace(next && next.startsWith("/") && !next.startsWith("//") ? next : "/dashboard");
      router.refresh();
    } catch (err) {
      const d = describe(err);
      setFields(d.fields ?? {});
      setFormError(d.form ?? null);
      setBusy(false);
    }
  }

  const notice =
    !formError && registered ? (
      <Alert className="border-st-confirmed/40 bg-st-confirmed/10 text-st-confirmed" role="status">
        <CircleCheckBig />
        <AlertDescription className="text-foreground">
          <span className="font-medium">Account registered successfully. Please sign in to continue.</span>
          {registered === "pending" && (
            <span className="mt-1 block text-muted-foreground">
              Your account is awaiting administrator approval. You can sign in as soon as an administrator has approved it.
            </span>
          )}
        </AlertDescription>
      </Alert>
    ) : null;

  return (
    <div className="mv-glass w-full max-w-[440px] rounded-3xl p-6 sm:p-8">
      <div className="mb-6 flex items-center gap-3">
        <span className="mv-orb grid size-11 place-items-center rounded-2xl bg-accent text-primary ring-1 ring-primary/30">
          <LogIn className="size-5" />
        </span>
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">Sign in</h2>
          <p className="text-sm text-muted-foreground">Welcome back. Use your MedVision credentials.</p>
        </div>
      </div>
      {/* method=post: if the form is submitted before hydration, credentials must never land in the URL */}
      <form method="post" onSubmit={submit} className="space-y-4" noValidate>
        {notice}
        <div className="space-y-1.5">
          <Label htmlFor="email">Email</Label>
          <IconInput
            icon={Mail}
            id="email"
            name="email"
            type="email"
            autoComplete="email"
            placeholder="name@hospital.org"
            value={email}
            aria-invalid={!!fields.email}
            aria-describedby={fields.email ? "email-error" : undefined}
            onChange={(e) => {
              setEmail(e.target.value);
              clearErrors();
            }}
          />
          <FieldError id="email-error" text={fields.email}>
            {fields.notRegistered && (
              <p className="text-muted-foreground">
                No MedVision account uses this email.{" "}
                <Link className="font-medium text-primary hover:underline" href="/register">
                  Register an Account
                </Link>
              </p>
            )}
          </FieldError>
        </div>
        <div className="space-y-1.5">
          <Label htmlFor="password">Password</Label>
          <PasswordInput
            id="password"
            name="password"
            autoComplete="current-password"
            placeholder="Your password"
            value={password}
            aria-invalid={!!fields.password}
            aria-describedby={fields.password ? "password-error" : undefined}
            onChange={(e) => {
              setPassword(e.target.value);
              clearErrors();
            }}
          />
          <FieldError id="password-error" text={fields.password} />
        </div>
        <label className="flex w-fit items-center gap-2 text-sm text-muted-foreground select-none">
          <input type="checkbox" name="remember" className="size-4 accent-primary" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          Remember me on this device
        </label>
        {formError &&
          (formError.tone === "pending" ? (
            <Alert className="border-st-suspected/40 bg-st-suspected/10 text-st-suspected" role="alert">
              <Clock3 />
              <AlertDescription className="text-foreground">{formError.text}</AlertDescription>
            </Alert>
          ) : (
            <Alert variant="destructive" role="alert">
              <CircleAlert />
              <AlertDescription>{formError.text}</AlertDescription>
            </Alert>
          ))}
        <Button type="submit" size="lg" className="h-11 w-full rounded-xl text-[15px]" disabled={busy}>
          {busy ? <LoaderCircle className="animate-spin" /> : <LogIn />} {busy ? "Signing in…" : "Sign in"}
        </Button>
      </form>
      <div className="my-5 flex items-center gap-3 text-xs text-muted-foreground">
        <span className="h-px flex-1 bg-border" /> New to MedVision? <span className="h-px flex-1 bg-border" />
      </div>
      <Link
        href="/register"
        className="mv-raised group flex h-11 items-center justify-center gap-2 rounded-xl border border-border bg-background/40 text-sm font-medium transition-colors hover:border-primary/50 hover:text-primary focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
      >
        Register an Account <ArrowRight className="size-4 transition-transform group-hover:translate-x-0.5" />
      </Link>
    </div>
  );
}
