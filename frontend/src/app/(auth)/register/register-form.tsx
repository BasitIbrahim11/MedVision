"use client";

import { ArrowLeft, Check, CircleAlert, CircleCheckBig, KeyRound, LoaderCircle, LockKeyhole, Mail, ShieldCheck, UserPlus, UserRound, X } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Tilt } from "@/components/medvision/tilt";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { api, ApiError } from "@/lib/api";
import type { User } from "@/lib/types";
import { cn } from "@/lib/utils";
import { CredentialArt } from "../auth-art";
import { FieldError, IconInput, PasswordInput, REGISTERED_EMAIL_KEY } from "../auth-form";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const STEPS = [
  { icon: UserPlus, title: "Register an account", text: "Tell us who you are and choose a password." },
  { icon: ShieldCheck, title: "Administrator approval", text: "An administrator reviews your registration and assigns your role." },
  { icon: CircleCheckBig, title: "Start working", text: "Sign in and use the sections your role allows." },
];

/** Mirrors the server's rules (schemas/api.py RegisterIn); the server checks them again. */
function rules(pw: string, confirm: string) {
  return [
    { ok: pw.length >= 10, label: "At least 10 characters" },
    { ok: /[a-z]/i.test(pw), label: "Contains a letter" },
    { ok: /\d/.test(pw), label: "Contains a number" },
    { ok: !!pw && pw === confirm, label: "Passwords match" },
  ];
}

type Errors = { full_name?: string; email?: string; password?: string; confirm?: string; consent?: string };

/** Public registration: a request for access. Accounts never receive review or administrative rights here; by
 * default they wait for an administrator's approval (the server decides). Registering never signs in: the page
 * always continues to Sign In, which reports the outcome (ready to sign in, or awaiting approval). */
export function RegisterForm() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [pw, setPw] = useState("");
  const [confirm, setConfirm] = useState("");
  const [consent, setConsent] = useState(false);
  const [errors, setErrors] = useState<Errors>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const checks = rules(pw, confirm);
  const strength = checks.slice(0, 3).filter((c) => c.ok).length + (pw.length >= 14 ? 1 : 0);

  function validate(): Errors {
    const e: Errors = {};
    if (name.trim().replace(/\s+/g, " ").length < 2) e.full_name = "Enter your full name";
    if (!email.trim()) e.email = "Enter your email address";
    else if (!EMAIL.test(email.trim())) e.email = "Invalid Email";
    if (!checks.slice(0, 3).every((c) => c.ok)) e.password = "The password does not meet the requirements yet";
    if (!confirm) e.confirm = "Confirm your password";
    else if (confirm !== pw) e.confirm = "The passwords do not match";
    if (!consent) e.consent = "Please confirm to continue";
    return e;
  }

  function edit<T>(set: (v: T) => void, key: keyof Errors) {
    return (v: T) => {
      set(v);
      setError(null);
      if (errors[key])
        setErrors((cur) => {
          const next = { ...cur };
          delete next[key];
          return next;
        });
    };
  }

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (busy) return;
    const invalid = validate();
    setErrors(invalid);
    setError(null);
    if (Object.keys(invalid).length) return;
    setBusy(true);
    try {
      const user = await api<User>("/auth/register", {
        method: "POST",
        json: { full_name: name.trim(), email: email.trim(), password: pw },
      });
      try {
        sessionStorage.setItem(REGISTERED_EMAIL_KEY, user.email);
      } catch {
        /* storage unavailable: the user types the address on Sign In */
      }
      router.replace(`/login?registered=${user.pending_approval ? "pending" : "1"}`);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) setErrors({ email: err.message });
      else if (err instanceof ApiError && err.status === 422) setError("Some details are not valid. Check the highlighted fields and try again.");
      else setError(err instanceof ApiError && err.status ? err.message : "Cannot reach MedVision. Check your network connection and try again.");
      setBusy(false);
    }
  }

  return (
    <div className="grid w-full max-w-6xl items-center gap-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)] lg:gap-14">
      <div className="mv-glass w-full rounded-3xl p-6 sm:p-8">
        <div className="mb-6 flex items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="mv-orb grid size-11 place-items-center rounded-2xl bg-accent text-primary ring-1 ring-primary/30">
              <UserPlus className="size-5" />
            </span>
            <div>
              <h1 className="text-2xl font-semibold tracking-tight">Register an Account</h1>
              <p className="text-sm text-muted-foreground">Create your MedVision account. All fields are required.</p>
            </div>
          </div>
          <Link
            href="/login"
            className="hidden shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-sm text-muted-foreground transition-colors hover:text-primary sm:flex"
          >
            <ArrowLeft className="size-4" /> Sign in
          </Link>
        </div>
        <form method="post" onSubmit={submit} className="space-y-4" noValidate>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="full_name">Full name</Label>
              <IconInput
                icon={UserRound}
                id="full_name"
                name="full_name"
                autoComplete="name"
                placeholder="e.g. Dr Jane Smith"
                value={name}
                aria-invalid={!!errors.full_name}
                aria-describedby={errors.full_name ? "name-error" : undefined}
                onChange={(e) => edit(setName, "full_name")(e.target.value)}
              />
              <FieldError id="name-error" text={errors.full_name} />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="email">Work email</Label>
              <IconInput
                icon={Mail}
                id="email"
                name="email"
                type="email"
                autoComplete="email"
                placeholder="name@hospital.org"
                value={email}
                aria-invalid={!!errors.email}
                aria-describedby={errors.email ? "email-error" : undefined}
                onChange={(e) => edit(setEmail, "email")(e.target.value)}
              />
              <FieldError id="email-error" text={errors.email} />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="password">Password</Label>
              <PasswordInput
                id="password"
                name="password"
                autoComplete="new-password"
                placeholder="At least 10 characters"
                value={pw}
                aria-invalid={!!errors.password}
                aria-describedby="password-rules"
                onChange={(e) => edit(setPw, "password")(e.target.value)}
              />
              <FieldError id="password-error" text={errors.password} />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="confirm">Confirm password</Label>
              <PasswordInput
                id="confirm"
                name="confirm"
                autoComplete="new-password"
                placeholder="Repeat the password"
                value={confirm}
                aria-invalid={!!errors.confirm}
                aria-describedby={errors.confirm ? "confirm-error" : undefined}
                onChange={(e) => edit(setConfirm, "confirm")(e.target.value)}
              />
              <FieldError id="confirm-error" text={errors.confirm} />
            </div>
          </div>
          <div id="password-rules" className="mv-well space-y-2 rounded-xl border border-border/70 bg-background/30 p-3">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <KeyRound className="size-3.5" /> Password strength
              <span className="ml-auto font-medium text-foreground">{["Too weak", "Weak", "Fair", "Good", "Strong"][strength]}</span>
            </div>
            <div className="grid grid-cols-4 gap-1" aria-hidden>
              {[0, 1, 2, 3].map((i) => (
                <span
                  key={i}
                  className={cn("h-1.5 rounded-full transition-colors", i < strength ? (strength >= 3 ? "bg-st-confirmed" : "bg-st-suspected") : "bg-muted")}
                />
              ))}
            </div>
            <ul className="grid gap-1 text-xs sm:grid-cols-2">
              {checks.map((c) => (
                <li key={c.label} className={cn("flex items-center gap-1.5", c.ok ? "text-st-confirmed" : "text-muted-foreground")}>
                  {c.ok ? <Check className="size-3.5" /> : <X className="size-3.5" />} {c.label}
                </li>
              ))}
            </ul>
          </div>
          <div className="space-y-1">
            <label className="flex items-start gap-2 text-xs leading-relaxed text-muted-foreground">
              <input
                type="checkbox"
                className="mt-0.5 size-4 shrink-0 accent-primary"
                checked={consent}
                aria-invalid={!!errors.consent}
                aria-describedby={errors.consent ? "consent-error" : undefined}
                onChange={(e) => edit(setConsent, "consent")(e.target.checked)}
              />
              I will upload only de-identified data and understand that MedVision is research-grade decision support, not a medical device.
            </label>
            <FieldError id="consent-error" text={errors.consent} />
          </div>
          {error && (
            <Alert variant="destructive" role="alert">
              <CircleAlert />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          <Button type="submit" size="lg" className="h-11 w-full rounded-xl text-[15px]" disabled={busy}>
            {busy ? <LoaderCircle className="animate-spin" /> : <UserPlus />} {busy ? "Registering…" : "Register an Account"}
          </Button>
          <p className="text-center text-sm text-muted-foreground">
            Already have an account?{" "}
            <Link className="font-medium text-primary hover:underline" href="/login">
              Sign in
            </Link>
          </p>
        </form>
      </div>

      <section className="space-y-6">
        <div>
          <p className="text-xs font-semibold tracking-[0.18em] text-primary uppercase">Join your MedVision workspace</p>
          <h2 className="mt-2 text-3xl leading-tight font-semibold tracking-tight">
            Secure access, <span className="mv-tagline">reviewed by your organisation.</span>
          </h2>
        </div>
        <Tilt max={4} className="mx-auto w-full max-w-[400px]">
          <CredentialArt className="w-full drop-shadow-[0_24px_40px_color-mix(in_oklch,var(--primary)_20%,transparent)]" />
        </Tilt>
        <ol className="grid gap-2.5 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
          {STEPS.map((s, i) => (
            <li key={s.title} className="mv-surface flex gap-3 rounded-xl border border-border/70 bg-card/60 p-3 backdrop-blur xl:flex-col xl:gap-2">
              <span className="mv-orb grid size-8 shrink-0 place-items-center rounded-lg bg-accent text-primary ring-1 ring-primary/25">
                <s.icon className="size-4" />
              </span>
              <span>
                <span className="block text-sm font-medium">
                  {i + 1}. {s.title}
                </span>
                <span className="block text-xs leading-relaxed text-muted-foreground">{s.text}</span>
              </span>
            </li>
          ))}
        </ol>
        <p className="flex items-start gap-2 text-xs text-muted-foreground">
          <LockKeyhole className="mt-0.5 size-3.5 shrink-0 text-primary" />
          New accounts start without clinical review or administrative rights. Passwords are stored only as Argon2 hashes.
        </p>
      </section>
    </div>
  );
}
