import { Crosshair, FileSearch, ShieldCheck } from "lucide-react";
import { Suspense } from "react";
import { Tilt } from "@/components/medvision/tilt";
import { HoloBrain } from "../auth-art";
import { LoginForm } from "../auth-form";

export const metadata = { title: "Sign in" };

const POINTS = [
  { icon: Crosshair, title: "Real localisation", text: "Regions only from genuine detection and segmentation output" },
  { icon: FileSearch, title: "Traceable evidence", text: "Citations only from records actually retrieved" },
  { icon: ShieldCheck, title: "Honest scope", text: "Unsupported images are declined, never guessed" },
];

export default function LoginPage() {
  return (
    <div className="grid w-full max-w-6xl items-center gap-8 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] lg:gap-14">
      <section className="order-2 space-y-6 lg:order-1">
        <div className="hidden lg:block">
          <p className="text-xs font-semibold tracking-[0.18em] text-primary uppercase">Clinical imaging AI · Decision support</p>
          <h1 className="mt-3 text-[2.6rem] leading-[1.08] font-semibold tracking-tight">
            Medical imaging AI that <span className="mv-tagline">shows its evidence.</span>
          </h1>
          <p className="mt-3 max-w-lg text-muted-foreground">
            Specialised models across radiography, CT, MRI, PET, mammography, ultrasound, ophthalmology, dermatology, endoscopy and
            microscopy — every finding traceable to model output or retrieved literature.
          </p>
        </div>
        <Tilt max={4} className="mx-auto w-full max-w-[460px] lg:mx-0">
          <HoloBrain className="w-full drop-shadow-[0_24px_40px_color-mix(in_oklch,var(--primary)_22%,transparent)]" />
        </Tilt>
        <ul className="grid gap-3 sm:grid-cols-3">
          {POINTS.map((p) => (
            <li key={p.title} className="mv-surface rounded-xl border border-border/70 bg-card/60 p-3 backdrop-blur">
              <span className="mv-orb mb-2 grid size-8 place-items-center rounded-lg bg-accent text-primary ring-1 ring-primary/25">
                <p.icon className="size-4" />
              </span>
              <p className="text-sm font-medium">{p.title}</p>
              <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{p.text}</p>
            </li>
          ))}
        </ul>
      </section>
      <div className="order-1 flex justify-center lg:order-2 lg:justify-end">
        <Suspense>
          <LoginForm />
        </Suspense>
      </div>
    </div>
  );
}
