import { Activity, ShieldCheck } from "lucide-react";

export default function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="grid min-h-screen lg:grid-cols-[1.1fr_1fr]">
      <section className="relative hidden overflow-hidden bg-[radial-gradient(ellipse_at_top_left,var(--accent),transparent_60%)] p-12 lg:flex lg:flex-col lg:justify-between">
        <div className="flex items-center gap-2.5">
          <span className="grid size-9 place-items-center rounded-lg bg-primary text-primary-foreground">
            <Activity className="size-5" strokeWidth={2.4} />
          </span>
          <span className="text-lg font-semibold tracking-tight">MedVision</span>
        </div>
        <div className="max-w-lg space-y-5">
          <h1 className="text-4xl leading-tight font-semibold tracking-tight">
            Medical imaging AI that shows its evidence.
          </h1>
          <p className="text-muted-foreground">
            Specialised, published models for chest X-ray, chest CT, brain MRI, mammography and histopathology —
            with every finding, report sentence and recommendation traceable to model output or retrieved
            literature and guidelines.
          </p>
          <ul className="space-y-2 text-sm text-muted-foreground">
            {[
              "Localisation only from real detection and segmentation outputs",
              "Citations only from records actually retrieved from PubMed, MedlinePlus and FDA labels",
              "Unsupported modalities are declined, not guessed",
            ].map((t) => (
              <li key={t} className="flex gap-2">
                <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
                {t}
              </li>
            ))}
          </ul>
        </div>
        <p className="text-xs text-muted-foreground">
          Research and decision-support use only. Not a medical device. Outputs require review by a qualified clinician.
        </p>
      </section>
      <section className="flex items-center justify-center p-6">{children}</section>
    </div>
  );
}
