import { Activity } from "lucide-react";
import Link from "next/link";

/** Shared frame of the public pages: brand bar and footer; each page brings its own layout. */
export default function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col">
      <header className="flex h-16 items-center justify-between px-6">
        <Link href="/login" className="flex items-center gap-2.5" aria-label="MedVision">
          <span className="grid size-9 place-items-center rounded-xl bg-gradient-to-br from-primary to-primary/60 text-primary-foreground shadow-[0_0_24px_-6px] shadow-primary/70">
            <Activity className="size-5" strokeWidth={2.4} />
          </span>
          <span className="text-lg font-semibold tracking-tight">MedVision</span>
        </Link>
        <span className="mv-tagline hidden text-sm font-medium tracking-[0.04em] md:block">Intelligent Medical Imaging. Meaningful Clinical Insights.</span>
      </header>
      <main className="flex flex-1 items-center justify-center px-4 py-8 sm:px-6">{children}</main>
      <footer className="px-6 pb-5 text-center text-[11px] text-muted-foreground">
        Research and decision-support use only. Not a medical device. Outputs require review by a qualified clinician.
      </footer>
    </div>
  );
}
