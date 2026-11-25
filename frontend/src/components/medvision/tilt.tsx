"use client";

import { useRef } from "react";
import { cn } from "@/lib/utils";

/**
 * Subtle 3D tilt that follows the pointer (at most `max` degrees), for stat tiles and dashboard cards. Pure CSS
 * transform via two custom properties (globals.css .mv-tilt); no animation loop, no 3D library. Disabled for users
 * who prefer reduced motion (CSS) and on touch input (no hover).
 */
export function Tilt({ children, className, max = 5 }: { children: React.ReactNode; className?: string; max?: number }) {
  const el = useRef<HTMLDivElement>(null);
  const set = (rx: number, ry: number) => {
    el.current?.style.setProperty("--rx", `${rx.toFixed(2)}deg`);
    el.current?.style.setProperty("--ry", `${ry.toFixed(2)}deg`);
  };
  return (
    <div
      ref={el}
      className={cn("mv-tilt", className)}
      onPointerMove={(e) => {
        if (e.pointerType !== "mouse") return;
        const r = e.currentTarget.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - 0.5;
        const y = (e.clientY - r.top) / r.height - 0.5;
        set(-y * max, x * max);
      }}
      onPointerLeave={() => set(0, 0)}
    >
      {children}
    </div>
  );
}
