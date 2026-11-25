/**
 * Decorative dashboard illustration: three image slices floating in isometric space with a scan beam, drawn in
 * inline SVG with the theme's own tokens (no 3D library, no raster asset). Purely ornamental: aria-hidden, no data.
 */
const SLICES = [
  { y: 46, delay: "0s", opacity: 1 },
  { y: 86, delay: "-2.3s", opacity: 0.78 },
  { y: 126, delay: "-4.6s", opacity: 0.56 },
];

/** Isometric rhombus (top face) centred on (cx, cy): width w, depth d. */
const face = (cx: number, cy: number, w: number, d: number) => `M${cx} ${cy - d} L${cx + w} ${cy} L${cx} ${cy + d} L${cx - w} ${cy} Z`;
/** Front edges below the face, `t` thick. */
const edge = (cx: number, cy: number, w: number, d: number, t: number) =>
  `M${cx - w} ${cy} L${cx} ${cy + d} L${cx + w} ${cy} L${cx + w} ${cy + t} L${cx} ${cy + d + t} L${cx - w} ${cy + t} Z`;

export function HeroIllustration({ className }: { className?: string }) {
  const cx = 160;
  const w = 108;
  const d = 34;
  return (
    <svg viewBox="0 0 320 200" className={className} aria-hidden>
      <defs>
        <linearGradient id="mv-hero-face" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.55" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0.12" />
        </linearGradient>
        <linearGradient id="mv-hero-edge" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--extrude)" stopOpacity="0.9" />
          <stop offset="1" stopColor="var(--extrude)" stopOpacity="0.35" />
        </linearGradient>
        <linearGradient id="mv-hero-beam" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0" />
          <stop offset="0.5" stopColor="var(--primary)" stopOpacity="0.95" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </linearGradient>
        <radialGradient id="mv-hero-glow">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.35" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx={cx} cy="178" rx="120" ry="16" fill="url(#mv-hero-glow)" />
      {[...SLICES].reverse().map((s) => (
        <g key={s.y} className="mv-float" style={{ animationDelay: s.delay, opacity: s.opacity }}>
          <path d={edge(cx, s.y, w, d, 7)} fill="url(#mv-hero-edge)" />
          <path d={face(cx, s.y, w, d)} fill="url(#mv-hero-face)" stroke="var(--primary)" strokeOpacity="0.55" strokeWidth="1" />
          {/* abstract anatomy: two lung-like lobes and a central structure, in the slice's plane */}
          <g transform={`translate(${cx} ${s.y}) scale(1 0.315) rotate(45)`} fill="none" stroke="var(--primary-foreground)" strokeOpacity="0.55">
            <ellipse cx="-20" cy="-4" rx="26" ry="38" strokeWidth="2.4" />
            <ellipse cx="22" cy="2" rx="24" ry="36" strokeWidth="2.4" />
            <circle cx="0" cy="0" r="7" strokeWidth="2" />
          </g>
        </g>
      ))}
      {/* scan beam sweeping across the top slice */}
      <g className="mv-float" style={{ animationDelay: "0s" }}>
        <path d={`M${cx - w} 46 L${cx + w} 46`} stroke="url(#mv-hero-beam)" strokeWidth="2.5" strokeLinecap="round" />
        <circle cx={cx + 38} cy="34" r="4.5" fill="var(--as-abnormal)" stroke="var(--card)" strokeWidth="2" />
        <path d={`M${cx + 38} 34 L${cx + 74} 12 L${cx + 112} 12`} fill="none" stroke="var(--primary)" strokeOpacity="0.7" strokeWidth="1.2" />
        <rect x={cx + 112} y="4" width="40" height="16" rx="8" fill="var(--card)" stroke="var(--primary)" strokeOpacity="0.5" />
        <rect x={cx + 120} y="10.5" width="24" height="3" rx="1.5" fill="var(--primary)" fillOpacity="0.8" />
      </g>
    </svg>
  );
}
