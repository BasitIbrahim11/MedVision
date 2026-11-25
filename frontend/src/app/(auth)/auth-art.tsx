/**
 * Decorative artwork of the public pages, drawn in inline SVG with the theme's own tokens (light and dark) - no 3D
 * library, no raster asset. Purely ornamental: aria-hidden, no data. Motion (float, scan sweep) is CSS and stops for
 * users who prefer reduced motion (globals.css).
 */

/** Lateral view of a brain: cerebrum, cerebellum, brainstem (viewBox 0 0 240 200). */
const CEREBRUM =
  "M52 118 C34 112 26 90 38 72 C40 52 60 36 82 38 C94 22 122 16 140 27 C160 17 190 25 198 45 C218 50 230 74 222 94 C230 112 216 132 196 132 C188 146 168 150 154 142 C144 152 124 154 114 144 C104 152 84 151 77 139 C60 142 46 132 52 118 Z";
const CEREBELLUM = "M150 142 C156 160 180 164 194 152 C204 143 200 132 196 132";
const STEM = "M138 146 C140 160 138 172 132 184";
const GYRI = [
  "M62 76 C76 66 92 70 98 58 C104 46 122 46 130 56",
  "M50 98 C66 94 76 102 92 92 C108 82 120 92 134 84 C148 76 160 84 172 76",
  "M70 122 C84 112 98 124 112 114 C126 104 140 116 156 106 C170 98 184 108 200 100",
  "M146 42 C152 56 168 52 176 62 C184 72 200 68 208 80",
  "M104 132 C112 124 124 130 132 124",
  "M150 30 C146 42 136 44 130 40",
];
/** network nodes inside the cerebrum (the "AI" layer) */
const NODES: [number, number][] = [
  [72, 86], [96, 74], [118, 62], [142, 70], [166, 60], [186, 82], [160, 96], [134, 100], [108, 104], [84, 108], [196, 108], [124, 128],
];
const LINKS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [3, 6], [6, 7], [7, 8], [8, 9], [9, 0], [1, 8], [2, 7], [5, 10], [6, 10], [7, 11], [8, 11], [4, 6],
];

export function HoloBrain({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 360 330" className={className} aria-hidden>
      <defs>
        <radialGradient id="mv-auth-core" cx="0.5" cy="0.45" r="0.6">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.38" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0.04" />
        </radialGradient>
        <linearGradient id="mv-auth-beam" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.34" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </linearGradient>
        <radialGradient id="mv-auth-floor">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.45" />
          <stop offset="0.6" stopColor="var(--primary)" stopOpacity="0.08" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="mv-auth-plane" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0" />
          <stop offset="0.5" stopColor="var(--primary)" stopOpacity="0.9" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </linearGradient>
        <clipPath id="mv-auth-clip">
          <path d={CEREBRUM} />
        </clipPath>
      </defs>

      {/* projector platform: glowing floor, concentric rings, light cone */}
      <ellipse cx="180" cy="292" rx="150" ry="30" fill="url(#mv-auth-floor)" />
      {[118, 92, 64].map((rx, i) => (
        <ellipse key={rx} cx="180" cy="292" rx={rx} ry={rx / 5} fill="none" stroke="var(--primary)" strokeOpacity={0.22 + i * 0.14} strokeWidth="1.2" strokeDasharray={i === 0 ? "3 6" : undefined} />
      ))}
      <path d="M116 292 L80 92 L280 92 L244 292 Z" fill="url(#mv-auth-beam)" />

      {/* the hologram */}
      <g className="mv-float">
        <g transform="translate(60 52)">
          <path d={CEREBRUM} fill="url(#mv-auth-core)" stroke="var(--primary)" strokeWidth="2" />
          <path d={CEREBELLUM} fill="none" stroke="var(--primary)" strokeWidth="2" strokeOpacity="0.85" />
          <path d={STEM} fill="none" stroke="var(--primary)" strokeWidth="2.4" strokeOpacity="0.7" strokeLinecap="round" />
          <g fill="none" stroke="var(--primary)" strokeOpacity="0.45" strokeWidth="1.3" strokeLinecap="round">
            {GYRI.map((d) => (
              <path key={d} d={d} />
            ))}
          </g>
          <g stroke="var(--foreground)" strokeOpacity="0.32" strokeWidth="0.9">
            {LINKS.map(([a, b]) => (
              <line key={`${a}-${b}`} x1={NODES[a][0]} y1={NODES[a][1]} x2={NODES[b][0]} y2={NODES[b][1]} />
            ))}
          </g>
          {NODES.map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r={i % 4 === 0 ? 3.4 : 2.3} fill={i % 4 === 0 ? "var(--primary)" : "var(--foreground)"} fillOpacity={i % 4 === 0 ? 1 : 0.55} />
          ))}
          {/* scan plane sweeping through the cerebrum */}
          <g clipPath="url(#mv-auth-clip)">
            <rect className="mv-scan" x="20" y="20" width="210" height="3" fill="url(#mv-auth-plane)" />
          </g>
        </g>
      </g>

      {/* floating labelled chips with leader lines */}
      {[
        { x: 8, y: 54, w: 104, label: "Segmentation", dot: [136, 118], delay: "-1.5s" },
        { x: 256, y: 132, w: 96, label: "Localisation", dot: [246, 162], delay: "-3.4s" },
        { x: 18, y: 214, w: 86, label: "Evidence", dot: [128, 196], delay: "-5.2s" },
      ].map((c) => (
        <g key={c.label} className="mv-float" style={{ animationDelay: c.delay }}>
          <path
            d={`M${c.x + c.w / 2} ${c.y + 22} L${c.dot[0]} ${c.dot[1]}`}
            stroke="var(--primary)"
            strokeOpacity="0.55"
            strokeWidth="1"
            strokeDasharray="3 3"
            fill="none"
          />
          <circle cx={c.dot[0]} cy={c.dot[1]} r="3.5" fill="var(--primary)" stroke="var(--card)" strokeWidth="1.5" />
          <rect x={c.x} y={c.y} width={c.w} height="22" rx="11" fill="var(--card)" fillOpacity="0.9" stroke="var(--primary)" strokeOpacity="0.45" />
          <circle cx={c.x + 12} cy={c.y + 11} r="3" fill="var(--primary)" />
          <text x={c.x + 21} y={c.y + 15} fontSize="10.5" fontWeight="600" fill="var(--foreground)" fillOpacity="0.85">
            {c.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

/** Isometric tile (top face + front edges), centred on (cx, cy). */
const tile = (cx: number, cy: number, w: number, d: number) => `M${cx} ${cy - d} L${cx + w} ${cy} L${cx} ${cy + d} L${cx - w} ${cy} Z`;
const tileEdge = (cx: number, cy: number, w: number, d: number, t: number) =>
  `M${cx - w} ${cy} L${cx} ${cy + d} L${cx + w} ${cy} L${cx + w} ${cy + t} L${cx} ${cy + d + t} L${cx - w} ${cy + t} Z`;

/** Registration: a floating access credential above three stacked onboarding tiles. */
export function CredentialArt({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 340 300" className={className} aria-hidden>
      <defs>
        <linearGradient id="mv-reg-face" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.5" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0.1" />
        </linearGradient>
        <linearGradient id="mv-reg-edge" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--extrude)" stopOpacity="0.95" />
          <stop offset="1" stopColor="var(--extrude)" stopOpacity="0.35" />
        </linearGradient>
        <linearGradient id="mv-reg-card" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--card)" />
          <stop offset="1" stopColor="var(--muted)" />
        </linearGradient>
        <radialGradient id="mv-reg-glow">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.4" />
          <stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx="170" cy="268" rx="140" ry="24" fill="url(#mv-reg-glow)" />
      {/* stacked tiles: register -> approval -> start */}
      {[
        { y: 238, o: 0.55 },
        { y: 206, o: 0.75 },
        { y: 174, o: 1 },
      ].map((t, i) => (
        <g key={t.y} className="mv-float" style={{ animationDelay: `${-i * 1.6}s`, opacity: t.o }}>
          <path d={tileEdge(170, t.y, 118 - i * 16, 34 - i * 4, 9)} fill="url(#mv-reg-edge)" />
          <path d={tile(170, t.y, 118 - i * 16, 34 - i * 4)} fill="url(#mv-reg-face)" stroke="var(--primary)" strokeOpacity="0.5" />
          <text x="170" y={t.y + 4} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--foreground)" fillOpacity="0.75">
            {["1 · Register", "2 · Approval", "3 · Start working"][i]}
          </text>
        </g>
      ))}
      {/* the credential */}
      <g className="mv-float" style={{ animationDelay: "-0.8s" }}>
        <g transform="translate(102 18) rotate(-6 68 60)">
          <rect x="4" y="10" width="136" height="104" rx="14" fill="var(--extrude)" opacity="0.55" />
          <rect width="136" height="104" rx="14" fill="url(#mv-reg-card)" stroke="var(--primary)" strokeOpacity="0.55" />
          <rect x="0.5" y="0.5" width="135" height="26" rx="13.5" fill="var(--primary)" fillOpacity="0.16" />
          <circle cx="16" cy="13.5" r="4.5" fill="var(--primary)" />
          <rect x="26" y="10.5" width="46" height="6" rx="3" fill="var(--foreground)" fillOpacity="0.35" />
          <circle cx="32" cy="58" r="16" fill="var(--primary)" fillOpacity="0.18" stroke="var(--primary)" strokeOpacity="0.7" />
          <circle cx="32" cy="53" r="6" fill="var(--primary)" fillOpacity="0.8" />
          <path d="M21 69 C24 62 40 62 43 69" fill="var(--primary)" fillOpacity="0.8" />
          {[44, 56, 68].map((y, i) => (
            <rect key={y} x="58" y={y} width={[58, 44, 50][i]} height="6" rx="3" fill="var(--foreground)" fillOpacity={0.34 - i * 0.07} />
          ))}
          <rect x="12" y="84" width="112" height="1" fill="var(--border)" />
          {/* shield check */}
          <g transform="translate(104 88)">
            <path d="M10 0 L20 4 L20 11 C20 17 15 21 10 23 C5 21 0 17 0 11 L0 4 Z" fill="var(--primary)" />
            <path d="M5.5 11.5 L9 15 L15 8" fill="none" stroke="var(--primary-foreground)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          </g>
        </g>
      </g>
    </svg>
  );
}
