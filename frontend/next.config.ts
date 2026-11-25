import type { NextConfig } from "next";

// All /api/* calls are proxied to the FastAPI backend so that the session cookie is
// first-party (SameSite=Strict) and the browser never talks to the backend directly.
const API_URL = process.env.MEDVISION_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  output: "standalone",
  poweredByHeader: false,
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" },
    },
  },
  experimental: {
    proxyTimeout: 10 * 60 * 1000, // large DICOM uploads
    // With a proxy (src/proxy.ts) configured, Next buffers request bodies and silently truncates them at 10 MB,
    // which broke browser uploads of PET/CT volumes. Match the backend limit (MEDVISION_MAX_UPLOAD_MB = 1024).
    proxyClientMaxBodySize: "1gb",
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Frame-Options", value: "DENY" },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
        ],
      },
    ];
  },
};

export default nextConfig;
