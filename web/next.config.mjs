// Next.js configuration for the F0 web panel.
// The browser only talks to this origin; /api/* is proxied to the FastAPI service.
// NOTE: in `output: "standalone"` mode rewrites are resolved at BUILD time, so
// API_URL must be set when running `next build` (see Dockerfile ARG API_URL).

const API_URL = process.env.API_URL || "http://localhost:8000";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  reactStrictMode: true,
  poweredByHeader: false,
  eslint: { ignoreDuringBuilds: true },
  // F1: media uploads and video streaming go through the /api rewrite proxy; the default
  // 30 s proxy timeout is too short for large uploads.
  experimental: { proxyTimeout: 30 * 60 * 1000 },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${API_URL}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
