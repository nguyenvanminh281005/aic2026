import type { NextConfig } from "next";

/** Where the Next.js server reaches the API. Read at build time for production builds. */
const backendUrl = process.env.BACKEND_INTERNAL_URL || "http://localhost:8000";

const nextConfig: NextConfig = {
  output: "standalone",
  allowedDevOrigins: ["*.nvming.id.vn", "localhost:3000", "127.0.0.1:3000"],
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${backendUrl}/api/:path*` }];
  },
};

export default nextConfig;
