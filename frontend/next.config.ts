import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Another package-lock.json higher up on this machine confused Next.js about the project root.
  outputFileTracingRoot: path.join(__dirname),
};

export default nextConfig;
