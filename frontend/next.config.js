/** @type {import('next').NextConfig} */
const upstream = process.env.API_UPSTREAM || "http://localhost:8000";

const nextConfig = {
  output: "standalone",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${upstream}/:path*` }];
  },
};

module.exports = nextConfig;
