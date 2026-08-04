import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: 'standalone',
  // Allow cross-origin dev requests
  experimental: {
    allowedDevOrigins: ['aic.nvming.id.vn', 'localhost', '127.0.0.1'],
  },
  images: {
    remotePatterns: [
      {
        protocol: 'http',
        hostname: 'localhost',
        port: '8000',
        pathname: '/frames/**',
      },
      {
        protocol: 'http',
        hostname: 'localhost',
        port: '8000',
        pathname: '/map-keyframes/**',
      },
      {
        protocol: 'https',
        hostname: 'be-aic.nvming.id.vn',
        pathname: '/frames/**',
      },
      {
        protocol: 'https',
        hostname: 'be-aic.nvming.id.vn',
        pathname: '/map-keyframes/**',
      },
      {
        protocol: 'https',
        hostname: 'be-aic.nvming.id.vn',
        pathname: '/flickr30k_images/**',
      },
    ],
  },
};

export default nextConfig;
