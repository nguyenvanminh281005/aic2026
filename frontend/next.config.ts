import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: 'standalone',
  // Note: allowedDevOrigins has been removed as it's not a valid config option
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
