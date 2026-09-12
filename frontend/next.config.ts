import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: 'standalone',
  allowedDevOrigins: [
    'aic.nvming.id.vn',
    '*.nvming.id.vn',
    'localhost:3000',
    '127.0.0.1:3000',
  ],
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
        pathname: '/video-frame/**',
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
        pathname: '/video-frame/**',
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
