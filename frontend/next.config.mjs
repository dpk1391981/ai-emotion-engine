/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // A stamp per build: open pages compare it with the server's (/version) and offer to reload
  // when the app was rebuilt, so nobody keeps testing yesterday's code in an old tab.
  env: { AEE_BUILD: String(Date.now()) },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          // Only this app may use the camera/mic; nothing else is ever granted.
          { key: "Permissions-Policy", value: "camera=(self), microphone=(self), geolocation=()" },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "no-referrer" },
        ],
      },
      {
        // The model and WASM never change for a given install; cache them hard.
        source: "/mediapipe/:path*",
        headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }],
      },
    ];
  },
};

export default nextConfig;
