import type { MetadataRoute } from "next";

/** Installable ("Add to Home Screen"): opens full screen in portrait, like a call app. */
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Arjun · Artificial Emotion Engine",
    short_name: "Arjun",
    description: "A video call with an emotionally expressive AI human.",
    start_url: "/",
    display: "standalone",
    orientation: "portrait",
    background_color: "#0b0f17",
    theme_color: "#0b0f17",
    icons: [{ src: "/icon.svg", sizes: "any", type: "image/svg+xml" }],
  };
}
