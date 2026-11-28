import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Artificial Emotion Engine",
  description: "Real-time perception of expressive signals and an emotionally expressive AI",
  applicationName: "Arjun · AEE",
  manifest: "/manifest.webmanifest",
  // "Add to Home Screen" opens it full screen, like a native call app.
  appleWebApp: { capable: true, title: "Arjun", statusBarStyle: "black-translucent" },
  formatDetection: { telephone: false },
};

export const viewport: Viewport = {
  themeColor: "#0b0f17",
  width: "device-width",
  initialScale: 1,
  maximumScale: 1, // no accidental zoom while tapping call controls
  interactiveWidget: "resizes-content", // the chat box stays above the keyboard
  viewportFit: "cover", // full screen on phones with notches; safe areas are padded in CSS
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
