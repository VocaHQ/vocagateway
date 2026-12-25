import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = {
  title: "VocaGateway",
  description: "Pair your phone, choose a speech model and test it on your own machine.",
  robots: { index: false, follow: false },
};

export const viewport: Viewport = { themeColor: "#f7f6f3", colorScheme: "light dark" };

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <link rel="icon" type="image/svg+xml" href="/assets/favicon-light.svg" id="favicon" />
        {/* Sets the theme before the first paint. */}
        {/* eslint-disable-next-line @next/next/no-sync-scripts */}
        <script src="/assets/theme-boot.js" />
      </head>
      <body>{children}</body>
    </html>
  );
}
