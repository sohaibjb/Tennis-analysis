import type { Metadata } from "next";
import "@fontsource-variable/manrope/index.css";
import "@fontsource-variable/space-grotesk/index.css";
import "./globals.css";

const title = "RallyScope · Tennis analysis";
const description = "Review a tennis rally, replay shots, and compare movement on the court.";
const preview = {
  url: "https://rallyscope.vercel.app/rallyscope-preview.png",
  alt: "RallyScope tennis rally analysis with a ball path across the court",
};

export const metadata: Metadata = {
  title,
  description,
  openGraph: {
    type: "website",
    siteName: "RallyScope",
    title,
    description,
    images: [{ ...preview, width: 1200, height: 630, type: "image/png" }],
  },
  twitter: {
    card: "summary_large_image",
    title,
    description,
    images: [preview],
  },
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
