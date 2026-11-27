import type { Metadata } from "next";
import { Navigation } from "@/components/Navigation";
import "./globals.css";

export const metadata: Metadata = {
  title: "MosquitoVision AI",
  description:
    "Local research prototype for mosquito visual and environmental intelligence.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-paper text-ink antialiased">
        <Navigation />
        <main>{children}</main>
        <footer className="border-t border-line px-5 py-6 text-center text-xs leading-5 text-slate-500">
          Research prototype · AI predictions are not confirmed observations,
          diagnoses, or calibrated probabilities.
        </footer>
      </body>
    </html>
  );
}
