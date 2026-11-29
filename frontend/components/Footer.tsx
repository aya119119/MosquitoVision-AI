"use client";

import { usePathname } from "next/navigation";

export function Footer() {
  if (usePathname() === "/") return null; // the globe fills the first screen
  return (
    <footer className="border-t border-line px-5 py-6 text-center text-xs leading-5 text-ink/60">
      Research prototype · AI outputs and suitability estimates are not confirmed observations, diagnoses or
      calibrated probabilities.
    </footer>
  );
}
