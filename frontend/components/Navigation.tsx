"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Logo } from "@/components/Logo";

const primary = [
  { href: "/plan", label: "Plan" },
  { href: "/explore", label: "Map" },
  { href: "/investigations", label: "Field visits" },
  { href: "/dashboard", label: "Dashboard" },
];
const secondary = [
  { href: "/predictions", label: "Seasons" },
  { href: "/analyse", label: "Photo check" },
  { href: "/expert", label: "Expert portal" },
  { href: "/results", label: "Results" },
  { href: "/about", label: "About & licences" },
];

export function Navigation() {
  const path = usePathname();
  const dark = path === "/";
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [path]);

  const link = (href: string) => {
    const active = href === path || (href !== "/" && path.startsWith(href));
    return `rounded-full px-3 py-2 text-sm font-medium transition ${dark
      ? active ? "bg-paper/10 text-paper" : "text-mint/80 hover:bg-paper/10 hover:text-paper"
      : active ? "bg-mint text-forest" : "text-ink/70 hover:bg-white hover:text-forest"}`;
  };

  return (
    <header className={`sticky top-0 z-30 border-b backdrop-blur ${dark ? "border-sage/10 bg-evergreen/95" : "border-line bg-paper/95"}`}>
      <div className="mx-auto flex h-[4.5rem] max-w-7xl items-center justify-between gap-4 px-5">
        <Link href="/" className="flex items-center gap-3" aria-label="MosquitoVision home: the globe">
          <Logo className="h-9 w-9 shrink-0" />
          <span className={`text-sm font-semibold tracking-tight ${dark ? "text-paper" : "text-ink"}`}>MosquitoVision AI</span>
        </Link>
        <nav className="hidden items-center gap-1 lg:flex" aria-label="Main navigation">
          {primary.map((l) => <Link key={l.href} href={l.href} className={link(l.href)}>{l.label}</Link>)}
          <details className="relative" key={path}>
            <summary className={`${link("/__more")} cursor-pointer list-none`}>More ▾</summary>
            <div className={`absolute right-0 mt-2 grid w-48 gap-1 rounded-2xl border p-2 shadow-card ${dark ? "border-sage/20 bg-evergreen" : "border-line bg-paper"}`}>
              {secondary.map((l) => <Link key={l.href} href={l.href} className={link(l.href)}>{l.label}</Link>)}
            </div>
          </details>
        </nav>
        <button type="button" className={`rounded-full border px-4 py-2 text-sm lg:hidden ${dark ? "border-sage/30 text-mint" : "border-line text-ink"}`}
          aria-expanded={open} aria-controls="mobile-menu" onClick={() => setOpen((v) => !v)}>
          {open ? "Close" : "Menu"}</button>
      </div>
      {open && (
        <nav id="mobile-menu" aria-label="Main navigation" className={`grid gap-1 border-t px-5 py-3 lg:hidden ${dark ? "border-sage/10" : "border-line"}`}>
          {[...primary, ...secondary].map((l) => <Link key={l.href} href={l.href} className={link(l.href)}>{l.label}</Link>)}
        </nav>
      )}
    </header>
  );
}
