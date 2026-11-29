"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const primary = [
  { href: "/explore", label: "Explore" },
  { href: "/analyse", label: "Analyse" },
  { href: "/investigations", label: "Investigations" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/results", label: "Results" },
];
const secondary = [
  { href: "/expert", label: "Expert portal" },
  { href: "/masks", label: "Masks" },
  { href: "/predictions", label: "Suitability maps" },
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
          <span className={`grid h-9 w-9 place-items-center rounded-xl ${dark ? "bg-mint text-evergreen" : "bg-forest text-paper"}`}>
            <svg viewBox="0 0 24 24" className="h-5 w-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6">
              <circle cx="12" cy="12" r="8.5" /><path d="M3.5 12h17M12 3.5c2.6 2.7 2.6 14.3 0 17M12 3.5c-2.6 2.7-2.6 14.3 0 17" />
            </svg>
          </span>
          <span className={`text-sm font-semibold tracking-tight ${dark ? "text-paper" : "text-ink"}`}>MosquitoVision AI</span>
        </Link>
        <nav className="hidden items-center gap-1 lg:flex" aria-label="Main navigation">
          {primary.map((l) => <Link key={l.href} href={l.href} className={link(l.href)}>{l.label}</Link>)}
          <span className={`mx-2 h-5 w-px ${dark ? "bg-sage/20" : "bg-line"}`} />
          {secondary.map((l) => <Link key={l.href} href={l.href} className={link(l.href)}>{l.label}</Link>)}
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
