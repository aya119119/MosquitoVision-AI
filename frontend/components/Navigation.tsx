import Link from "next/link";

const links = [
  { href: "/", label: "Overview" },
  { href: "/results", label: "Results" },
  { href: "/expert", label: "Expert portal" },
  { href: "/environment", label: "Environment" },
  { href: "/masks", label: "Masks" },
  { href: "/predictions", label: "Suitability" },
  { href: "/map", label: "Geography" },
  { href: "/about", label: "About & licenses" },
];

export function Navigation() {
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-paper/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-4">
        <Link href="/" className="flex items-center gap-3" aria-label="MosquitoVision home">
          <span className="grid h-10 w-10 place-items-center rounded-2xl bg-forest text-lg text-white">
            M
          </span>
          <span>
            <span className="block text-sm font-bold tracking-tight text-ink">
              MosquitoVision
            </span>
            <span className="block text-[11px] font-medium uppercase tracking-[0.16em] text-forest">
              Research platform
            </span>
          </span>
        </Link>
        <nav className="flex flex-wrap gap-1" aria-label="Main navigation">
          {links.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className="rounded-full px-3 py-2 text-sm font-medium text-slate-600 transition hover:bg-white hover:text-forest"
            >
              {link.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
