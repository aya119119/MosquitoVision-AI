"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { EarthGlobe, GlobeMarker } from "@/components/EarthGlobe";
import { API_URL } from "@/lib/api";
import { Country } from "@/lib/geo";

const STUDY = [["MA", "Morocco"], ["DZ", "Algeria"], ["TN", "Tunisia"], ["ES", "Spain"], ["PT", "Portugal"],
  ["FR", "France"], ["IT", "Italy"]];

export default function LandingPage() {
  const router = useRouter();
  const [markers, setMarkers] = useState<GlobeMarker[]>([]);
  const [recordsNote, setRecordsNote] = useState<string | null>(null);
  const [flyTo, setFlyTo] = useState<string | null>(null);
  const [leaving, setLeaving] = useState<string | null>(null);
  const [hover, setHover] = useState<Country | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/explore/context`)
      .then(async (r) => {
        if (!r.ok) throw new Error();
        const body = (await r.json()) as { records: { lat: number; lon: number; cell_months: number }[] };
        setMarkers(body.records.map((x) => ({ lat: x.lat, lon: x.lon, weight: x.cell_months })));
      })
      .catch(() => setRecordsNote("Record locations appear when the Python API is running."));
  }, []);

  const arrive = useCallback((country: Country) => {
    setLeaving(country.name);
    window.setTimeout(() => router.push(`/explore?country=${country.code}`), 450);
  }, [router]);

  return (
    <section className="relative isolate h-[calc(100svh-4.5rem)] min-h-[34rem] overflow-hidden bg-evergreen text-paper">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_70%_45%,#173f35_0%,#102923_55%,#0b1d18_100%)]" />
      <div className="absolute inset-0 lg:left-[30%]">
        <EarthGlobe markers={markers} onArrive={arrive} flyTo={flyTo} onHover={setHover} />
      </div>

      <div className="pointer-events-none relative z-10 flex h-full max-w-7xl flex-col justify-between px-5 py-8 sm:py-12 lg:mx-auto">
        <div className="pointer-events-auto max-w-md">
          <p className="text-xs font-semibold uppercase tracking-[0.24em] text-sage">MosquitoVision AI</p>
          <h1 className="mt-4 font-display text-4xl leading-[1.08] text-paper sm:text-5xl">
            See, understand and anticipate mosquitoes.</h1>
          <p className="mt-4 hidden max-w-sm leading-7 text-mint/80 sm:block">
            Choose a country on the globe to explore occurrence records, weather and environmental suitability.</p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link href="/dashboard" className="rounded-full bg-paper px-5 py-2.5 text-sm font-semibold text-evergreen hover:bg-mint">
              Skip to dashboard</Link>
            <Link href="/analyse" className="rounded-full border border-sage/50 px-5 py-2.5 text-sm font-semibold text-mint hover:bg-forest">
              Analyse a photo</Link>
          </div>
        </div>

        <div className="pointer-events-auto max-w-md space-y-3">
          <p className="text-xs uppercase tracking-[0.18em] text-sage">Fly to</p>
          <div className="flex flex-wrap gap-2">
            {STUDY.map(([code, name]) => (
              <button key={code} type="button" onClick={() => setFlyTo(code)}
                className={`rounded-full border px-3 py-1.5 text-sm ${hover?.code === code
                  ? "border-paper bg-paper/10 text-paper" : "border-sage/30 text-mint/90 hover:border-sage"}`}>
                {name}</button>
            ))}
          </div>
          <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-mint/70">
            <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full bg-terracotta" />
              GBIF mosquito records (historical, 2000–2025)</span>
            <span className="flex items-center gap-2"><span className="h-2.5 w-4 rounded border border-mint/70" />
              Study countries</span>
          </div>
          {recordsNote && <p className="text-xs text-mint/60">{recordsNote}</p>}
          <p className="hidden text-xs text-mint/50 sm:block">Drag to turn · scroll to zoom · click a country to enter</p>
        </div>
      </div>

      <div aria-live="polite"
        className={`pointer-events-none absolute inset-0 z-20 grid place-items-center bg-evergreen transition-opacity duration-500 ${leaving ? "opacity-100" : "opacity-0"}`}>
        {leaving && <p className="font-display text-2xl text-mint">Entering {leaving}…</p>}
      </div>
    </section>
  );
}
