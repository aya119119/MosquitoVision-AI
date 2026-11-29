"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { CellMap } from "@/components/BaseMap";
import { API_URL } from "@/lib/api";
import { Country, countryAt, loadCountries } from "@/lib/geo";
import { Priorities } from "@/lib/suitability";

const GENERA = ["Aedes", "Culex", "Anopheles"];
const NO_CELLS: [number, number][] = [];

/** Dashboard block: the places to look at next for one genus, as a short list beside a small street map. */
export function PriorityPanel({ onCounts }: { onCounts?: (genus: string, high: number) => void }) {
  const [genus, setGenus] = useState("Aedes");
  const [data, setData] = useState<Priorities | null>(null);
  const [countries, setCountries] = useState<Country[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { loadCountries().then(setCountries).catch(() => setCountries([])); }, []);
  useEffect(() => {
    let cancelled = false;
    setData(null); setError(null);
    fetch(`${API_URL}/api/surveillance/priorities?genus=${genus}`)
      .then(async (r) => { if (!r.ok) throw new Error(`The API answered ${r.status}.`); return (await r.json()) as Priorities; })
      .then((d) => { if (!cancelled) { setData(d); onCounts?.(genus, d.counts.high ?? 0); } })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [genus, onCounts]);

  const top = useMemo(() => (data?.cells ?? []).filter((c) => c.category === "high")
    .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).slice(0, 8), [data]);
  const markers = useMemo(() => top.map((c) => ({ lat: c.lat, lon: c.lon, color: "#C87958",
    label: `#${c.rank} ${countryAt(c.lon, c.lat, countries)?.name ?? ""}` })), [top, countries]);
  const ev = data?.evaluation;

  return (
    <section className="rounded-3xl border border-line bg-white" aria-label="Surveillance priorities">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-6 py-4">
        <div>
          <h2 className="text-xl font-semibold text-ink">Where to look next</h2>
          <p className="text-xs text-ink/60">Places of about 50 km near recent records · relative priority, not presence or risk</p>
        </div>
        <div role="radiogroup" aria-label="Genus" className="flex gap-1 rounded-2xl bg-sand p-1">
          {GENERA.map((g) => (
            <button key={g} type="button" role="radio" aria-checked={genus === g} onClick={() => setGenus(g)}
              className={`rounded-xl px-3 py-1.5 text-sm ${genus === g ? "bg-white font-semibold text-forest shadow-sm" : "text-ink/70"}`}>{g}</button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="min-w-0 px-4 py-4 sm:px-6">
          {error && <p className="text-sm text-[#8a4a30]">{error} Is the Python API running?</p>}
          {!data && !error && <p className="text-sm text-ink/60">Ranking places…</p>}
          <ol className="divide-y divide-line">
            {top.map((c) => (
              <li key={c.cell} className="flex items-center gap-3 py-2.5">
                <span className="w-8 shrink-0 font-display text-lg text-forest">{c.rank}</span>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-semibold text-ink">{countryAt(c.lon, c.lat, countries)?.name ?? "Coastal area"}
                    <span className="ml-2 font-normal text-ink/50">{c.lat.toFixed(2)}°, {c.lon.toFixed(2)}°</span></p>
                  <p className="truncate text-xs text-ink/60">{genus} in {c.nearby_cells} of 8 surrounding squares ·{" "}
                    {c.effort_cell_months === 0 ? "never surveyed here" : `${c.effort_cell_months} month(s) of records here`}
                    {c.verification_needed > 0 ? ` · ${c.verification_needed} awaiting an expert` : ""}</p>
                </div>
                <Link href={`/investigations?cell=${encodeURIComponent(c.cell)}&genus=${genus}`}
                  className="shrink-0 rounded-full border border-forest px-3 py-1 text-xs font-semibold text-forest hover:bg-mint">Plan visit</Link>
              </li>
            ))}
          </ol>
          {ev && (
            <p className="mt-3 text-xs leading-5 text-ink/60">
              {ev.status === "evaluated"
                ? <>✓ Tested on past data: the top 10% held {Math.round(100 * (ev.found_top10 ?? 0))}% of the places where {genus} was first
                    reported in {ev.label_window?.join("–")} (random: 10%).</>
                : <>Not tested for {genus}: {ev.reason}.</>}
            </p>
          )}
        </div>
        <div className="border-t border-line p-3 lg:border-l lg:border-t-0">
          <div className="overflow-hidden rounded-2xl">
            <CellMap cells={NO_CELLS} cellDeg={0.5} styleOf={() => ({ fill: "#fff", opacity: 0 })} version="none" selected={null}
              onSelect={() => undefined} markers={markers} className="h-72 w-full lg:h-full lg:min-h-[22rem]" />
          </div>
          <Link href={`/explore?layer=priority&genus=${genus}`} className="mt-2 block text-center text-sm font-semibold text-forest">
            Open the full map →</Link>
        </div>
      </div>
    </section>
  );
}
