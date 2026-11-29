"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { API_URL } from "@/lib/api";
import { Country, countryAt, loadCountries } from "@/lib/geo";
import { CellEvidence, Priorities, PRIORITY_STYLE } from "@/lib/suitability";

const GENERA = ["Aedes", "Culex", "Anopheles"];

/** The dashboard's main surveillance answer: where to look next for a genus, and why. */
export function PriorityPanel() {
  const [genus, setGenus] = useState("Aedes");
  const [data, setData] = useState<Priorities | null>(null);
  const [details, setDetails] = useState<Record<string, CellEvidence>>({});
  const [error, setError] = useState<string | null>(null);
  const [countries, setCountries] = useState<Country[]>([]);

  useEffect(() => { loadCountries().then(setCountries).catch(() => setCountries([])); }, []);

  useEffect(() => {
    let cancelled = false;
    setData(null); setDetails({}); setError(null);
    fetch(`${API_URL}/api/surveillance/priorities?genus=${genus}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(`The API answered ${r.status}.`);
        return (await r.json()) as Priorities;
      })
      .then(async (d) => {
        if (cancelled) return;
        setData(d);
        const top = d.cells.filter((c) => c.category === "high").sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).slice(0, 10);
        const found = await Promise.all(top.map((c) =>
          fetch(`${API_URL}/api/surveillance/cells/${c.cell}?genus=${genus}`).then((r) => (r.ok ? r.json() : null))));
        if (!cancelled) setDetails(Object.fromEntries(found.filter(Boolean).map((e: CellEvidence) => [e.cell, e])));
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [genus]);

  const top = (data?.cells ?? []).filter((c) => c.category === "high").sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).slice(0, 10);
  const ev = data?.evaluation;

  return (
    <section className="rounded-3xl border border-line bg-white p-6 sm:p-8" aria-label="Surveillance priorities">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Surveillance priorities</p>
          <h2 className="mt-2 text-2xl font-semibold text-ink">Where to look next for {genus}</h2>
        </div>
        <div role="radiogroup" aria-label="Genus" className="flex gap-1 rounded-2xl bg-sand p-1">
          {GENERA.map((g) => (
            <button key={g} type="button" role="radio" aria-checked={genus === g} onClick={() => setGenus(g)}
              className={`rounded-xl px-3 py-1.5 text-sm ${genus === g ? "bg-white font-semibold text-forest shadow-sm" : "text-ink/70"}`}>{g}</button>
          ))}
        </div>
      </div>

      {error && <p className="mt-4 text-sm text-[#8a4a30]">{error} Is the Python API running?</p>}
      {!data && !error && <p className="mt-4 text-sm text-ink/60">Ranking 1,926 places…</p>}

      {data && (
        <>
          <p className="mt-3 max-w-3xl text-sm leading-6 text-ink/70">
            Places (about 50 km each) ranked by recent {genus} records in the surrounding cells, where {genus} has not been
            recorded recently itself. A relative investigation priority, not presence or risk; no record does not mean absence.
          </p>
          {ev?.status === "evaluated" ? (
            <p className="mt-3 rounded-2xl bg-mint/60 px-4 py-3 text-sm leading-6 text-forest">
              <b>Tested on past data.</b> Ranked with records up to {ev.cutoff_year}, the top 10% of places held{" "}
              <b>{Math.round(100 * (ev.found_top10 ?? 0))}%</b> of the places where {genus} was first reported in{" "}
              {ev.label_window?.join("–")} (random ranking: 10%). Reports follow observers, so this measures where {genus} was
              reported next.</p>
          ) : ev ? (
            <p className="mt-3 rounded-2xl bg-sand px-4 py-3 text-sm leading-6 text-ink/80"><b>Not tested for {genus}:</b> {ev.reason}.</p>
          ) : null}

          <ol className="mt-5 divide-y divide-line">
            {top.map((c) => {
              const d = details[c.cell];
              return (
                <li key={c.cell} className="grid gap-2 py-3 sm:grid-cols-[3rem_1fr_auto] sm:items-start">
                  <span className="font-display text-xl text-forest">#{c.rank}</span>
                  <div className="min-w-0">
                    <p className="font-semibold text-ink">{countryAt(c.lon, c.lat, countries)?.name ?? "Coastal cell"}
                      <span className="ml-2 font-normal text-ink/60">{c.lat.toFixed(2)}°, {c.lon.toFixed(2)}°</span>
                      <span className="ml-2 rounded-full px-2 py-0.5 text-[11px] font-semibold text-paper"
                        style={{ background: PRIORITY_STYLE[c.category].color }}>high</span>
                      {c.verification_needed > 0 && <span className="ml-2 rounded-full bg-mint px-2 py-0.5 text-[11px] text-forest">
                        {c.verification_needed} awaiting expert</span>}</p>
                    <p className="mt-1 text-sm leading-6 text-ink/70">{d ? d.reasons.slice(0, 2).join(" ") : `${genus} recorded in ${c.nearby_cells} of 8 neighbouring cells.`}</p>
                    {d && d.warnings.length > 0 && <p className="text-xs leading-5 text-[#8a4a30]">⚠ {d.warnings[0]}</p>}
                  </div>
                  <Link href={`/investigations?cell=${encodeURIComponent(c.cell)}&genus=${genus}`}
                    className="whitespace-nowrap text-sm font-semibold text-forest">Plan a field visit →</Link>
                </li>
              );
            })}
          </ol>

          <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-sm text-ink/70">
            <span><b className="text-ink">{data.counts.high ?? 0}</b> high · <b className="text-ink">{data.counts.moderate ?? 0}</b> moderate priority</span>
            <span><b className="text-ink">{data.counts.known_recent_presence ?? 0}</b> places with recent {genus} records</span>
            <span><b className="text-ink">{data.coverage_counts.no_records ?? 0}</b> places with no mosquito record at all</span>
            <span><b className="text-ink">{data.platform.unverified_located}</b> AI observations awaiting experts (not counted)</span>
          </div>
          <Link href="/explore?layer=priority" className="mt-5 inline-flex rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper">
            Open the priority map</Link>
        </>
      )}
    </section>
  );
}
