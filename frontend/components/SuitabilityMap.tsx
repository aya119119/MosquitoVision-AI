"use client";

import { useEffect, useMemo, useState } from "react";
import { CellMap, CellStyle } from "@/components/BaseMap";
import { API_URL } from "@/lib/api";
import { Country, countryAt, loadCountries } from "@/lib/geo";
import { MONTH_NAMES, MONTHS, ramp, SuitabilityData } from "@/lib/suitability";

const SCORE = ["#F1EEE4", "#C9D8C5", "#7FA38A", "#2F6B55", "#163B32"];
const SPREAD = ["#F1EEE4", "#E6C9B6", "#C87958", "#8a4a30"];
type Layer = "score" | "spread";
const EXTRAPOLATION_LIMIT = 0.2;

function mean(values: (number | null)[]): number | null {
  const v = values.filter((x): x is number => x !== null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

/** Twelve bars, one per month; the chosen month is dark. */
function Season({ values, month, onPick }: { values: (number | null)[]; month: number; onPick: (m: number) => void }) {
  const top = Math.max(0.05, ...values.filter((v): v is number => v !== null));
  return (
    <div className="flex h-32 items-end gap-1.5" role="img" aria-label="Suitability month by month">
      {values.map((v, m) => (
        <button key={m} type="button" onClick={() => onPick(m + 1)} className="flex flex-1 flex-col items-center gap-1"
          aria-label={`${MONTH_NAMES[m]}: ${v === null ? "no value" : v.toFixed(2)}`}>
          <span className={`w-full rounded-t ${m + 1 === month ? "bg-forest" : "bg-sage/70 hover:bg-sage"}`}
            style={{ height: `${Math.round(100 * (v ?? 0) / top)}px` }} />
          <span className={`text-[10px] ${m + 1 === month ? "font-semibold text-ink" : "text-ink/50"}`}>{MONTHS[m][0]}</span>
        </button>
      ))}
    </div>
  );
}

export function SuitabilityMap() {
  const [data, setData] = useState<SuitabilityData | null>(null);
  const [countries, setCountries] = useState<Country[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [month, setMonth] = useState(new Date().getMonth() + 1);
  const [layer, setLayer] = useState<Layer>("score");
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [code, setCode] = useState<string>("");

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/api/suitability`).then(async (r) => {
        if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: string } | null)?.detail ?? `Request failed (${r.status}).`);
        return (await r.json()) as SuitabilityData;
      }),
      loadCountries(),
    ]).then(([d, c]) => { setData(d); setCountries(c); }).catch((e: Error) => setError(`${e.message} Is the Python API running?`));
  }, []);

  useEffect(() => {                                    // play the seasons
    if (!playing) return;
    const t = window.setInterval(() => setMonth((m) => (m % 12) + 1), 1200);
    return () => window.clearInterval(t);
  }, [playing]);

  const genus = useMemo(() => Object.keys(data?.genera ?? {}).find((g) => data!.genera[g].months) ?? null, [data]);
  const withheld = useMemo(() => Object.entries(data?.genera ?? {}).filter(([, v]) => v.maps_withheld), [data]);
  const g = genus ? data!.genera[genus] : null;
  const cells = useMemo(() => (data?.cells ?? []).map((c) => [c[0], c[1]] as [number, number]), [data]);
  const layerData = g?.months?.[String(month)];
  const areaSeason = useMemo(() => Array.from({ length: 12 }, (_, m) => mean(g?.months?.[String(m + 1)]?.score ?? [])), [g]);
  const peak = areaSeason.reduce<number>((best, v, m) => (v !== null && v > (areaSeason[best] ?? -1) ? m : best), 0);
  const focus = useMemo(() => {
    const c = countries.find((x) => x.code === code);
    return c ? [[c.bbox[1], c.bbox[0]], [c.bbox[3], c.bbox[2]]] as [[number, number], [number, number]] : null;
  }, [countries, code]);

  if (error) return <p className="mt-8 rounded-2xl border border-line bg-white p-5 text-ink/80">{error}</p>;
  if (!data) return <p className="mt-8 text-ink/60">Loading results…</p>;
  if (!g || !genus) return <p className="mt-8 rounded-2xl bg-sand p-5 text-ink/80">No suitability model passed its checks, so no map is shown.</p>;

  const styleOf = (i: number): CellStyle => {
    const v = layerData?.[layer][i] ?? null;
    if (v === null) return { fill: "#E5E1D6", opacity: 0.08 };
    const faded = (layerData?.extrapolated[i] ?? 0) > EXTRAPOLATION_LIMIT;
    return { fill: layer === "score" ? ramp(SCORE, v) : ramp(SPREAD, v / 0.25), opacity: faded ? 0.15 : 0.48 };
  };
  const tooltipOf = (i: number) => {
    const [lat, lon] = cells[i];
    const v = layerData?.[layer][i];
    return `${countryAt(lon, lat, countries)?.name ?? "Coast / sea"} · ${lat.toFixed(2)}°, ${lon.toFixed(2)}°<br>` +
      (v === null || v === undefined ? "no value" : `${layer === "score" ? "suitability" : "uncertainty"} ${v.toFixed(2)}`) +
      ((layerData?.extrapolated[i] ?? 0) > EXTRAPOLATION_LIMIT ? " · extrapolating" : "");
  };
  const sel = selected === null ? null : cells[selected];
  const selSeason = selected === null ? null : Array.from({ length: 12 }, (_, m) => g.months?.[String(m + 1)]?.score[selected] ?? null);
  const v = selected === null ? null : layerData?.score[selected] ?? null;
  const rank = v === null ? null : Math.round(100 * (layerData?.score ?? []).filter((x): x is number => x !== null && x < v).length /
    Math.max(1, (layerData?.score ?? []).filter((x) => x !== null).length));
  const extra = selected === null ? null : layerData?.extrapolated[selected] ?? null;
  const reliable = g.reliability.level === "supported";
  const validation = g.validation;

  return (
    <div className="mt-8 space-y-8">
      {/* ------------------------------------------------------------ how to read it */}
      <div className="grid gap-4 md:grid-cols-3">
        <div className="rounded-3xl bg-white p-5 ring-1 ring-line">
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-forest">What it shows</p>
          <p className="mt-2 text-sm leading-6 text-ink/80">For each 50 km square and month: how much the usual weather resembles the
            weather where {genus} was recorded, compared with where other mosquitoes were recorded. Darker green = more similar.</p>
        </div>
        <div className="rounded-3xl bg-white p-5 ring-1 ring-line">
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-[#8a4a30]">What it is not</p>
          <p className="mt-2 text-sm leading-6 text-ink/80">Not where {genus} is, not how many, not a disease risk and not a forecast. It
            averages the weather of 2016–2025 for each month.</p>
        </div>
        <div className={`rounded-3xl p-5 ${reliable ? "bg-mint/70" : "bg-terracotta/10"}`}>
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-forest">How reliable · {g.reliability.label}</p>
          <p className="mt-2 text-sm leading-6 text-ink/80">{g.reliability.reasons.join(" ")} Its advantage over a map of
            &quot;where people record mosquitoes&quot; is small, so read it as a broad pattern.</p>
        </div>
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_23rem]">
        {/* ------------------------------------------------------------ map */}
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center gap-3">
            <div role="radiogroup" aria-label="Show" className="flex gap-1 rounded-2xl bg-sand p-1">
              {([["score", "Suitability"], ["spread", "Uncertainty"]] as const).map(([id, label]) => (
                <button key={id} type="button" role="radio" aria-checked={layer === id} onClick={() => setLayer(id)}
                  className={`rounded-xl px-3 py-1.5 text-sm ${layer === id ? "bg-white font-semibold text-forest shadow-sm" : "text-ink/70"}`}>{label}</button>
              ))}
            </div>
            <select value={code} onChange={(e) => setCode(e.currentTarget.value)} aria-label="Zoom to a country"
              className="rounded-xl border border-line bg-white px-3 py-2 text-sm">
              <option value="">Whole study area</option>
              {countries.map((c) => <option key={c.code} value={c.code}>{c.name}</option>)}
            </select>
          </div>
          <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-white px-4 py-3 ring-1 ring-line">
            <button type="button" onClick={() => setPlaying((p) => !p)} aria-pressed={playing}
              className="rounded-full bg-forest px-4 py-1.5 text-sm font-semibold text-paper">{playing ? "Pause" : "Play the year"}</button>
            <input type="range" min={1} max={12} value={month} onChange={(e) => { setPlaying(false); setMonth(Number(e.currentTarget.value)); }}
              aria-label="Month" className="min-w-0 flex-1 accent-forest" />
            <b className="w-24 text-ink">{MONTH_NAMES[month - 1]}</b>
          </div>
          <div className="overflow-hidden rounded-3xl border border-line">
            <CellMap cells={cells} cellDeg={data.cell_deg} styleOf={styleOf} tooltipOf={tooltipOf} version={`${layer}-${month}-${countries.length}`}
              selected={selected} onSelect={setSelected} focus={focus} className="h-[min(65vh,36rem)] w-full" />
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs text-ink/70">
            <span>{layer === "score" ? "less similar" : "models agree"}</span>
            <span className="h-2.5 w-40 rounded" style={{ background: `linear-gradient(90deg, ${(layer === "score" ? SCORE : SPREAD).join(",")})` }} />
            <span>{layer === "score" ? "more similar" : "models disagree"}</span>
            <span className="ml-2">Faded squares: the weather there is outside what the model learnt from (extrapolation).</span>
          </div>
        </div>

        {/* ------------------------------------------------------------ side panel */}
        <aside className="space-y-4">
          <div className="rounded-3xl bg-white p-5 ring-1 ring-line">
            {sel && selSeason ? (
              <>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.16em] text-forest">{countryAt(sel[1], sel[0], countries)?.name ?? "Selected place"}</p>
                    <p className="text-lg font-semibold text-ink">{sel[0].toFixed(2)}°, {sel[1].toFixed(2)}°</p>
                  </div>
                  <button type="button" onClick={() => setSelected(null)} className="rounded-full border border-line px-3 py-1 text-sm" aria-label="Close">✕</button>
                </div>
                <p className="mt-3 text-sm leading-6 text-ink/80">In {MONTH_NAMES[month - 1]}:{" "}
                  {v === null ? "no value (climate data missing)." : <>score <b>{v.toFixed(2)}</b>, higher than <b>{rank}%</b> of the area.</>}
                  {extra !== null && extra > EXTRAPOLATION_LIMIT && <span className="text-[#8a4a30]"> The model is extrapolating here.</span>}</p>
                <p className="mt-4 text-xs font-semibold text-ink/60">Month by month (click a bar)</p>
                <div className="mt-2"><Season values={selSeason} month={month} onPick={(m) => { setPlaying(false); setMonth(m); }} /></div>
                <a href={`/explore?layer=priority`} className="mt-4 inline-block text-sm font-semibold text-forest">See records, weather and priority →</a>
              </>
            ) : (
              <>
                <p className="text-xs font-semibold uppercase tracking-[0.16em] text-forest">Whole study area</p>
                <p className="mt-1 text-sm leading-6 text-ink/80">Average suitability peaks in <b>{MONTH_NAMES[peak]}</b>. Click a square on the
                  map to see its own year.</p>
                <div className="mt-3"><Season values={areaSeason} month={month} onPick={(m) => { setPlaying(false); setMonth(m); }} /></div>
              </>
            )}
          </div>

          <details className="rounded-3xl bg-white p-5 ring-1 ring-line">
            <summary className="cursor-pointer text-sm font-semibold text-ink">How it was tested</summary>
            <ul className="mt-3 space-y-2 text-sm leading-6 text-ink/80">
              {validation.map((r) => (
                <li key={r.validation}>
                  <b>{r.validation === "spatial_blocks" ? "On regions it never saw" : `On later years (${r.validation.replace("years_after_", "after ")})`}:</b>{" "}
                  PR-AUC {r.climate_pr_auc.toFixed(2)} vs {r.month_only_pr_auc.toFixed(2)} (month only) and {r.location_only_pr_auc.toFixed(2)} (location
                  only) → {r.beats_both_baselines ? "beats both" : "does not beat both"}.
                </li>
              ))}
              <li>Changing the comparison data keeps the map broadly similar (rank correlation {g.background_sensitivity_rank_correlation}).</li>
            </ul>
          </details>
          <details className="rounded-3xl bg-white p-5 ring-1 ring-line">
            <summary className="cursor-pointer text-sm font-semibold text-ink">Limitations and data credits</summary>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-sm leading-6 text-ink/80">{data.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
            <p className="mt-2 text-xs text-ink/60">GBIF.org · NASA POWER · base map © OpenStreetMap contributors.</p>
          </details>
          {withheld.map(([name, v]) => (
            <p key={name} className="rounded-2xl bg-sand px-4 py-3 text-xs leading-5 text-ink/70"><b>{name}:</b> {v.maps_withheld}</p>
          ))}
        </aside>
      </div>
    </div>
  );
}
