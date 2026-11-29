"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { CellMap, CellStyle } from "@/components/BaseMap";
import { DataKey } from "@/components/DataBadge";
import { EnvironmentPanel } from "@/components/EnvironmentPanel";
import { API_URL, Prediction } from "@/lib/api";
import { Country, countryAt, loadCountries } from "@/lib/geo";
import {
  cellKey, CellRecords, COVERAGE_STYLE, ExploreContext, MONTHS, Priorities, PRIORITY_STYLE, PriorityCell, ramp,
  SuitabilityData,
} from "@/lib/suitability";

type Layer = "priority" | "coverage" | "records" | "score" | "spread";
const LAYERS: { id: Layer; label: string; help: string; needsModel?: boolean }[] = [
  { id: "priority", label: "Where to look next", help: "Relative investigation priority from nearby records." },
  { id: "coverage", label: "How well surveyed", help: "What is known here; hatched = no information (not absence)." },
  { id: "records", label: "Past records", help: "Months with a GBIF record of this genus, 2000–2025." },
  { id: "score", label: "Suitability", help: "How much the weather resembles recorded places (Aedes model).", needsModel: true },
  { id: "spread", label: "Model uncertainty", help: "How much the five model versions disagree.", needsModel: true },
];
const firstLayer = (v: string | null): Layer =>
  v === "gaps" ? "priority" : (LAYERS.some((l) => l.id === v) ? (v as Layer) : "priority");
const SCORE = ["#F1EEE4", "#C9D8C5", "#7FA38A", "#2F6B55", "#163B32"];
const SPREAD = ["#F1EEE4", "#E6C9B6", "#C87958", "#8a4a30"];
const RECORDS = ["#DCEBDD", "#A8BFA5", "#5E8B74", "#163B32"];
const EXTRAPOLATION_LIMIT = 0.2;
const GENERA = ["Aedes", "Culex", "Anopheles"];

export function ExploreMap() {
  const params = useSearchParams();
  const router = useRouter();
  const [data, setData] = useState<SuitabilityData | null>(null);
  const [context, setContext] = useState<ExploreContext | null>(null);
  const [countries, setCountries] = useState<Country[]>([]);
  const [observations, setObservations] = useState<Prediction[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [genus, setGenus] = useState(params.get("genus") ?? "Aedes");
  const [month, setMonth] = useState(new Date().getMonth() + 1);
  const [layer, setLayer] = useState<Layer>(firstLayer(params.get("layer")));
  const [prio, setPrio] = useState<Priorities | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [code, setCode] = useState<string | null>(params.get("country"));
  const [showObs, setShowObs] = useState(true);

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/api/suitability`).then(async (r) => {
        if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: string } | null)?.detail ?? `API error ${r.status}`);
        return (await r.json()) as SuitabilityData;
      }),
      fetch(`${API_URL}/api/explore/context`).then((r) => (r.ok ? (r.json() as Promise<ExploreContext>) : null)),
      loadCountries(),
      fetch(`${API_URL}/api/observations`).then((r) => (r.ok ? r.json() : { items: [] })) as Promise<{ items: Prediction[] }>,
    ]).then(([d, c, k, o]) => { setData(d); setContext(c); setCountries(k); setObservations(o.items); })
      .catch((e: Error) => setError(`${e.message} Is the Python API running?`));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setPrio(null);
    fetch(`${API_URL}/api/surveillance/priorities?genus=${genus}`)
      .then((r) => (r.ok ? (r.json() as Promise<Priorities>) : null))
      .then((d) => !cancelled && setPrio(d)).catch(() => !cancelled && setPrio(null));
    return () => { cancelled = true; };
  }, [genus]);

  const g = data?.genera[genus];
  const hasModel = !!g?.months;
  useEffect(() => { if (!hasModel && (layer === "score" || layer === "spread")) setLayer("priority"); }, [hasModel, layer]);
  const values = g?.months?.[String(month)];

  const cells = useMemo(() => (data?.cells ?? []).map((c) => [c[0], c[1]] as [number, number]), [data]);
  const recordsByCell = useMemo(() => {
    const m = new Map<string, CellRecords>();
    context?.records.forEach((r) => m.set(cellKey(r.lat, r.lon), r));
    return m;
  }, [context]);
  const prioByCell = useMemo(() => {
    const m = new Map<string, PriorityCell>();
    prio?.cells.forEach((c) => m.set(cellKey(c.lat, c.lon), c));
    return m;
  }, [prio]);
  const ranked = useMemo(() => (prio?.cells ?? []).filter((c) => c.category === "high" || c.category === "moderate")
    .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)), [prio]);

  const styleOf = (i: number): CellStyle => {
    const [lat, lon] = cells[i] ?? [0, 0];
    const key = cellKey(lat, lon);
    if (layer === "priority" || layer === "coverage") {
      const p = prioByCell.get(key);
      if (!p) return { fill: "#E5E1D6", opacity: 0.15 };
      const color = layer === "priority" ? PRIORITY_STYLE[p.category].color : COVERAGE_STYLE[p.coverage].color;
      if (color.startsWith("url")) return { fill: "#B9B2A2", opacity: 0.12, dashed: true };
      const quiet = layer === "priority" && p.category === "low";
      return { fill: color, opacity: quiet ? 0.12 : 0.45 };
    }
    if (layer === "records") {
      const rec = recordsByCell.get(key);
      const n = rec ? (rec as unknown as Record<string, number>)[genus] : 0;
      return n ? { fill: ramp(RECORDS, Math.log1p(n) / Math.log1p(60)), opacity: 0.5 } : { fill: "#E5E1D6", opacity: 0.05 };
    }
    const faded = (values?.extrapolated[i] ?? 0) > EXTRAPOLATION_LIMIT;
    if (layer === "spread") {
      const v = values?.spread[i] ?? null;
      return v === null ? { fill: "#E5E1D6", opacity: 0.1 } : { fill: ramp(SPREAD, v / 0.25), opacity: faded ? 0.15 : 0.45 };
    }
    const s = values?.score[i] ?? null;
    return s === null ? { fill: "#E5E1D6", opacity: 0.1 } : { fill: ramp(SCORE, s), opacity: faded ? 0.15 : 0.45 };
  };

  const tooltipOf = (i: number) => {
    const [lat, lon] = cells[i];
    const place = `${countryAt(lon, lat, countries)?.name ?? "Coast / sea"} · ${lat.toFixed(2)}°, ${lon.toFixed(2)}°`;
    const p = prioByCell.get(cellKey(lat, lon));
    if (layer === "priority" && p) return `${place}<br><b>${PRIORITY_STYLE[p.category].label}</b>${p.rank ? ` (#${p.rank})` : ""}`;
    if (layer === "coverage" && p) return `${place}<br><b>${COVERAGE_STYLE[p.coverage].label}</b>`;
    if (layer === "records") {
      const rec = recordsByCell.get(cellKey(lat, lon));
      return `${place}<br>${rec ? `${(rec as unknown as Record<string, number>)[genus]} month(s) with ${genus}` : "no record"}`;
    }
    const v = values?.[layer === "spread" ? "spread" : "score"][i];
    return `${place}<br>${v === null || v === undefined ? "no value" : `${layer === "spread" ? "uncertainty" : "suitability"} ${v.toFixed(2)}`}`;
  };

  const focus = useMemo(() => {
    const c = countries.find((x) => x.code === code);
    if (!c) return null;
    const [x0, y0, x1, y1] = c.bbox;
    return [[y0, x0], [y1, x1]] as [[number, number], [number, number]];
  }, [countries, code]);

  const markers = useMemo(() => (showObs ? observations : [])
    .filter((o) => o.latitude !== null && o.longitude !== null && o.decision !== "rejected")
    .map((o) => ({ lat: o.latitude!, lon: o.longitude!, color: o.decision ? "#163B32" : "#A8BFA5",
      label: `${o.decision ? "Expert-validated" : "AI observation (not verified)"}: ${o.verified_label ?? o.predicted_label}` })), [observations, showObs]);

  if (error) return <p className="mx-auto mt-10 max-w-3xl rounded-2xl border border-line bg-white p-6 text-ink/80">{error}</p>;
  if (!data || !g) return <p className="mt-16 text-center text-ink/60">Loading the map…</p>;

  const sel = selected === null ? null : data.cells[selected];
  const layerInfo = LAYERS.find((l) => l.id === layer)!;
  const legend = layer === "priority" ? PRIORITY_STYLE : layer === "coverage" ? COVERAGE_STYLE : null;

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_25rem]">
      <div className="min-w-0 space-y-4">
        {/* ------------------------------------------------------------ controls */}
        <div className="flex flex-wrap items-center gap-3">
          <div role="radiogroup" aria-label="Genus" className="flex gap-1 rounded-2xl bg-sand p-1">
            {GENERA.map((x) => (
              <button key={x} type="button" role="radio" aria-checked={genus === x} onClick={() => { setGenus(x); setSelected(null); }}
                className={`rounded-xl px-3 py-1.5 text-sm ${genus === x ? "bg-white font-semibold text-forest shadow-sm" : "text-ink/70"}`}>{x}</button>
            ))}
          </div>
          <select value={code ?? ""} onChange={(e) => { const v = e.currentTarget.value || null; setCode(v);
            router.replace(v ? `/explore?country=${v}` : "/explore", { scroll: false }); }}
            className="rounded-xl border border-line bg-white px-3 py-2 text-sm" aria-label="Zoom to a country">
            <option value="">Whole study area</option>
            {countries.map((c) => <option key={c.code} value={c.code}>{c.name}</option>)}
          </select>
        </div>
        <div role="radiogroup" aria-label="Map layer" className="flex flex-wrap gap-1">
          {LAYERS.filter((l) => !l.needsModel || hasModel).map((l) => (
            <button key={l.id} type="button" role="radio" aria-checked={layer === l.id} onClick={() => setLayer(l.id)}
              className={`rounded-full px-4 py-2 text-sm ${layer === l.id ? "bg-forest font-semibold text-paper" : "border border-line bg-white text-ink/80 hover:border-forest"}`}>
              {l.label}</button>
          ))}
        </div>
        {(layer === "score" || layer === "spread") && (
          <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-white px-4 py-2 text-sm">
            <span className="text-ink/60">Month</span>
            <input type="range" min={1} max={12} value={month} onChange={(e) => setMonth(Number(e.currentTarget.value))}
              aria-label="Month" className="w-48 accent-forest" />
            <b className="w-10 text-ink">{MONTHS[month - 1]}</b>
            <span className="text-xs text-ink/50">average weather of 2016–2025 · faded = the model is extrapolating</span>
          </div>
        )}

        {/* ------------------------------------------------------------ map */}
        <div className="overflow-hidden rounded-3xl border border-line">
          <CellMap cells={cells} cellDeg={data.cell_deg} styleOf={styleOf} tooltipOf={tooltipOf}
            version={`${layer}-${genus}-${month}-${prio?.inputs_hash ?? ""}-${countries.length}`}
            selected={selected} onSelect={setSelected} focus={focus} markers={markers} />
        </div>

        {/* ------------------------------------------------------------ legend */}
        <div className="flex flex-wrap items-start justify-between gap-4 text-sm text-ink/80">
          <div>
            <p className="font-semibold text-ink">{layerInfo.label}</p>
            <p className="text-xs text-ink/60">{layerInfo.help}</p>
            {legend ? (
              <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
                {Object.entries(legend).map(([k, s]) => (
                  <li key={k} className="flex items-center gap-1.5 text-xs">
                    <span className="h-3 w-3 rounded-sm border border-line" style={{ background: s.color.startsWith("url")
                      ? "repeating-linear-gradient(45deg,#F3F0E8 0 2px,#B9B2A2 2px 3px)" : s.color }} />
                    {s.label}{prio ? ` · ${(layer === "priority" ? prio.counts : prio.coverage_counts)[k] ?? 0}` : ""}
                  </li>
                ))}
              </ul>
            ) : (
              <div className="mt-2 flex items-center gap-2 text-xs">
                <span>{layer === "spread" ? "agree" : layer === "records" ? "few" : "less similar"}</span>
                <span className="h-2.5 w-32 rounded" style={{ background: `linear-gradient(90deg, ${(layer === "spread" ? SPREAD : layer === "records" ? RECORDS : SCORE).join(",")})` }} />
                <span>{layer === "spread" ? "disagree" : layer === "records" ? "many" : "more similar"}</span>
              </div>
            )}
          </div>
          <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={showObs} className="accent-forest"
            onChange={(e) => setShowObs(e.currentTarget.checked)} /> Photo observations on the map ({markers.length})</label>
        </div>

        {g.maps_withheld && (layer === "priority" || layer === "coverage") && (
          <p className="rounded-2xl bg-sand px-4 py-3 text-sm leading-6 text-ink/80">{genus}: records and coverage only. {g.maps_withheld}</p>
        )}
        {layer === "priority" && prio?.evaluation && (
          <p className="rounded-2xl border border-line bg-white px-4 py-3 text-sm leading-6 text-ink/80">
            {prio.evaluation.status === "evaluated"
              ? <>Tested on past data: ranked with records up to {prio.evaluation.cutoff_year}, the top 10% of places held{" "}
                  <b>{Math.round(100 * (prio.evaluation.found_top10 ?? 0))}%</b> of the places where {genus} was first reported in{" "}
                  {prio.evaluation.label_window?.join("–")} (random: 10%). Relative priority, not presence or risk.</>
              : <>Not tested for {genus}: {prio.evaluation.reason}.</>}
          </p>
        )}
        <DataKey />
      </div>

      {/* ------------------------------------------------------------ side panel */}
      <div className="min-w-0">
        {sel && selected !== null ? (
          <EnvironmentPanel key={`${selected}-${genus}`} lat={sel[0]} lon={sel[1]} index={selected} genus={genus} month={month} result={g}
            country={countryAt(sel[1], sel[0], countries)?.name ?? null} records={recordsByCell.get(cellKey(sel[0], sel[1])) ?? null}
            drivers={context?.drivers[genus] ?? []} onClose={() => setSelected(null)} />
        ) : (
          <div className="rounded-3xl border border-line bg-white p-5">
            <p className="font-semibold text-ink">Where to look next for {genus}</p>
            <p className="mt-1 text-xs leading-5 text-ink/60">Click a place here or on the map to see its evidence, weather and field visits.</p>
            <ol className="mt-3 max-h-[30rem] space-y-1 overflow-auto pr-1">
              {ranked.slice(0, 30).map((c) => {
                const index = data.cells.findIndex((x) => cellKey(x[0], x[1]) === cellKey(c.lat, c.lon));
                return (
                  <li key={c.cell}>
                    <button type="button" onClick={() => setSelected(index >= 0 ? index : null)}
                      className="flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-sm hover:bg-paper">
                      <span className="flex min-w-0 items-center gap-2">
                        <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: PRIORITY_STYLE[c.category].color }} />
                        <span className="truncate">#{c.rank} {countryAt(c.lon, c.lat, countries)?.name ?? "Coast"} · {c.lat.toFixed(2)}°, {c.lon.toFixed(2)}°</span>
                      </span>
                      <span className="shrink-0 text-xs text-ink/50">{c.nearby_cells}/8 nearby</span>
                    </button>
                  </li>
                );
              })}
              {!prio && <li className="text-sm text-ink/50">Ranking places…</li>}
            </ol>
          </div>
        )}
      </div>
    </div>
  );
}
