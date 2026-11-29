"use client";

import { useEffect, useMemo, useState } from "react";
import { API_URL } from "@/lib/api";

/** Shape of reports/environmental_evaluation/suitability_v1/suitability.json (written by prediction/pipeline.py). */
interface MonthLayer {
  score: (number | null)[];
  spread: (number | null)[];
  extrapolated: (number | null)[];
}
interface ValidationRow {
  validation: string;
  prevalence: number;
  climate_pr_auc: number;
  month_only_pr_auc: number;
  location_only_pr_auc: number;
  beats_both_baselines: boolean;
}
interface Reliability {
  level: "supported" | "weak" | "not_reliable";
  label: string;
  reasons: string[];
}
interface SuitabilityData {
  info: Record<string, string | number>;
  cell_deg: number;
  cells: [number, number, number][]; // lat, lon, sampled (1 = has GBIF records)
  genera: Record<string, { model: string; months?: Record<string, MonthLayer>; validation: ValidationRow[];
    background_sensitivity_rank_correlation: number | null; reliability: Reliability; maps_withheld?: string }>;
  not_modelled: Record<string, string>;
  coastline: [number, number][][];
  caveats: string[];
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
// viridis stops: perceptually even and readable for colour-blind viewers
const VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
type Layer = "score" | "spread";
const LEVEL_ORDER: Reliability["level"][] = ["supported", "weak", "not_reliable"];
const LEVEL_STYLE: Record<Reliability["level"], string> = {
  supported: "border-line bg-white text-slate-700",
  weak: "border-amber-300 bg-amber-50 text-amber-900",
  not_reliable: "border-red-300 bg-red-50 text-red-800",
};

function colour(value: number, max: number): string {
  const t = Math.max(0, Math.min(1, value / max)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t));
  const mix = (a: string, b: string, k: number) => {
    const pa = parseInt(a.slice(1), 16), pb = parseInt(b.slice(1), 16);
    const ch = (s: number) => Math.round(((pa >> s) & 255) * (1 - k) + ((pb >> s) & 255) * k);
    return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
  };
  return mix(VIRIDIS[i], VIRIDIS[i + 1], t - i);
}

export function SuitabilityMap() {
  const [data, setData] = useState<SuitabilityData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [genus, setGenus] = useState("");
  const [month, setMonth] = useState(7);
  const [layer, setLayer] = useState<Layer>("score");
  const [showSampled, setShowSampled] = useState(true);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/suitability`)
      .then(async (r) => {
        if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: string } | null)?.detail
          ?? `Request failed (${r.status}).`);
        return (await r.json()) as SuitabilityData;
      })
      .then((d) => {
        const rank = (name: string) => LEVEL_ORDER.indexOf(d.genera[name].reliability.level);
        setData(d);
        setGenus(Object.keys(d.genera).filter((n) => d.genera[n].months).sort((a, b) => rank(a) - rank(b))[0] ?? "");
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const view = useMemo(() => {
    if (!data || data.cells.length === 0) return null;
    const lats = data.cells.map((c) => c[0]), lons = data.cells.map((c) => c[1]);
    const pad = data.cell_deg;
    const lonMin = Math.min(...lons) - pad, lonMax = Math.max(...lons) + pad;
    const latMin = Math.min(...lats) - pad, latMax = Math.max(...lats) + pad;
    // simple equirectangular projection, stretched by 1/cos(latitude) so shapes are not squashed
    const k = 1 / Math.cos((((latMin + latMax) / 2) * Math.PI) / 180);
    const width = 1000, height = Math.round((width * (latMax - latMin) * k) / (lonMax - lonMin));
    const x = (lon: number) => ((lon - lonMin) / (lonMax - lonMin)) * width;
    const y = (lat: number) => ((latMax - lat) / (latMax - latMin)) * height;
    return { width, height, x, y };
  }, [data]);

  if (error) {
    return <p className="mt-8 rounded-2xl border border-line bg-white p-5 text-slate-700">{error}</p>;
  }
  if (!data || !view) return <p className="mt-8 text-slate-600">Loading results…</p>;

  const g = data.genera[genus];
  const values = g?.months?.[String(month)]?.[layer] ?? [];
  const finite = values.filter((v): v is number => v !== null);
  const max = layer === "score" ? Math.max(0.05, ...finite) : Math.max(0.01, ...finite);
  const cellW = data.cell_deg * (view.x(1) - view.x(0)), cellH = data.cell_deg * (view.y(0) - view.y(1));
  const hovered = hover === null ? null : data.cells[hover];

  return (
    <div className="mt-8 space-y-6">
      <div className="flex flex-wrap items-end gap-4">
        <label className="text-sm font-semibold text-ink">Genus
          <select className="mt-1 block rounded-xl border border-line bg-white px-3 py-2" value={genus}
            onChange={(e) => setGenus(e.currentTarget.value)}>
            {Object.entries(data.genera).filter(([, v]) => v.months).map(([name, v]) => (
              <option key={name} value={name}>{name} · {v.reliability.label.toLowerCase()}</option>
            ))}
          </select>
        </label>
        <label className="min-w-0 max-w-full text-sm font-semibold text-ink">Show
          <select className="mt-1 block w-full max-w-full rounded-xl border border-line bg-white px-3 py-2" value={layer}
            onChange={(e) => setLayer(e.currentTarget.value as Layer)}>
            <option value="score">Relative suitability</option>
            <option value="spread">Uncertainty (disagreement between models)</option>
          </select>
        </label>
        <label className="flex items-center gap-2 text-sm text-ink">
          <input type="checkbox" checked={showSampled} onChange={(e) => setShowSampled(e.currentTarget.checked)} />
          Outline cells with GBIF records
        </label>
      </div>
      <div className="flex flex-wrap gap-1" role="group" aria-label="Month">
        {MONTHS.map((name, i) => (
          <button key={name} type="button" onClick={() => setMonth(i + 1)}
            className={`rounded-full px-3 py-1 text-sm ${month === i + 1 ? "bg-forest text-white" : "border border-line bg-white text-ink"}`}>
            {name}
          </button>
        ))}
      </div>

      {g && (
        <div role="status" className={`rounded-2xl border p-4 text-sm leading-6 ${LEVEL_STYLE[g.reliability.level]}`}>
          <p className="font-semibold">{genus} map: {g.reliability.label.toLowerCase()}</p>
          <p>{g.reliability.reasons.join(" ")}</p>
          {g.reliability.level === "not_reliable" && <p>Do not use this map to say where {genus} is likely.</p>}
        </div>
      )}

      <div className="rounded-3xl border border-line bg-white p-3 shadow-card">
        <svg viewBox={`0 0 ${view.width} ${view.height}`} className="mx-auto block h-auto max-h-[70vh] w-full" role="img"
          aria-label={`${genus} ${layer} map for ${MONTHS[month - 1]}`} onMouseLeave={() => setHover(null)}>
          {data.cells.map((c, i) => {
            const v = values[i];
            return (
              <rect key={i} x={view.x(c[1]) - cellW / 2} y={view.y(c[0]) - cellH / 2} width={cellW} height={cellH}
                fill={v === null || v === undefined ? "#e5e7eb" : colour(v, max)}
                stroke={showSampled && c[2] ? "#13231f" : "none"} strokeWidth={showSampled && c[2] ? 1.2 : 0}
                onMouseEnter={() => setHover(i)} />
            );
          })}
          {data.coastline.map((line, i) => (
            <polyline key={i} points={line.map(([lon, lat]) => `${view.x(lon)},${view.y(lat)}`).join(" ")}
              fill="none" stroke="#475569" strokeWidth={0.8} />
          ))}
        </svg>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-3 px-2 text-sm text-slate-600">
          <div className="flex items-center gap-2">
            <span>0</span>
            <span className="h-3 w-40 rounded" style={{ background: `linear-gradient(90deg, ${VIRIDIS.join(",")})` }} />
            <span>{max.toFixed(2)}</span>
            <span className="ml-2">{layer === "score" ? "relative suitability" : "spread between models"}</span>
          </div>
          <span className="min-w-0 break-words">
            {hovered
              ? `${hovered[0].toFixed(2)}°, ${hovered[1].toFixed(2)}° · ${values[hover!] === null ? "no climate data"
                : `${layer} ${values[hover!]!.toFixed(3)}`} · extrapolated ${Math.round(100 * (g.months?.[String(month)]
                  ?.extrapolated[hover!] ?? 0))}% · ${hovered[2] ? "has GBIF records" : "no GBIF records (not sampled ≠ absent)"}`
              : "Point at a cell for its values."}
          </span>
        </div>
      </div>

      {g && (
        <div className="rounded-3xl border border-line bg-white p-6 shadow-card">
          <h2 className="text-lg font-semibold text-ink">How well did the {genus} model generalise?</h2>
          <p className="mt-1 text-sm text-slate-600">
            Model: {g.model}. PR-AUC on held-out regions and later years, against two baselines. Background
            sensitivity (rank correlation with a random-background map): {g.background_sensitivity_rank_correlation ?? "n/a"}.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead><tr className="text-slate-500">
                <th className="py-1 pr-4">Validation</th><th className="pr-4">Prevalence</th><th className="pr-4">Climate</th>
                <th className="pr-4">Month only</th><th className="pr-4">Location only</th><th>Beats both</th></tr></thead>
              <tbody>
                {g.validation.map((r) => (
                  <tr key={r.validation} className="border-t border-line">
                    <td className="py-1 pr-4">{r.validation}</td><td className="pr-4">{r.prevalence.toFixed(2)}</td>
                    <td className="pr-4">{r.climate_pr_auc.toFixed(3)}</td><td className="pr-4">{r.month_only_pr_auc.toFixed(3)}</td>
                    <td className="pr-4">{r.location_only_pr_auc.toFixed(3)}</td><td>{r.beats_both_baselines ? "yes" : "no"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {Object.entries(data.genera).filter(([, v]) => v.maps_withheld).map(([name, v]) => (
        <p key={name} className="rounded-2xl bg-sand px-4 py-3 text-sm leading-6 text-ink/80">{v.maps_withheld}</p>
      ))}
      {Object.keys(data.not_modelled).length > 0 && (
        <p className="text-sm text-slate-600">
          Not modelled: {Object.entries(data.not_modelled).map(([k, v]) => `${k} (${v})`).join("; ")}.
        </p>
      )}
      <div className="rounded-3xl bg-leaf/60 p-6 text-sm leading-6 text-forest">
        <p className="font-semibold">Read this before using the map</p>
        <ul className="mt-2 list-disc space-y-1 pl-5">{data.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
        <p className="mt-3">Data: {Object.entries(data.info).map(([k, v]) => `${k.replaceAll("_", " ")}: ${v}`).join(" · ")}.
          Credit: GBIF.org, NASA Langley Research Center POWER Project, Natural Earth.</p>
      </div>
    </div>
  );
}
