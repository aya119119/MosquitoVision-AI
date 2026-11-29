"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DataBadge, DataKey } from "@/components/DataBadge";
import { EnvironmentPanel } from "@/components/EnvironmentPanel";
import { API_URL, Prediction } from "@/lib/api";
import { Country, countryAt, easeInOut, loadCountries, prefersReducedMotion } from "@/lib/geo";
import {
  cellKey, CellRecords, COVERAGE_STYLE, ExploreContext, MONTHS, Priorities, PRIORITY_STYLE, PriorityCell, ramp,
  SuitabilityData,
} from "@/lib/suitability";

type Layer = "priority" | "coverage" | "records" | "score" | "spread";
type Box = { x: number; y: number; w: number; h: number };

const LAYERS: { id: Layer; label: string; needsModel?: boolean }[] = [
  { id: "priority", label: "Surveillance priority" },
  { id: "coverage", label: "Surveillance coverage" },
  { id: "records", label: "Historical GBIF records" },
  { id: "score", label: "Suitability estimate", needsModel: true },
  { id: "spread", label: "Model uncertainty", needsModel: true },
];
const firstLayer = (v: string | null): Layer =>
  v === "gaps" ? "priority" : (LAYERS.some((l) => l.id === v) ? (v as Layer) : "priority");
const SCORE = ["#F1EEE4", "#C9D8C5", "#7FA38A", "#2F6B55", "#163B32"];
const SPREAD = ["#F1EEE4", "#E6C9B6", "#C87958", "#8a4a30"];
const RECORDS = ["#DCEBDD", "#A8BFA5", "#5E8B74", "#163B32"];
const PX = 20; // map units per degree of longitude
const EXTRAPOLATION_LIMIT = 0.2;

export function ExploreMap() {
  const params = useSearchParams();
  const router = useRouter();
  const svg = useRef<SVGSVGElement>(null);
  const [data, setData] = useState<SuitabilityData | null>(null);
  const [context, setContext] = useState<ExploreContext | null>(null);
  const [countries, setCountries] = useState<Country[]>([]);
  const [observations, setObservations] = useState<Prediction[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [genus, setGenus] = useState("Aedes");
  const [month, setMonth] = useState(new Date().getMonth() + 1);
  const [layer, setLayer] = useState<Layer>(firstLayer(params.get("layer")));
  const [prio, setPrio] = useState<Priorities | null>(null);
  const [fade, setFade] = useState(true);
  const [showObs, setShowObs] = useState(true);
  const [selected, setSelected] = useState<number | null>(null);
  const [box, setBox] = useState<Box | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const drag = useRef<{ x: number; y: number; box: Box; moved: number } | null>(null);
  const tween = useRef(0);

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
      .then((d) => !cancelled && setPrio(d))
      .catch(() => !cancelled && setPrio(null));
    return () => { cancelled = true; };
  }, [genus]);

  // ------------------------------------------------------------------------------------------- projection
  const proj = useMemo(() => {
    if (!data) return null;
    const lats = data.cells.map((c) => c[0]), lons = data.cells.map((c) => c[1]);
    const lonMin = Math.min(...lons) - 1, lonMax = Math.max(...lons) + 1, latMin = Math.min(...lats) - 1, latMax = Math.max(...lats) + 1;
    const k = 1 / Math.cos((((latMin + latMax) / 2) * Math.PI) / 180);
    const x = (lon: number) => (lon - lonMin) * PX, y = (lat: number) => (latMax - lat) * PX * k;
    return { x, y, k, full: { x: 0, y: 0, w: x(lonMax), h: y(latMin) } as Box,
      lon: (px: number) => px / PX + lonMin, lat: (py: number) => latMax - py / (PX * k) };
  }, [data]);

  const animateTo = useCallback((target: Box) => {
    cancelAnimationFrame(tween.current);
    setBox((start) => {
      if (!start || prefersReducedMotion()) return target;
      const t0 = performance.now();
      const step = (now: number) => {
        const t = Math.min(1, (now - t0) / 800), e = easeInOut(t);
        setBox({ x: start.x + (target.x - start.x) * e, y: start.y + (target.y - start.y) * e,
          w: start.w + (target.w - start.w) * e, h: start.h + (target.h - start.h) * e });
        if (t < 1) tween.current = requestAnimationFrame(step);
      };
      tween.current = requestAnimationFrame(step);
      return start;
    });
  }, []);

  const countryBox = useCallback((c: Country): Box => {
    const [x0, y0, x1, y1] = c.bbox, pad = 1.2;
    return { x: proj!.x(x0 - pad), y: proj!.y(y1 + pad), w: proj!.x(x1 + pad) - proj!.x(x0 - pad), h: proj!.y(y0 - pad) - proj!.y(y1 + pad) };
  }, [proj]);

  // first view: the full area, then fly to the country chosen on the globe
  const code = params.get("country");
  useEffect(() => {
    if (!proj || countries.length === 0) return;
    setBox((b) => b ?? proj.full);
    const c = countries.find((x) => x.code === code);
    if (c) window.setTimeout(() => animateTo(countryBox(c)), 150);
  }, [proj, countries, code, animateTo, countryBox]);

  // ------------------------------------------------------------------------------------------- layers
  const recordsByCell = useMemo(() => {
    const m = new Map<string, CellRecords>();
    context?.records.forEach((r) => m.set(cellKey(r.lat, r.lon), r));
    return m;
  }, [context]);

  const g = data?.genera[genus];
  const hasModel = !!g?.months;
  const values = g?.months?.[String(month)];
  useEffect(() => { if (!hasModel && (layer === "score" || layer === "spread")) setLayer("priority"); }, [hasModel, layer]);
  const prioByCell = useMemo(() => {
    const m = new Map<string, PriorityCell>();
    prio?.cells.forEach((c) => m.set(cellKey(c.lat, c.lon), c));
    return m;
  }, [prio]);
  const ranked = useMemo(() => (prio?.cells ?? []).filter((c) => c.rank !== null && (c.category === "high" || c.category === "moderate"))
    .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)), [prio]);

  const fill = (i: number): { color: string; opacity: number } => {
    const c = data!.cells[i];
    const key = cellKey(c[0], c[1]);
    if (layer === "priority" || layer === "coverage") {
      const p = prioByCell.get(key);
      if (!p) return { color: "#E5E1D6", opacity: 1 };
      return { color: layer === "priority" ? PRIORITY_STYLE[p.category].color : COVERAGE_STYLE[p.coverage].color, opacity: 1 };
    }
    if (layer === "records") {
      const rec = recordsByCell.get(key);
      const n = rec ? (rec as unknown as Record<string, number>)[genus] : 0;
      return { color: n ? ramp(RECORDS, Math.log1p(n) / Math.log1p(60)) : "#EEEBE2", opacity: 1 };
    }
    const faded = fade && (values?.extrapolated[i] ?? 0) > EXTRAPOLATION_LIMIT;
    const opacity = faded ? 0.3 : 1;
    if (layer === "spread") {
      const v = values?.spread[i] ?? null;
      return { color: v === null ? "#E5E1D6" : ramp(SPREAD, v / 0.25), opacity };
    }
    const score = values?.score[i] ?? null;
    return { color: score === null ? "#E5E1D6" : ramp(SCORE, score), opacity };
  };

  // ------------------------------------------------------------------------------------------- pan, zoom, pick
  const toMap = (clientX: number, clientY: number) => {
    const s = svg.current!, p = s.createSVGPoint();
    p.x = clientX; p.y = clientY;
    return p.matrixTransform(s.getScreenCTM()!.inverse());
  };

  useEffect(() => {
    const s = svg.current;
    if (!s || !box) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const p = toMap(e.clientX, e.clientY), k = Math.exp(e.deltaY * 0.0015);
      setBox((b) => {
        if (!b || !proj) return b;
        const w = Math.min(proj.full.w * 1.2, Math.max(proj.full.w / 25, b.w * k)), f = w / b.w;
        return { x: p.x - (p.x - b.x) * f, y: p.y - (p.y - b.y) * f, w, h: b.h * f };
      });
    };
    s.addEventListener("wheel", wheel, { passive: false });
    return () => s.removeEventListener("wheel", wheel);
  }, [box, proj]);

  const pickCell = (clientX: number, clientY: number) => {
    if (!data || !proj) return null;
    const p = toMap(clientX, clientY), lat = proj.lat(p.y), lon = proj.lon(p.x), half = data.cell_deg / 2;
    const i = data.cells.findIndex((c) => Math.abs(c[0] - lat) <= half && Math.abs(c[1] - lon) <= half);
    return i >= 0 ? i : null;
  };

  const zoomBy = (k: number) => setBox((b) => b && proj ? { x: b.x + (b.w * (1 - k)) / 2, y: b.y + (b.h * (1 - k)) / 2, w: b.w * k, h: b.h * k } : b);

  if (error) return <p className="mx-auto mt-10 max-w-3xl rounded-2xl border border-line bg-white p-6 text-ink/80">{error}</p>;
  if (!data || !proj || !box || !g) return <p className="mt-16 text-center text-ink/60">Loading the map…</p>;

  const cw = data.cell_deg * PX, ch = data.cell_deg * PX * proj.k;
  const sel = selected === null ? null : data.cells[selected];
  const hov = hover === null ? null : data.cells[hover];
  const located = observations.filter((o) => o.latitude !== null && o.longitude !== null && o.decision !== "rejected");
  const stroke = box.w / 900;

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_26rem]">
      <div className="min-w-0 space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs font-semibold uppercase tracking-[0.14em] text-ink/60">Genus
            <select value={genus} onChange={(e) => setGenus(e.currentTarget.value)}
              className="mt-1 block rounded-xl border border-line bg-white px-3 py-2 text-sm normal-case tracking-normal text-ink">
              {Object.entries(data.genera).map(([name, v]) => (
                <option key={name} value={name}>{name} · {v.months ? "records, coverage, suitability" : "records and coverage only"}</option>
              ))}
            </select></label>
          <div role="radiogroup" aria-label="Map layer" className="flex flex-wrap gap-1 rounded-2xl bg-sand p-1">
            {LAYERS.filter((l) => !l.needsModel || hasModel).map((l) => (
              <button key={l.id} type="button" role="radio" aria-checked={layer === l.id} onClick={() => setLayer(l.id)}
                className={`rounded-xl px-3 py-1.5 text-sm ${layer === l.id ? "bg-white font-semibold text-forest shadow-sm" : "text-ink/70 hover:text-ink"}`}>
                {l.label}</button>
            ))}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Month">
          {MONTHS.map((name, i) => (
            <button key={name} type="button" onClick={() => setMonth(i + 1)} aria-pressed={month === i + 1}
              className={`rounded-full px-2.5 py-1 text-xs ${month === i + 1 ? "bg-forest text-paper" : "text-ink/70 hover:bg-white"}`}>{name}</button>
          ))}
        </div>

        <div className="relative overflow-hidden rounded-3xl border border-line bg-[#e9eef0]">
          <svg ref={svg} viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`} preserveAspectRatio="xMidYMid meet"
            className="block h-[min(70vh,44rem)] w-full touch-none select-none" role="application" tabIndex={0}
            aria-label={`Map of ${genus}, ${LAYERS.find((l) => l.id === layer)!.label}, ${MONTHS[month - 1]}. Click a cell for details.`}
            onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); drag.current = { x: e.clientX, y: e.clientY, box, moved: 0 }; }}
            onPointerMove={(e) => {
              const d = drag.current;
              if (d) {
                d.moved = Math.max(d.moved, Math.hypot(e.clientX - d.x, e.clientY - d.y));
                const r = e.currentTarget.getBoundingClientRect(), scale = Math.max(d.box.w / r.width, d.box.h / r.height);
                setBox({ ...d.box, x: d.box.x - (e.clientX - d.x) * scale, y: d.box.y - (e.clientY - d.y) * scale });
              } else setHover(pickCell(e.clientX, e.clientY));
            }}
            onPointerUp={(e) => { const d = drag.current; drag.current = null; if (d && d.moved < 5) setSelected(pickCell(e.clientX, e.clientY)); }}
            onPointerLeave={() => setHover(null)}
            onKeyDown={(e) => {
              const step = box.w / 10, moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
              if (moves[e.key]) { e.preventDefault(); setBox({ ...box, x: box.x + moves[e.key][0], y: box.y + moves[e.key][1] }); }
              if (e.key === "+" || e.key === "=") zoomBy(0.7);
              if (e.key === "-") zoomBy(1.4);
            }}>
            <defs>
              <pattern id="hatch" width={cw / 2} height={cw / 2} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width={cw / 2} height={cw / 2} fill="#F3F0E8" />
                <line x1="0" y1="0" x2="0" y2={cw / 2} stroke="#B9B2A2" strokeWidth={cw / 10} />
              </pattern>
            </defs>
            {data.cells.map((c, i) => {
              const f = fill(i);
              return <rect key={i} x={proj.x(c[1]) - cw / 2} y={proj.y(c[0]) - ch / 2} width={cw + 0.3} height={ch + 0.3} fill={f.color} opacity={f.opacity} />;
            })}
            {data.coastline.map((line, i) => (
              <polyline key={i} points={line.map(([lo, la]) => `${proj.x(lo)},${proj.y(la)}`).join(" ")} fill="none" stroke="#6f8279" strokeWidth={stroke} />
            ))}
            {countries.map((c) => c.rings.map((ring, j) => (
              <polygon key={`${c.code}${j}`} points={ring.map(([lo, la]) => `${proj.x(lo)},${proj.y(la)}`).join(" ")}
                fill="none" stroke={c.code === code ? "#163B32" : "#252D29"} strokeOpacity={c.code === code ? 0.9 : 0.35} strokeWidth={stroke * (c.code === code ? 2 : 1)} />
            )))}
            {showObs && located.map((o) => (
              <g key={o.prediction_id} transform={`translate(${proj.x(o.longitude!)},${proj.y(o.latitude!)})`}>
                {o.decision === "approved" || o.decision === "corrected"
                  ? <circle r={stroke * 6} fill="#163B32" stroke="#F6F5EF" strokeWidth={stroke * 1.5} />
                  : <rect x={-stroke * 5} y={-stroke * 5} width={stroke * 10} height={stroke * 10} transform="rotate(45)" fill="#DCEBDD" stroke="#163B32" strokeWidth={stroke * 1.5} />}
              </g>
            ))}
            {hov && <rect x={proj.x(hov[1]) - cw / 2} y={proj.y(hov[0]) - ch / 2} width={cw} height={ch} fill="none" stroke="#252D29" strokeWidth={stroke * 1.5} />}
            {sel && <rect x={proj.x(sel[1]) - cw / 2} y={proj.y(sel[0]) - ch / 2} width={cw} height={ch} fill="none" stroke="#C87958" strokeWidth={stroke * 3} />}
          </svg>

          <div className="absolute right-3 top-3 flex flex-col gap-2">
            {([["+", "Zoom in", 0.7], ["−", "Zoom out", 1.4]] as const).map(([t, name, k]) => (
              <button key={name} type="button" aria-label={name} onClick={() => zoomBy(k)}
                className="grid h-9 w-9 place-items-center rounded-full border border-line bg-white text-lg text-ink shadow-sm hover:bg-mint">{t}</button>
            ))}
            <button type="button" onClick={() => animateTo(proj.full)} className="rounded-full border border-line bg-white px-2 py-1.5 text-xs shadow-sm hover:bg-mint">All</button>
          </div>
          <div className="absolute bottom-3 left-3 max-w-[calc(100%-1.5rem)] rounded-2xl bg-white/90 px-3 py-2 text-xs text-ink/80 shadow-sm backdrop-blur">
            {layer === "score" && <Legend stops={SCORE} left="less similar" right="more similar" />}
            {layer === "spread" && <Legend stops={SPREAD} left="models agree" right="models disagree" />}
            {layer === "records" && <Legend stops={RECORDS} left={`1 month with ${genus}`} right="60+" />}
            {(layer === "priority" || layer === "coverage") && (
              <ul className="grid gap-1 sm:grid-cols-2">
                {Object.entries(layer === "priority" ? PRIORITY_STYLE : COVERAGE_STYLE).map(([k, s]) => (
                  <li key={k} className="flex items-center gap-2">
                    <svg width="14" height="14" aria-hidden="true"><rect width="14" height="14" rx="2"
                      fill={s.color.startsWith("url") ? "#F3F0E8" : s.color} stroke="#B9B2A2" strokeDasharray={s.color.startsWith("url") ? "2 2" : undefined} /></svg>
                    {s.label}{layer === "priority" && prio ? ` (${prio.counts[k] ?? 0})` : layer === "coverage" && prio ? ` (${prio.coverage_counts[k] ?? 0})` : ""}
                  </li>
                ))}
              </ul>
            )}
            {(layer === "priority" || layer === "coverage") && !prio && <p>Loading priorities…</p>}
            {hov && <p className="mt-1 text-ink/60">{hov[0].toFixed(2)}°, {hov[1].toFixed(2)}° · {countryAt(hov[1], hov[0], countries)?.name ?? "sea / border cell"}</p>}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-ink/80">
          {(layer === "score" || layer === "spread") && (
            <label className="flex items-center gap-2"><input type="checkbox" checked={fade} onChange={(e) => setFade(e.currentTarget.checked)} className="accent-forest" />
              Fade cells where the model extrapolates</label>
          )}
          <label className="flex items-center gap-2"><input type="checkbox" checked={showObs} onChange={(e) => setShowObs(e.currentTarget.checked)} className="accent-forest" />
            Photo observations with a location ({located.length})</label>
          <span className="flex items-center gap-2"><svg width="12" height="12" aria-hidden="true"><rect x="2" y="2" width="8" height="8" transform="rotate(45 6 6)" fill="#DCEBDD" stroke="#163B32" /></svg><DataBadge kind="ai" /></span>
          <span className="flex items-center gap-2"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill="#163B32" /></svg><DataBadge kind="expert" /></span>
        </div>
        <div className="flex flex-wrap gap-2">
          {countries.map((c) => (
            <button key={c.code} type="button" onClick={() => { router.replace(`/explore?country=${c.code}`, { scroll: false }); animateTo(countryBox(c)); }}
              className={`rounded-full border px-3 py-1 text-sm ${c.code === code ? "border-forest bg-forest text-paper" : "border-line bg-white text-ink hover:border-forest"}`}>{c.name}</button>
          ))}
        </div>
        {g.maps_withheld && (
          <p className="rounded-2xl bg-sand px-4 py-3 text-sm leading-6 text-ink/80">{g.maps_withheld} For {genus}, priorities use
            records and coverage only.</p>
        )}
        {layer === "priority" && prio && (
          <p className="rounded-2xl border border-line bg-white px-4 py-3 text-sm leading-6 text-ink/80">
            <b>What the priority means.</b> {prio.meaning} Coverage is shown as its own layer: in testing, adding it to the
            score made the ranking worse, so it is not part of the score.{" "}
            {prio.evaluation?.status === "evaluated" ? <>Tested on {prio.evaluation.label_window?.join("–")}: the top 10% of cells held{" "}
              {Math.round(100 * (prio.evaluation.found_top10 ?? 0))}% of the cells where {genus} was first reported (random: 10%); PR-AUC{" "}
              {prio.evaluation.pr_auc} vs {prio.evaluation.random_pr_auc} for random. Among cells people kept surveying the gain is small
              ({prio.evaluation.surveyed_pr_auc} vs {prio.evaluation.surveyed_random}).</>
              : prio.evaluation ? <>Not tested for {genus}: {prio.evaluation.reason}.</> : null}
          </p>
        )}
        <DataKey />
      </div>

      <div className="min-w-0">
        {sel && selected !== null ? (
          <EnvironmentPanel key={`${selected}`} lat={sel[0]} lon={sel[1]} index={selected} genus={genus} month={month} result={g}
            country={countryAt(sel[1], sel[0], countries)?.name ?? null} records={recordsByCell.get(cellKey(sel[0], sel[1])) ?? null}
            drivers={context?.drivers[genus] ?? []} onClose={() => setSelected(null)} />
        ) : (
          <div className="space-y-4">
          {ranked.length > 0 && (
            <div className="rounded-3xl border border-line bg-white p-5">
              <p className="font-semibold text-ink">Where to look next for {genus}</p>
              <p className="mt-1 text-xs leading-5 text-ink/60">Highest investigation priorities ({ranked.filter((c) => c.category === "high").length} high).
                Relative ranks, not risk levels. Click one to see its evidence.</p>
              <ol className="mt-3 max-h-80 space-y-1 overflow-auto pr-1">
                {ranked.slice(0, 25).map((c) => {
                  const index = data.cells.findIndex((x) => cellKey(x[0], x[1]) === cellKey(c.lat, c.lon));
                  return (
                    <li key={c.cell}>
                      <button type="button" onClick={() => setSelected(index >= 0 ? index : null)}
                        className="flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-sm hover:bg-paper">
                        <span className="flex items-center gap-2">
                          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: PRIORITY_STYLE[c.category].color }} />
                          #{c.rank} · {countryAt(c.lon, c.lat, countries)?.name ?? "coast"} {c.lat.toFixed(2)}°, {c.lon.toFixed(2)}°
                        </span>
                        <span className="text-xs text-ink/60">{c.nearby_cells}/8 nearby</span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            </div>
          )}
          <div className="rounded-3xl border border-dashed border-line bg-white/60 p-6 leading-7 text-ink/70">
            <p className="font-semibold text-ink">Select a place</p>
            <p className="mt-2">Click any square on the map to see its GBIF records, the model&apos;s estimate for {MONTHS[month - 1]},
              recent NASA POWER weather and a plain explanation of why conditions may or may not suit mosquitoes.</p>
            <p className="mt-3 text-sm">Drag to move, scroll or +/− to zoom, arrow keys when the map is focused.</p>
          </div>
          </div>
        )}
      </div>
    </div>
  );
}

function Legend({ stops, left, right }: { stops: string[]; left: string; right: string }) {
  return (
    <div className="flex items-center gap-2">
      <span>{left}</span>
      <span className="h-2.5 w-28 rounded" style={{ background: `linear-gradient(90deg, ${stops.join(",")})` }} />
      <span>{right}</span>
    </div>
  );
}
