"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Country, countryAt, easeInOut, loadCountries, loadLandDots, prefersReducedMotion, project, unproject, View,
} from "@/lib/geo";

/** A record cell to highlight: GBIF mosquito records exist there (lat, lon, number of cell-months). */
export interface GlobeMarker { lat: number; lon: number; weight: number }

interface Props {
  markers: GlobeMarker[];
  onArrive: (country: Country) => void;   // called when the fly-in to a study country has finished
  flyTo?: string | null;                  // country code chosen outside the globe (buttons)
  onHover?: (country: Country | null) => void;
}

const START: View = { lon0: -18, lat0: 24 };
const COLORS = { land: "168,191,165", outline: "#DCEBDD", record: "200,121,88" };

/**
 * Interactive globe drawn on a 2D canvas with a true orthographic (3D sphere) projection: about 7,500 land points,
 * the seven study countries and the cells that hold GBIF records. Drag to turn, scroll or +/- to zoom, click a
 * study country to fly in. No WebGL library is needed for this amount of data.
 */
export function EarthGlobe({ markers, onArrive, flyTo, onHover }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const dots = useRef<Float32Array | null>(null);
  const countries = useRef<Country[]>([]);
  const view = useRef<View>({ ...START });
  const zoom = useRef(1);
  const hovered = useRef<Country | null>(null);
  const drag = useRef<{ x: number; y: number; moved: number; view: View } | null>(null);
  const spin = useRef(!prefersReducedMotion());
  const flight = useRef<{ from: View; to: View; z0: number; z1: number; t0: number; ms: number; target: Country } | null>(null);
  const [ready, setReady] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([loadLandDots(), loadCountries()])
      .then(([d, c]) => { dots.current = d; countries.current = c; setReady(true); })
      .catch((e: Error) => setMessage(e.message));
  }, []);

  const geometry = () => {
    const c = canvas.current!;
    const w = c.width, h = c.height;
    const r = Math.max(1, Math.min(w, h) * 0.42 * zoom.current);
    return { w, h, r, cx: w / 2, cy: h / 2 };
  };

  const startFlight = useCallback((target: Country) => {
    spin.current = false;
    const to = { lon0: target.label[0], lat0: target.label[1] };
    const from = { ...view.current };
    // turn the shorter way round
    while (to.lon0 - from.lon0 > 180) to.lon0 -= 360;
    while (to.lon0 - from.lon0 < -180) to.lon0 += 360;
    const ms = prefersReducedMotion() ? 0 : 1500;
    flight.current = { from, to, z0: zoom.current, z1: 3.2, t0: performance.now(), ms, target };
  }, []);

  useEffect(() => {
    if (!flyTo || !ready) return;
    const c = countries.current.find((x) => x.code === flyTo);
    if (c) startFlight(c);
  }, [flyTo, ready, startFlight]);

  // ----------------------------------------------------------------------------------------- drawing loop
  useEffect(() => {
    if (!ready) return;
    const c = canvas.current!;
    const ctx = c.getContext("2d")!;
    let frame = 0;
    const resize = () => {
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      c.width = Math.round(c.clientWidth * ratio);
      c.height = Math.round(c.clientHeight * ratio);
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(c);

    let stopped = false;
    const draw = (now: number) => {
      if (stopped || !canvas.current) return;
      const f = flight.current;
      if (f) {
        const t = f.ms === 0 ? 1 : Math.max(0, Math.min(1, (now - f.t0) / f.ms)), k = easeInOut(t);
        view.current = { lon0: f.from.lon0 + (f.to.lon0 - f.from.lon0) * k, lat0: f.from.lat0 + (f.to.lat0 - f.from.lat0) * k };
        zoom.current = f.z0 + (f.z1 - f.z0) * k;
        if (t >= 1) { flight.current = null; stopped = true; onArrive(f.target); return; }
      } else if (spin.current && !drag.current) {
        view.current = { ...view.current, lon0: view.current.lon0 + 0.05 };
      }
      const { w, h, r, cx, cy } = geometry();
      const v = view.current;
      const ratio = c.width / Math.max(1, c.clientWidth);
      ctx.clearRect(0, 0, w, h);

      // atmosphere and the lit sphere
      const glow = ctx.createRadialGradient(cx, cy, r * 0.92, cx, cy, r * 1.22);
      glow.addColorStop(0, "rgba(168,191,165,0.35)");
      glow.addColorStop(1, "rgba(168,191,165,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
      const sphere = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.4, r * 0.1, cx, cy, r);
      sphere.addColorStop(0, "#1f4a3f");
      sphere.addColorStop(0.75, "#12312a");
      sphere.addColorStop(1, "#0b1f1a");
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fillStyle = sphere; ctx.fill();

      // graticule every 30 degrees
      ctx.strokeStyle = "rgba(220,235,221,0.07)"; ctx.lineWidth = ratio;
      const line = (pts: [number, number][]) => {
        ctx.beginPath(); let pen = false;
        for (const [la, lo] of pts) {
          const [x, y, z] = project(la, lo, v);
          if (z > 0) { if (pen) ctx.lineTo(cx + r * x, cy - r * y); else ctx.moveTo(cx + r * x, cy - r * y); pen = true; } else pen = false;
        }
        ctx.stroke();
      };
      for (let lo = -180; lo < 180; lo += 30) line(Array.from({ length: 61 }, (_, i) => [-90 + i * 3, lo] as [number, number]));
      for (let la = -60; la <= 60; la += 30) line(Array.from({ length: 121 }, (_, i) => [la, -180 + i * 3] as [number, number]));

      // land points, brighter towards the viewer (gives the sphere its depth)
      const d = dots.current!;
      const size = Math.max(1.2, 1.6 * Math.sqrt(zoom.current)) * ratio;
      for (let bucket = 0; bucket < 4; bucket++) {
        ctx.fillStyle = `rgba(${COLORS.land},${0.25 + bucket * 0.2})`;
        for (let i = 0; i < d.length; i += 2) {
          const [x, y, z] = project(d[i], d[i + 1], v);
          if (z <= 0 || Math.min(3, Math.floor(z * 4)) !== bucket) continue;
          ctx.fillRect(cx + r * x - size / 2, cy - r * y - size / 2, size, size);
        }
      }

      // study countries: outline (hovered one thicker)
      for (const country of countries.current) {
        const on = hovered.current?.code === country.code || flight.current?.target.code === country.code;
        ctx.strokeStyle = on ? "#F6F5EF" : "rgba(220,235,221,0.55)";
        ctx.lineWidth = (on ? 2.2 : 1) * ratio;
        for (const ring of country.rings) line(ring.map(([lo, la]) => [la, lo] as [number, number]));
      }

      // cells with GBIF records
      for (const m of markers) {
        const [x, y, z] = project(m.lat, m.lon, v);
        if (z <= 0.05) continue;
        const px = cx + r * x, py = cy - r * y, s = (0.7 + 0.45 * Math.min(4, Math.log1p(m.weight))) * ratio * Math.sqrt(zoom.current);
        ctx.fillStyle = `rgba(${COLORS.record},${0.12 * z})`;
        ctx.beginPath(); ctx.arc(px, py, s * 1.8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = `rgba(${COLORS.record},${0.5 + 0.4 * z})`;
        ctx.beginPath(); ctx.arc(px, py, s * 0.6, 0, Math.PI * 2); ctx.fill();
      }

      // name of the hovered country
      const label = flight.current?.target ?? hovered.current;
      if (label) {
        const [x, y, z] = project(label.label[1], label.label[0], v);
        if (z > 0) {
          ctx.font = `${600} ${13 * ratio}px Inter, Segoe UI, sans-serif`;
          const text = label.name, tw = ctx.measureText(text).width, px = cx + r * x, py = cy - r * y - 18 * ratio;
          ctx.fillStyle = "rgba(16,41,35,0.85)";
          ctx.beginPath(); ctx.roundRect(px - tw / 2 - 10 * ratio, py - 14 * ratio, tw + 20 * ratio, 24 * ratio, 12 * ratio); ctx.fill();
          ctx.fillStyle = "#F6F5EF"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, px, py - 2 * ratio);
        }
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => { stopped = true; cancelAnimationFrame(frame); observer.disconnect(); };
  }, [ready, markers, onArrive]);

  // ----------------------------------------------------------------------------------------- interaction
  const pick = (e: React.PointerEvent | React.MouseEvent) => {
    const c = canvas.current!, rect = c.getBoundingClientRect(), ratio = c.width / rect.width;
    const { r, cx, cy } = geometry();
    const x = ((e.clientX - rect.left) * ratio - cx) / r, y = -((e.clientY - rect.top) * ratio - cy) / r;
    const at = unproject(x, y, view.current);
    return at ? { at, country: countryAt(at[1], at[0], countries.current) } : null;
  };

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      spin.current = false;
      zoom.current = Math.min(3, Math.max(0.7, zoom.current * Math.exp(-e.deltaY * 0.0015)));
    };
    c.addEventListener("wheel", wheel, { passive: false });
    return () => c.removeEventListener("wheel", wheel);
  }, [ready]);

  return (
    <div className="relative h-full w-full">
      <canvas
        ref={canvas}
        className="h-full w-full touch-none select-none"
        style={{ cursor: "grab" }}
        role="img"
        aria-label="Interactive globe. The seven study countries are outlined; orange points are places with GBIF mosquito records. Use the country buttons to fly in with the keyboard."
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, moved: 0, view: { ...view.current } };
        }}
        onPointerMove={(e) => {
          const g = drag.current;
          if (g && !flight.current) {
            const dx = e.clientX - g.x, dy = e.clientY - g.y;
            g.moved = Math.max(g.moved, Math.hypot(dx, dy));
            if (g.moved > 4) spin.current = false;
            const k = 120 / (canvas.current!.clientHeight * zoom.current);
            view.current = { lon0: g.view.lon0 - dx * k, lat0: Math.max(-75, Math.min(75, g.view.lat0 + dy * k)) };
            return;
          }
          const hit = pick(e)?.country ?? null;
          if (hit?.code !== hovered.current?.code) { hovered.current = hit; onHover?.(hit); e.currentTarget.style.cursor = hit ? "pointer" : "grab"; }
        }}
        onPointerUp={(e) => {
          const g = drag.current; drag.current = null;
          if (!g || g.moved > 4 || flight.current) return;
          const hit = pick(e);
          if (hit?.country) { setMessage(null); startFlight(hit.country); }
          else if (hit) setMessage("No data there yet. The study covers Morocco, Algeria, Tunisia, Spain, Portugal, France and Italy.");
        }}
        onPointerLeave={() => { hovered.current = null; onHover?.(null); }}
      />
      {!ready && !message && <p className="absolute inset-0 grid place-items-center text-sm text-sage">Loading the globe…</p>}
      {message && (
        <p role="status" className="absolute bottom-4 left-1/2 w-[min(92%,34rem)] -translate-x-1/2 rounded-2xl bg-evergreen/90 px-4 py-3 text-center text-sm text-mint">
          {message}</p>
      )}
      <div className="absolute bottom-4 right-4 flex flex-col gap-2">
        {[["+", "Zoom in", 1.25], ["−", "Zoom out", 0.8]].map(([label, name, k]) => (
          <button key={name as string} type="button" aria-label={name as string}
            className="grid h-9 w-9 place-items-center rounded-full border border-sage/30 bg-evergreen/70 text-lg text-mint hover:bg-forest"
            onClick={() => { spin.current = false; zoom.current = Math.min(3, Math.max(0.7, zoom.current * (k as number))); }}>
            {label}</button>
        ))}
      </div>
    </div>
  );
}
