"use client";

import type * as Leaflet from "leaflet";
import { useEffect, useRef, useState } from "react";

/** Real street map (cities, roads, place names) from the OpenStreetMap standard tiles: no API key, credited on the
 * map, light use only (OSM tile usage policy). Data squares are drawn semi-transparent so names stay readable.
 * Needs an internet connection. */
const BASE = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const CREDIT = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

export type L = typeof Leaflet;

/** Creates a Leaflet map in `ref` once; returns [leaflet module, map] when ready. */
export function useBaseMap(ref: React.RefObject<HTMLDivElement | null>, options: Leaflet.MapOptions = {}) {
  const [ready, setReady] = useState<[L, Leaflet.Map] | null>(null);
  const opts = useRef(options);
  useEffect(() => {
    let map: Leaflet.Map | null = null;
    let cancelled = false;
    import("leaflet").then((mod) => {
      const lf = (mod.default ?? mod) as L;
      if (cancelled || !ref.current) return;
      map = lf.map(ref.current, { preferCanvas: true, zoomControl: true, worldCopyJump: true, ...opts.current });
      lf.tileLayer(BASE, { attribution: CREDIT, maxZoom: 18 }).addTo(map);
      setReady([lf, map]);
    });
    return () => { cancelled = true; map?.remove(); };
  }, [ref]);
  return ready;
}

export interface CellStyle { fill: string; opacity: number; dashed?: boolean }

interface CellMapProps {
  cells: [number, number][];                     // lat, lon of each 0.5 degree cell centre
  cellDeg: number;
  styleOf: (i: number) => CellStyle;
  version: string;                                // change it to repaint the cells
  selected: number | null;
  onSelect: (i: number) => void;
  tooltipOf?: (i: number) => string;
  focus?: [[number, number], [number, number]] | null;   // [[south, west], [north, east]]
  markers?: { lat: number; lon: number; color: string; label: string }[];
  className?: string;
}

/** The study grid drawn over the street map. Click a square to select it. */
export function CellMap({ cells, cellDeg, styleOf, version, selected, onSelect, tooltipOf, focus, markers, className }: CellMapProps) {
  const ref = useRef<HTMLDivElement>(null);
  const ready = useBaseMap(ref, { center: [38, 4], zoom: 4, minZoom: 3 });
  const rects = useRef<Leaflet.Rectangle[]>([]);
  const outline = useRef<Leaflet.Rectangle | null>(null);
  const pins = useRef<Leaflet.LayerGroup | null>(null);
  const handlers = useRef({ onSelect, tooltipOf, styleOf });
  handlers.current = { onSelect, tooltipOf, styleOf };

  useEffect(() => {                                       // build the squares once
    if (!ready) return;
    const [lf, map] = ready;
    const half = cellDeg / 2;
    const group = lf.layerGroup().addTo(map);
    rects.current = cells.map(([lat, lon]) =>
      lf.rectangle([[lat - half, lon - half], [lat + half, lon + half]], { weight: 0, fillOpacity: 0.5, interactive: false })
        .addTo(group));
    // which square is under the pointer: computed from the coordinates (robust and fast)
    const index = new Map<string, number>();
    const keyOf = (lat: number, lon: number) => `${Math.floor((lat + 90) / cellDeg)}:${Math.floor((lon + 180) / cellDeg)}`;
    cells.forEach(([lat, lon], i) => index.set(keyOf(lat, lon), i));
    const at = (e: Leaflet.LeafletMouseEvent) => index.get(keyOf(e.latlng.lat, e.latlng.lng));
    const tip = lf.tooltip({ direction: "top", offset: [0, -8] });
    let last: number | undefined;
    const click = (e: Leaflet.LeafletMouseEvent) => { const i = at(e); if (i !== undefined) handlers.current.onSelect(i); };
    const move = (e: Leaflet.LeafletMouseEvent) => {
      const i = at(e);
      if (i === undefined || !handlers.current.tooltipOf) { map.closeTooltip(tip); last = undefined; return; }
      if (i !== last) { tip.setContent(handlers.current.tooltipOf(i)); last = i; }
      tip.setLatLng(e.latlng);
      if (!map.hasLayer(tip)) map.openTooltip(tip);
    };
    const out = () => { map.closeTooltip(tip); last = undefined; };
    map.on("click", click); map.on("mousemove", move); map.on("mouseout", out);
    return () => { map.off("click", click); map.off("mousemove", move); map.off("mouseout", out); group.remove(); rects.current = []; };
  }, [ready, cells, cellDeg]);

  useEffect(() => {                                       // repaint when the layer, month or genus changes
    rects.current.forEach((r, i) => {
      const s = handlers.current.styleOf(i);
      r.setStyle({ fillColor: s.fill, fillOpacity: s.opacity, weight: s.dashed ? 0.6 : 0, color: "#8f8878",
        dashArray: s.dashed ? "2 3" : undefined });
    });
  }, [version, ready]);

  useEffect(() => {                                       // selected square
    if (!ready) return;
    const [lf, map] = ready;
    outline.current?.remove();
    if (selected === null || !cells[selected]) return;
    const [lat, lon] = cells[selected], half = cellDeg / 2;
    outline.current = lf.rectangle([[lat - half, lon - half], [lat + half, lon + half]],
      { color: "#C87958", weight: 3, fill: false, interactive: false }).addTo(map);
  }, [selected, ready, cells, cellDeg]);

  useEffect(() => {
    if (ready && focus) ready[1].flyToBounds(focus, { duration: 0.8, padding: [20, 20] });
  }, [ready, focus]);

  useEffect(() => {
    if (!ready) return;
    const [lf, map] = ready;
    pins.current?.remove();
    pins.current = lf.layerGroup((markers ?? []).map((m) => lf.circleMarker([m.lat, m.lon],
      { radius: 6, color: "#F6F5EF", weight: 2, fillColor: m.color, fillOpacity: 1 }).bindTooltip(m.label))).addTo(map);
  }, [markers, ready]);

  return <div ref={ref} className={className ?? "h-[min(70vh,40rem)] w-full"} role="application" aria-label="Map" />;
}
