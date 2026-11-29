"use client";

import type * as Leaflet from "leaflet";
import { useEffect, useRef, useState } from "react";
import { useBaseMap } from "@/components/BaseMap";

export interface Place { lat: number; lon: number; source: "photo" | "device" | "map" }

/** A small square street map to choose where a photo was taken. The point is stored only with consent and is
 * rounded to two decimals (about 1 km) by the API. */
export function LocationPicker({ value, onChange, photo }: {
  value: Place | null; onChange: (p: Place | null) => void; photo: File | null;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const ready = useBaseMap(ref, { center: [36, 2], zoom: 4 });
  const marker = useRef<Leaflet.CircleMarker | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const change = useRef(onChange);
  change.current = onChange;

  useEffect(() => {                                        // click the map to place the point
    if (!ready) return;
    const [, map] = ready;
    const click = (e: Leaflet.LeafletMouseEvent) => change.current({ lat: e.latlng.lat, lon: e.latlng.lng, source: "map" });
    map.on("click", click);
    return () => { map.off("click", click); };
  }, [ready]);

  useEffect(() => {                                        // draw the point and centre on it
    if (!ready) return;
    const [lf, map] = ready;
    marker.current?.remove();
    if (!value) return;
    marker.current = lf.circleMarker([value.lat, value.lon], { radius: 8, color: "#F6F5EF", weight: 3,
      fillColor: "#C87958", fillOpacity: 1 }).addTo(map);
    map.setView([value.lat, value.lon], Math.max(map.getZoom(), value.source === "map" ? map.getZoom() : 11));
  }, [value, ready]);

  useEffect(() => {                                        // read GPS from the photo itself, if the phone saved it
    if (!photo) return;
    let cancelled = false;
    setNote(null);
    import("exifr").then(async (mod) => {
      const exifr = mod.default ?? mod;
      try {
        const gps = await exifr.gps(photo);
        if (cancelled) return;
        if (gps && Number.isFinite(gps.latitude) && Number.isFinite(gps.longitude)) {
          change.current({ lat: gps.latitude, lon: gps.longitude, source: "photo" });
          setNote("Location read from the photo's own GPS data. Check it on the map.");
        } else setNote("This photo has no GPS data. Use your location or click the map.");
      } catch { if (!cancelled) setNote("This photo has no readable GPS data. Use your location or click the map."); }
    });
    return () => { cancelled = true; };
  }, [photo]);

  function useDevice() {
    if (!navigator.geolocation) { setNote("This browser cannot share a location."); return; }
    setNote("Asking the browser for your location…");
    navigator.geolocation.getCurrentPosition(
      (pos) => { change.current({ lat: pos.coords.latitude, lon: pos.coords.longitude, source: "device" });
        setNote(`Your current location (accuracy about ${Math.round(pos.coords.accuracy)} m).`); },
      () => setNote("Location permission was refused or unavailable. Click the map instead."),
      { enableHighAccuracy: false, timeout: 15000 });
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={useDevice} className="rounded-full border border-line bg-white px-3 py-1.5 text-sm">
          Use my current location</button>
        {value && <button type="button" onClick={() => { onChange(null); setNote(null); }}
          className="rounded-full border border-line bg-white px-3 py-1.5 text-sm">Clear</button>}
      </div>
      <div ref={ref} className="aspect-square w-full max-w-sm overflow-hidden rounded-2xl border border-line" aria-label="Map: click where the photo was taken" />
      <p className="text-xs leading-5 text-ink/60">
        {value ? <>Chosen: <b className="text-ink">{value.lat.toFixed(2)}°, {value.lon.toFixed(2)}°</b> ({value.source === "photo"
          ? "from the photo" : value.source === "device" ? "your location" : "picked on the map"}). Saved rounded to about 1 km.</>
          : "Click the map where the photo was taken."}
        {note && <span className="block">{note}</span>}
      </p>
    </div>
  );
}
