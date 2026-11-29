/** Shared geography: study countries, an orthographic (globe) projection and its inverse, point-in-polygon. */

export interface Country {
  code: string;
  name: string;
  label: [number, number]; // lon, lat
  bbox: [number, number, number, number]; // lon_min, lat_min, lon_max, lat_max
  rings: [number, number][][]; // lon, lat
}

export async function loadCountries(): Promise<Country[]> {
  const r = await fetch("/geo/countries.json");
  if (!r.ok) throw new Error("Could not load country outlines.");
  return (await r.json()) as Country[];
}

export async function loadLandDots(): Promise<Float32Array> {
  const r = await fetch("/geo/land_dots.json");
  if (!r.ok) throw new Error("Could not load the globe.");
  return new Float32Array((await r.json()) as number[]); // lat, lon, lat, lon, ...
}

const RAD = Math.PI / 180;

export interface View {
  lon0: number; // longitude at the centre of the globe
  lat0: number; // latitude at the centre of the globe
}

/** Orthographic projection on the unit sphere: x right, y up, z towards the viewer (visible when z > 0). */
export function project(lat: number, lon: number, v: View): [number, number, number] {
  const phi = lat * RAD, lam = (lon - v.lon0) * RAD, phi0 = v.lat0 * RAD;
  const cosPhi = Math.cos(phi);
  return [
    cosPhi * Math.sin(lam),
    Math.cos(phi0) * Math.sin(phi) - Math.sin(phi0) * cosPhi * Math.cos(lam),
    Math.sin(phi0) * Math.sin(phi) + Math.cos(phi0) * cosPhi * Math.cos(lam),
  ];
}

/** Inverse projection: a point on the unit disc back to [lat, lon], or null outside the globe. */
export function unproject(x: number, y: number, v: View): [number, number] | null {
  const rho = Math.hypot(x, y);
  if (rho > 1) return null;
  if (rho < 1e-9) return [v.lat0, v.lon0];
  const c = Math.asin(rho), phi0 = v.lat0 * RAD;
  const lat = Math.asin(Math.cos(c) * Math.sin(phi0) + (y * Math.sin(c) * Math.cos(phi0)) / rho) / RAD;
  const lon = v.lon0 + Math.atan2(x * Math.sin(c), rho * Math.cos(c) * Math.cos(phi0) - y * Math.sin(c) * Math.sin(phi0)) / RAD;
  return [lat, ((lon + 540) % 360) - 180];
}

export function insideRing(lon: number, lat: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if (yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function countryAt(lon: number, lat: number, countries: Country[]): Country | null {
  for (const c of countries) {
    const [x0, y0, x1, y1] = c.bbox;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    if (c.rings.some((ring) => insideRing(lon, lat, ring))) return c;
  }
  return null;
}

export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export const prefersReducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
