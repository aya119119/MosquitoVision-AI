/** Shapes returned by /api/suitability and /api/explore/* (written by prediction/pipeline.py and app/backend). */

export interface MonthLayer { score: (number | null)[]; spread: (number | null)[]; extrapolated: (number | null)[] }
export interface ValidationRow {
  validation: string; prevalence: number; climate_pr_auc: number; month_only_pr_auc: number;
  location_only_pr_auc: number; beats_both_baselines: boolean;
}
export interface Reliability { level: "supported" | "weak" | "not_reliable"; label: string; reasons: string[] }
export interface GenusResult {
  model: string; months: Record<string, MonthLayer>; validation: ValidationRow[];
  background_sensitivity_rank_correlation: number | null; reliability: Reliability;
}
export interface SuitabilityData {
  info: Record<string, string | number>;
  cell_deg: number;
  cells: [number, number, number][]; // lat, lon, sampled
  genera: Record<string, GenusResult>;
  coastline: [number, number][][];
  caveats: string[];
}
export interface CellRecords {
  lat: number; lon: number; cell_months: number; records: number; Aedes: number; Anopheles: number; Culex: number;
  first_year: number; last_year: number;
}
export interface Driver { variable: string; name: string; pr_auc_drop: number }
export interface ExploreContext { records: CellRecords[]; drivers: Record<string, Driver[]>; records_note: string }

export interface WeatherWindow {
  days: number; from: string; to: string; rain_days: number;
  T2M: number | null; T2M_MIN: number | null; T2M_MAX: number | null; PRECTOTCORR: number | null; RH2M: number | null; WS2M: number | null;
}
export interface Weather {
  location: { lat: number; lon: number };
  observed: { last_date: string | null; windows: Record<string, WeatherWindow>; source: string };
  normal: { month?: number; month_name?: string; period?: string; T2M?: number; RH2M?: number; WS2M?: number; PRECTOTCORR_month?: number };
  explanations: { factor: string; basis: string; text: string }[];
  forecast: null;
  forecast_note: string;
}

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December"];
export const cellKey = (lat: number, lon: number) => `${lat.toFixed(2)},${lon.toFixed(2)}`;

/** Linear blend through a list of hex colours, t in 0..1. */
export function ramp(stops: string[], t: number): string {
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x)), k = x - i;
  const a = parseInt(stops[i].slice(1), 16), b = parseInt(stops[i + 1].slice(1), 16);
  const ch = (s: number) => Math.round(((a >> s) & 255) * (1 - k) + ((b >> s) & 255) * k);
  return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
}
