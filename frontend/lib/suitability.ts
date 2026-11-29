/** Shapes returned by /api/suitability and /api/explore/* (written by prediction/pipeline.py and app/backend). */

export interface MonthLayer { score: (number | null)[]; spread: (number | null)[]; extrapolated: (number | null)[] }
export interface ValidationRow {
  validation: string; prevalence: number; climate_pr_auc: number; month_only_pr_auc: number;
  location_only_pr_auc: number; beats_both_baselines: boolean;
}
export interface Reliability { level: "supported" | "weak" | "not_reliable"; label: string; reasons: string[] }
export interface GenusResult {
  model: string; months?: Record<string, MonthLayer>; validation: ValidationRow[];
  background_sensitivity_rank_correlation: number | null; reliability: Reliability;
  maps_withheld?: string; // set by the API for models that failed their checks: no map is shown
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

// ------------------------------------------------------------------------------------------- surveillance (Phase 1)
export type PriorityCategory = "high" | "moderate" | "low" | "known_recent_presence" | "insufficient_information";
export type CoverageCategory = "recent_records" | "older_records_only" | "genus_not_recorded" | "no_records";
export interface PriorityCell {
  cell: string; lat: number; lon: number; category: PriorityCategory; score: number; rank: number | null;
  coverage: CoverageCategory; coverage_gap: number; effort_cell_months: number; genus_cell_months: number;
  genus_last_year: number | null; nearby_cells: number; verification_needed: number;
}
export interface PriorityEvaluation {
  status: "evaluated" | "not_evaluated"; reason?: string; cutoff_year?: number; label_window?: number[];
  positives?: number; cells?: number; pr_auc?: number; random_pr_auc?: number; found_top10?: number;
  surveyed_pr_auc?: number; surveyed_random?: number; suitability_used?: boolean;
}
export interface Priorities {
  genus: string; as_of_year: number; weights: Record<string, number>; suitability_used: boolean; inputs_hash: string;
  cells: PriorityCell[]; counts: Record<string, number>; coverage_counts: Record<string, number>;
  evaluation: PriorityEvaluation | null; meaning: string; platform: { confirmed_records: number; unverified_located: number };
}
export interface CellEvidence {
  cell: string; category: PriorityCategory; score: number; rank: number | null; ranked_cells: number;
  coverage: CoverageCategory; coverage_text: string; indicators: Record<string, number | null>;
  contributions: Record<string, number>; weights: Record<string, number>; reasons: string[]; warnings: string[];
  history: { year: number; cell_months: number; genus_cell_months: number; records: number; sources: string[] }[];
  verification_needed: { ai_genus_v1: string | null; ai_genus_v2: string | null; escalation: string[] }[];
  inputs_hash: string; as_of_year: number;
  field_visits: { investigation_id: string; status: string; genus: string;
    findings: { visit_date: string; outcome: string; genus_reported: string | null }[] }[];
}
export const PRIORITY_STYLE: Record<PriorityCategory, { label: string; color: string }> = {
  high: { label: "High priority for investigation", color: "#C87958" },
  moderate: { label: "Moderate priority", color: "#E8BC9C" },
  low: { label: "Low priority", color: "#F1EEE4" },
  known_recent_presence: { label: "Recently recorded (monitor)", color: "#2F6B55" },
  insufficient_information: { label: "Insufficient information", color: "url(#hatch)" },
};
export const COVERAGE_STYLE: Record<CoverageCategory, { label: string; color: string }> = {
  recent_records: { label: "Recorded recently", color: "#163B32" },
  older_records_only: { label: "Recorded, but not recently", color: "#7FA38A" },
  genus_not_recorded: { label: "Other mosquitoes recorded, not this genus", color: "#DCEBDD" },
  no_records: { label: "No mosquito record at all (unknown, not absent)", color: "url(#hatch)" },
};
