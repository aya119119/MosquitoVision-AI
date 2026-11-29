"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { PriorityPanel } from "@/components/PriorityPanel";
import { API_URL, apiRequest, Prediction, Summary } from "@/lib/api";

const empty: Summary = { observations: 0, ai_predictions: 0, expert_verifications: 0, pending_expert_review: 0 };
interface FieldSummary { investigations: number; by_status: Record<string, number>; verified_found: number }
interface FieldItem { investigation_id: string; genus: string; lat: number; lon: number; status: string; created_at: string }
const ACTIVE = ["planned", "in_progress", "completed", "insufficient_evidence"];
const STATUS: Record<string, [string, string]> = {
  planned: ["Planned", "bg-sand text-ink"], in_progress: ["In progress", "bg-[#dfe8ef] text-[#28465a]"],
  completed: ["Completed", "bg-mint text-forest"], awaiting_verification: ["Awaiting expert", "bg-amber-100 text-amber-900"],
  verified: ["Verified", "bg-forest text-paper"], rejected: ["Rejected", "bg-terracotta/20 text-[#8a4a30]"],
  insufficient_evidence: ["More evidence needed", "bg-terracotta/10 text-[#8a4a30]"], cancelled: ["Cancelled", "bg-white text-ink/50"],
};

export default function DashboardPage() {
  const [summary, setSummary] = useState<Summary>(empty);
  const [recent, setRecent] = useState<Prediction[]>([]);
  const [field, setField] = useState<FieldSummary | null>(null);
  const [visits, setVisits] = useState<FieldItem[]>([]);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [hidden, setHidden] = useState(false);
  const [high, setHigh] = useState<{ genus: string; n: number } | null>(null);
  const onCounts = useCallback((genus: string, n: number) => setHigh({ genus, n }), []);

  const refresh = useCallback(async () => {
    try {
      const [counts, observations, f, list] = await Promise.all([
        apiRequest<Summary>("/api/summary"),
        apiRequest<{ items: Prediction[]; public_mode?: boolean }>("/api/observations"),
        apiRequest<FieldSummary>("/api/investigations/summary"),
        apiRequest<{ items: FieldItem[] }>("/api/investigations"),
      ]);
      setSummary(counts); setRecent(observations.items.slice(0, 4)); setHidden(!!observations.public_mode);
      setField(f); setVisits(list.items.slice(0, 5)); setConnected(true);
    } catch {
      setConnected(false);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const active = field ? ACTIVE.reduce((n, s) => n + (field.by_status[s] ?? 0), 0) : 0;
  const waiting = (field?.by_status.awaiting_verification ?? 0) + summary.pending_expert_review;
  const kpis: [string, string | number, string, string][] = [
    [`High-priority places · ${high?.genus ?? "Aedes"}`, high?.n ?? "…", "to consider for a visit", "/explore?layer=priority"],
    ["Field visits under way", active, "planned or in progress", "/investigations"],
    ["Waiting for an expert", waiting, "field findings and photo analyses", "/investigations"],
    ["Confirmed by experts", (field?.verified_found ?? 0) + summary.expert_verifications, "verified findings and photo decisions", "/expert"],
  ];

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-5 pb-16 pt-10">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Dashboard</p>
          <h1 className="mt-2 font-display text-4xl text-ink">Mosquito surveillance today</h1>
        </div>
        <span className={`flex items-center gap-2 rounded-full px-3 py-1.5 text-xs ${connected === false ? "bg-terracotta/10 text-[#8a4a30]" : "bg-mint text-forest"}`}>
          <span className={`h-2 w-2 rounded-full ${connected === false ? "bg-terracotta" : "bg-forest"}`} />
          {connected === null ? "Connecting…" : connected ? "Live data" : `API not reachable (${API_URL})`}
        </span>
      </header>

      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="Key numbers">
        {kpis.map(([label, n, hint, href]) => (
          <Link key={label} href={href} className="rounded-2xl border border-line bg-white px-5 py-4 transition hover:border-forest">
            <p className="text-xs text-ink/60">{label}</p>
            <p className="mt-1 text-3xl font-semibold tabular-nums text-ink">{n}</p>
            <p className="text-xs text-ink/50">{hint}</p>
          </Link>
        ))}
      </section>

      <PriorityPanel onCounts={onCounts} />

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-3xl border border-line bg-white p-6">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-ink">Field visits</h2>
            <Link href="/investigations" className="text-sm font-semibold text-forest">All visits →</Link>
          </div>
          {visits.length === 0 ? (
            <p className="mt-4 text-sm leading-6 text-ink/60">No field visit yet. Choose &quot;Plan visit&quot; next to a place above.</p>
          ) : (
            <ul className="mt-3 divide-y divide-line">
              {visits.map((v) => (
                <li key={v.investigation_id} className="flex items-center justify-between gap-3 py-2.5 text-sm">
                  <span className="min-w-0 truncate">{v.genus} · {v.lat.toFixed(2)}°, {v.lon.toFixed(2)}°
                    <span className="ml-2 text-xs text-ink/50">{v.created_at.slice(0, 10)}</span></span>
                  <span className={`shrink-0 rounded-full px-2.5 py-0.5 text-xs font-semibold ${(STATUS[v.status] ?? ["", ""])[1]}`}>{(STATUS[v.status] ?? [v.status])[0]}</span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="rounded-3xl border border-line bg-white p-6">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-ink">Latest photo analyses</h2>
            <Link href="/analyse" className="text-sm font-semibold text-forest">Analyse a photo →</Link>
          </div>
          {recent.length === 0 ? (
            <p className="mt-4 text-sm leading-6 text-ink/60">{hidden ? "On the public demo, visitors' photos are private and not listed."
              : "No photo analysed yet. Try one of the demo photos on the Analyse page."}</p>
          ) : (
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {recent.map((item) => (
                <div key={item.prediction_id} className="overflow-hidden rounded-2xl border border-line">
                  {/* eslint-disable-next-line @next/next/no-img-element -- served by the local API */}
                  <img src={`${API_URL}${item.image_url}`} alt={`Photo analysed as ${item.predicted_label}`} className="aspect-square w-full object-cover" />
                  <p className="px-2 py-1.5 text-xs">
                    <b>{item.model_output?.classifier_v2?.status === "ok" ? item.model_output.classifier_v2.label : item.predicted_label}</b>
                    <span className="block text-ink/50">{item.decision ? `expert: ${item.decision}` : "AI · not verified"}</span>
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      <p className="text-center text-xs text-ink/50">
        <Link href="/results" className="underline">Measured results</Link> · <Link href="/expert" className="underline">Expert portal</Link> ·{" "}
        <Link href="/about" className="underline">Limitations and licences</Link></p>
    </div>
  );
}
