"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { PriorityPanel } from "@/components/PriorityPanel";
import { API_URL, apiRequest, Prediction, Summary } from "@/lib/api";

const empty: Summary = { observations: 0, ai_predictions: 0, expert_verifications: 0, pending_expert_review: 0 };

const PILLARS = [
  { word: "See", title: "Detect and identify", text: "Upload a photo, or try a demo: the detector finds the mosquito and a classifier suggests its genus.",
    href: "/analyse", action: "Analyse a photo" },
  { word: "Understand", title: "Read the environment", text: "Pick a place on the map: GBIF records, recent NASA POWER weather and why conditions may suit mosquitoes.",
    href: "/explore", action: "Explore the map" },
  { word: "Anticipate", title: "Prioritise surveillance", text: "Where to look next for each genus, why, and how well that ranking anticipated past first reports.",
    href: "/explore?layer=priority", action: "Show priorities" },
];

export default function DashboardPage() {
  const [summary, setSummary] = useState<Summary>(empty);
  const [recent, setRecent] = useState<Prediction[]>([]);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [hidden, setHidden] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [counts, observations] = await Promise.all([
        apiRequest<Summary>("/api/summary"),
        apiRequest<{ items: Prediction[]; public_mode?: boolean }>("/api/observations"),
      ]);
      setSummary(counts);
      setRecent(observations.items.slice(0, 6));
      setHidden(!!observations.public_mode);
      setConnected(true);
    } catch {
      setConnected(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  return (
    <div className="mx-auto max-w-7xl px-5 pb-16">
      <section className="flex flex-wrap items-end justify-between gap-6 pb-10 pt-12">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Dashboard</p>
          <h1 className="mt-3 max-w-3xl font-display text-4xl leading-tight text-ink sm:text-5xl">
            Mosquito surveillance, with the evidence in view.</h1>
        </div>
        <p className={`flex items-center gap-2 rounded-full px-4 py-2 text-sm ${connected === false ? "bg-terracotta/10 text-[#8a4a30]" : "bg-mint text-forest"}`}>
          <span className={`h-2 w-2 rounded-full ${connected === false ? "bg-terracotta" : "bg-forest"}`} />
          {connected === null ? "Checking the API…" : connected ? "API connected" : `API not reachable at ${API_URL}`}
        </p>
      </section>

      <PriorityPanel />

      <section className="mt-10 grid gap-px overflow-hidden rounded-3xl border border-line bg-line md:grid-cols-3" aria-label="What you can do">
        {PILLARS.map((p) => (
          <Link key={p.word} href={p.href} className="group bg-paper p-7 transition hover:bg-white">
            <p className="font-display text-3xl text-forest">{p.word}</p>
            <p className="mt-4 font-semibold text-ink">{p.title}</p>
            <p className="mt-2 text-sm leading-6 text-ink/70">{p.text}</p>
            <p className="mt-5 text-sm font-semibold text-forest">{p.action} <span className="inline-block transition group-hover:translate-x-1">→</span></p>
          </Link>
        ))}
      </section>

      <section className="mt-10 grid gap-6 sm:grid-cols-2 lg:grid-cols-4" aria-label="Local record counts">
        {[["Saved observations", summary.observations], ["AI predictions", summary.ai_predictions],
          ["Awaiting expert review", summary.pending_expert_review], ["Expert decisions", summary.expert_verifications]].map(([label, n]) => (
          <div key={label} className="border-l-2 border-sage pl-4">
            <p className="text-sm text-ink/60">{label}</p>
            <p className="mt-1 text-3xl font-semibold tabular-nums text-ink">{n}</p>
          </div>
        ))}
      </section>

      <section className="mt-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Local records</p>
            <h2 className="mt-2 text-2xl font-semibold text-ink">Recent AI observations</h2>
          </div>
          <div className="flex gap-4 text-sm font-semibold">
            <Link href="/analyse" className="text-forest">New analysis</Link>
            <Link href="/expert" className="text-forest">Review queue →</Link>
          </div>
        </div>
        {recent.length === 0 ? (
          <p className="mt-5 rounded-2xl border border-dashed border-line bg-white/70 p-6 text-ink/60">
            {hidden ? "On the public demo, visitors' photos are private, so none are listed here. Analyse a photo (or a demo photo) to see the full analysis."
              : "No observations saved yet. Analyse a photo (or a demo photo) to create one; it stays unverified until an expert records a decision."}</p>
        ) : (
          <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {recent.map((item) => (
              <article key={item.prediction_id} className="overflow-hidden rounded-3xl border border-line bg-white">
                <div className="aspect-[4/3] bg-sand">
                  {/* eslint-disable-next-line @next/next/no-img-element -- served by the local API */}
                  <img src={`${API_URL}${item.image_url}`} alt={`Observation predicted as ${item.predicted_label}`} className="h-full w-full object-cover" />
                </div>
                <div className="p-5">
                  <p className="font-semibold text-ink">{item.predicted_label}
                    <span className="ml-2 rounded-full bg-mint px-2 py-0.5 text-xs font-normal text-forest">AI</span></p>
                  {item.model_output?.classifier_v2?.status === "ok" && (
                    <p className="mt-1 text-sm text-ink/70">Classifier V2: <b>{item.model_output.classifier_v2.label}</b>
                      {item.model_output.classifier_v2.review_recommended ? " · flagged for review" : ""}</p>
                  )}
                  <p className="mt-1 text-sm text-ink/60">
                    V1 raw score {Math.round(item.confidence * 100)}% · {item.decision ? `expert ${item.decision}` : "awaiting expert review"}</p>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="mt-14 grid gap-6 lg:grid-cols-2">
        <div className="rounded-3xl bg-forest p-7 text-paper">
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-sage">Verification</p>
          <h2 className="mt-2 text-2xl font-semibold">AI output stays separate from expert decisions.</h2>
          <p className="mt-3 leading-7 text-mint/80">Configured experts approve, correct or reject each AI prediction.
            No expert identity or review is created by the software.</p>
          <Link href="/expert" className="mt-5 inline-flex rounded-full bg-paper px-4 py-2.5 text-sm font-semibold text-forest">Expert portal</Link>
        </div>
        <div className="rounded-3xl border border-line bg-white p-7">
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Evidence</p>
          <h2 className="mt-2 text-2xl font-semibold text-ink">Every measured result in one place.</h2>
          <p className="mt-3 leading-7 text-ink/70">Dataset audit, detector, classifiers, segmentation and the
            suitability models, each with its warnings.</p>
          <div className="mt-5 flex flex-wrap gap-3">
            <Link href="/results" className="rounded-full border border-forest px-4 py-2.5 text-sm font-semibold text-forest">Results</Link>
            <Link href="/about" className="rounded-full border border-line px-4 py-2.5 text-sm font-semibold text-ink">Limitations & licences</Link>
          </div>
        </div>
      </section>
    </div>
  );
}
