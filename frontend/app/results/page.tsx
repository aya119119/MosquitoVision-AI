"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/api";

interface Section {
  id: string;
  title: string;
  status: "measured" | "waiting";
  source: string;
  numbers: { label: string; value: string }[];
  caveats: string[];
  figures: { id: string; caption: string }[];
}

export default function ResultsPage() {
  const [sections, setSections] = useState<Section[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/results`, { cache: "no-store" })
      .then(async (r) => {
        if (!r.ok) throw new Error(`The API answered ${r.status}.`);
        return ((await r.json()) as { sections: Section[] }).sections;
      })
      .then(setSections)
      .catch((e: Error) => setError(`${e.message} Is the Python API running?`));
  }, []);

  const measured = sections?.filter((s) => s.status === "measured").length ?? 0;

  return (
    <section className="mx-auto max-w-6xl px-5 py-12">
      <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">All engines · measured so far</p>
      <h1 className="mt-3 font-display text-4xl text-ink sm:text-5xl">Results</h1>
      <p className="mt-4 max-w-3xl text-lg leading-8 text-slate-600">
        Every number below is read from a result file in the project. A part that has not been run yet says so, and
        each result keeps its warnings next to it.
      </p>
      {error && <p className="mt-6 rounded-2xl border border-line bg-white p-5 text-slate-700">{error}</p>}
      {!sections && !error && <p className="mt-6 text-slate-600">Loading…</p>}
      {sections && <p className="mt-6 text-sm text-slate-600">{measured} of {sections.length} parts have results.</p>}
      <div className="mt-4 grid items-start gap-5 md:grid-cols-2">
        {sections?.map((s) => (
          <article key={s.id} className="min-w-0 rounded-3xl border border-line bg-white p-6 shadow-card">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold text-ink">{s.title}</h2>
              <span className={`rounded-full px-3 py-1 text-xs ${s.status === "measured"
                ? "bg-leaf text-forest" : "bg-amber-100 text-amber-900"}`}>
                {s.status === "measured" ? "measured" : "waiting"}</span>
            </div>
            {s.numbers.length > 0 && (
              <dl className="mt-4 space-y-3">
                {s.numbers.map((n) => (
                  <div key={n.label}>
                    <dt className="text-sm text-slate-600">{n.label}</dt>
                    <dd className="font-semibold text-ink">{n.value}</dd>
                  </div>
                ))}
              </dl>
            )}
            <ul className="mt-4 list-disc space-y-1 pl-5 text-sm leading-6 text-slate-700">
              {s.caveats.map((c) => <li key={c}>{c}</li>)}
            </ul>
            {s.figures.map((f) => (
              <figure key={f.id} className="mt-4">
                <a href={`${API_URL}/api/results/figure/${f.id}`} target="_blank" rel="noreferrer">
                  {/* eslint-disable-next-line @next/next/no-img-element -- report figure served by the local API */}
                  <img src={`${API_URL}/api/results/figure/${f.id}`} alt={f.caption} loading="lazy" className="h-72 w-full rounded-xl border border-line bg-white object-cover object-top" /></a>
                <figcaption className="mt-1 text-xs text-ink/60">{f.caption} (click to enlarge)</figcaption>
              </figure>
            ))}
            <p className="mt-4 break-all text-xs text-slate-500">Source: {s.source}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
