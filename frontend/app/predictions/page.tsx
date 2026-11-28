import { SuitabilityMap } from "@/components/SuitabilityMap";

export default function SuitabilityPage() {
  return (
    <section className="mx-auto max-w-6xl px-5 py-12">
      <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">Phases 6–8 · Environmental prediction</p>
      <h1 className="mt-3 text-4xl font-semibold tracking-tight text-ink">Relative suitability</h1>
      <p className="mt-4 max-w-3xl text-lg leading-8 text-slate-600">
        How much the weather of each 0.5° cell and month resembles the weather where a genus was recorded in GBIF,
        compared with where other mosquitoes were recorded. Higher means &quot;more similar&quot;, not &quot;mosquitoes are
        there&quot;. Results come from <code className="break-all">notebooks/03_environmental_suitability.ipynb</code>.
      </p>
      <SuitabilityMap />
    </section>
  );
}
