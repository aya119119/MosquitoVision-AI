import { SuitabilityMap } from "@/components/SuitabilityMap";

export default function SuitabilityPage() {
  return (
    <section className="mx-auto max-w-7xl px-5 py-12">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Environment · Aedes</p>
      <h1 className="mt-3 font-display text-4xl text-ink sm:text-5xl">Relative suitability through the year</h1>
      <p className="mt-4 max-w-3xl text-lg leading-8 text-ink/70">
        Which places and months have weather that resembles where Aedes mosquitoes were recorded. Press play to watch the
        seasons change, or click a place to see its year.</p>
      <SuitabilityMap />
    </section>
  );
}
