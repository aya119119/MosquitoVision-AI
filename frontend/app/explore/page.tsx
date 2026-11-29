import { Suspense } from "react";
import { ExploreMap } from "@/components/ExploreMap";

export default function ExplorePage() {
  return (
    <section className="mx-auto max-w-[96rem] animate-rise px-5 py-8">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Understand · Anticipate</p>
          <h1 className="mt-2 font-display text-3xl text-ink sm:text-4xl">Explore the study area</h1>
        </div>
        <p className="max-w-xl text-sm leading-6 text-ink/70">Suitability is a model&apos;s estimate of how much a place&apos;s
          weather resembles places where a genus was recorded. It is not presence, abundance or risk.</p>
      </div>
      <Suspense fallback={<p className="mt-16 text-center text-ink/60">Loading the map…</p>}>
        <ExploreMap />
      </Suspense>
    </section>
  );
}
