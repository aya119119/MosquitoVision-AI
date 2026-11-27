import Link from "next/link";

export default function AboutPage() {
  return (
    <section className="mx-auto max-w-4xl px-5 py-14">
      <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">
        Project information
      </p>
      <h1 className="mt-3 text-4xl font-semibold tracking-tight text-ink">
        Research boundaries and licenses
      </h1>
      <div className="mt-8 space-y-5 rounded-3xl border border-line bg-white p-6 leading-7 text-slate-600 shadow-card sm:p-8">
        <p>
          MosquitoVision AI is a research prototype. It does not diagnose
          disease, detect infection, establish mosquito presence, or predict
          disease outbreaks. A model output from a photo is not an expert
          identification.
        </p>
        <p>
          Baseline V1 is a frozen classifier with known dataset leakage,
          background shortcut, and calibration limitations. Its confidence
          score must not be interpreted as calibrated reliability.
        </p>
        <p>
          The optional mosquito detector was trained on the AI Mosquito Alert Challenge Dataset 2023
          (doi:10.5281/zenodo.15063886), credit: Mosquito Alert Community, CC BY-NC-SA 4.0, using Ultralytics
          (AGPL-3.0). Its scores are preliminary: the validation split contained no Culex images, and it has not been
          tested on photos without mosquitoes from that dataset.
        </p>
        <p>
          Original project code is licensed under MIT. Dataset and model terms
          remain separate: in particular, Mosquito Alert-derived data and
          weights are CC BY-NC-SA 4.0, non-commercial, and share-alike. Cite
          GBIF download DOIs and NASA POWER when those outputs are available.
        </p>
        <p>
          Expert verification is stored separately from AI predictions. No
          expert accounts, comments, or verified results are pre-populated.
        </p>
        <Link
          href="/"
          className="inline-flex rounded-full bg-forest px-5 py-3 text-sm font-semibold text-white hover:bg-ink"
        >
          Return to overview
        </Link>
      </div>
    </section>
  );
}
