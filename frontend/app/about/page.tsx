import Link from "next/link";

const MODELS = [
  ["Detector", "YOLOv8n trained on Mosquito Alert 2023 photos. Finds the mosquito and draws a box. Ultralytics (AGPL-3.0)."],
  ["U-Net segmentation", "ResNet-34 U-Net trained on 206 masks that are mostly unchecked SAM 2 drafts (SAM 2: Meta, Apache-2.0). Its test scores are agreement with those masks, not measured accuracy."],
  ["Classifier V2", "Frozen ImageNet ConvNeXt-Tiny (torchvision, BSD-3) with a linear layer trained on Mosquito Alert crops. A quick baseline: strong on its own dataset, weak on other photos and on Anopheles. Grad-CAM shows where its evidence comes from."],
  ["Baseline V1", "The original frozen CNN, kept unchanged. It learnt part of its dataset's backgrounds; its score is not calibrated."],
  ["Suitability models", "Random Forest per genus on GBIF records and NASA POWER weather. Only the Aedes model passed its checks; Anopheles and Culex maps are marked not reliable."],
];

const DATA = [
  ["Mosquito Alert 2023", "doi:10.5281/zenodo.15063886, Mosquito Alert Community, CC BY-NC-SA 4.0. Training data of the detector, U-Net and Classifier V2, and source of the three demo photos. Everything derived from it is non-commercial and share-alike."],
  ["MosqVision-3K", "Zenodo record 14238701. Training data of Baseline V1 and an external test set."],
  ["GBIF", "Mosquito occurrence records from the GBIF.org search API (no DOI yet: make a GBIF download before publishing)."],
  ["NASA POWER", "Daily weather and climate normals: NASA Langley Research Center POWER Project."],
  ["Natural Earth", "Coastlines and country outlines (public domain)."],
];

export default function AboutPage() {
  return (
    <section className="mx-auto max-w-4xl px-5 py-14">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Project information</p>
      <h1 className="mt-3 font-display text-4xl text-ink sm:text-5xl">Limitations and licences</h1>

      <div className="mt-8 space-y-4 leading-7 text-ink/80">
        <p>MosquitoVision AI is a research prototype. It does not diagnose disease, detect infection, establish mosquito
          presence or predict outbreaks. A model output from a photo is not an expert identification, and a suitability
          estimate is not a confirmed occurrence.</p>
        <p>Expert verification is stored separately from AI predictions. No expert accounts, comments or verified results
          are pre-populated. No weather forecast is connected.</p>
      </div>

      <h2 className="mt-10 text-xl font-semibold text-ink">Models</h2>
      <dl className="mt-4 divide-y divide-line rounded-3xl border border-line bg-white">
        {MODELS.map(([name, text]) => (
          <div key={name} className="grid gap-1 p-5 sm:grid-cols-[11rem_1fr]">
            <dt className="font-semibold text-ink">{name}</dt><dd className="text-sm leading-6 text-ink/75">{text}</dd>
          </div>
        ))}
      </dl>

      <h2 className="mt-10 text-xl font-semibold text-ink">Data and credits</h2>
      <dl className="mt-4 divide-y divide-line rounded-3xl border border-line bg-white">
        {DATA.map(([name, text]) => (
          <div key={name} className="grid gap-1 p-5 sm:grid-cols-[11rem_1fr]">
            <dt className="font-semibold text-ink">{name}</dt><dd className="text-sm leading-6 text-ink/75">{text}</dd>
          </div>
        ))}
      </dl>

      <p className="mt-8 text-sm leading-6 text-ink/70">Original project code: MIT licence. Dataset and model terms stay
        separate; any use of Mosquito Alert-derived weights or pictures must be non-commercial and share-alike.</p>
      <div className="mt-6 flex flex-wrap gap-3">
        <Link href="/results" className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper">See every measured result</Link>
        <Link href="/" className="rounded-full border border-line px-5 py-2.5 text-sm font-semibold text-ink">Back to the globe</Link>
      </div>
    </section>
  );
}
