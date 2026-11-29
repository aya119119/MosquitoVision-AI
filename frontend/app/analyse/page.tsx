import { VisualAnalysis } from "@/components/VisualAnalysis";

export default function AnalysePage() {
  return (
    <section className="mx-auto max-w-7xl px-5 py-12">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">See · Visual analysis</p>
      <h1 className="mt-3 font-display text-4xl text-ink sm:text-5xl">Analyse a mosquito photo</h1>
      <p className="mt-4 max-w-2xl text-lg leading-8 text-ink/70">
        The detector finds the mosquito, U-Net outlines it, Classifier V2 names a genus from the crop (with Grad-CAM
        and an uncertainty flag) and the original Baseline V1 gives a second opinion. All are AI outputs, kept separate
        from expert decisions.</p>
      <div className="mt-10"><VisualAnalysis /></div>
    </section>
  );
}
