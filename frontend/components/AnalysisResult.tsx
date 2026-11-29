"use client";

/* eslint-disable @next/next/no-img-element -- pictures come from the local API */
import Link from "next/link";
import { DetectionImage, DetectionNotice } from "@/components/DetectionImage";
import { API_URL, Detection } from "@/lib/api";

type NotRun = { status: "not_run" | "not_available"; reason: string };
export interface SecondStageV2 {
  status: "ok"; model_version: string; label: string; probabilities: Record<string, number>;
  top_probability: number; review_recommended: boolean; review_threshold: number;
}
export interface UploadResult {
  observation_id: string;
  prediction_id: string;
  image_url: string;
  prediction: {
    label: string; confidence: number; probabilities: Record<string, number>; certain: boolean; disclaimer: string;
    detection: Detection | null;
    segmentation?: { status: "ok"; area_share: number; note: string } | NotRun;
    classifier_v2?: SecondStageV2 | NotRun;
    morphology?: NotRun;
  };
}
export interface Demo { file: string; source_file: string; dataset_label: string; genus: string }

function Bars({ probabilities }: { probabilities: Record<string, number> }) {
  return (
    <div className="mt-3 space-y-2">
      {Object.entries(probabilities).sort((a, b) => b[1] - a[1]).map(([name, p]) => (
        <div key={name} className="grid grid-cols-[5.5rem_1fr_3rem] items-center gap-3 text-sm">
          <span>{name}</span>
          <span className="h-2 rounded-full bg-sand"><span className="block h-2 rounded-full bg-forest" style={{ width: `${Math.round(p * 100)}%` }} /></span>
          <span className="text-right tabular-nums text-ink/70">{Math.round(p * 100)}%</span>
        </div>
      ))}
    </div>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-line pt-5 first:border-0 first:pt-0">
      <p className="flex items-center gap-2 text-sm font-semibold text-ink">
        <span className="grid h-6 w-6 place-items-center rounded-full bg-mint text-xs text-forest">{n}</span>{title}</p>
      <div className="mt-3">{children}</div>
    </section>
  );
}

const visual = (r: UploadResult, kind: string) => `${API_URL}/api/observations/${r.observation_id}/visual/${kind}`;

export function AnalysisResult({ result, demo }: { result: UploadResult; demo: Demo | null }) {
  const p = result.prediction;
  const v2 = p.classifier_v2?.status === "ok" ? (p.classifier_v2 as SecondStageV2) : null;
  const seg = p.segmentation?.status === "ok" ? (p.segmentation as { area_share: number; note: string }) : null;
  return (
    <div className="animate-rise space-y-6 rounded-3xl border border-line bg-white p-6">
      <div className="flex flex-wrap items-center gap-2">
        <span className="rounded-full bg-mint px-3 py-1 text-xs font-semibold text-forest">AI visual observation</span>
        <span className="rounded-full bg-sand px-3 py-1 text-xs text-ink/70">not expert-verified</span>
        {demo && <span className="rounded-full bg-evergreen px-3 py-1 text-xs text-mint">demonstration image</span>}
      </div>

      <Step n={1} title="Detection · YOLOv8n">
        <DetectionImage src={`${API_URL}${result.image_url}`} alt="Analysed photo with detector boxes" detection={p.detection} />
        <div className="mt-3"><DetectionNotice detection={p.detection} /></div>
      </Step>

      <Step n={2} title="Outline · U-Net segmentation">
        {seg ? (
          <div className="grid gap-4 sm:grid-cols-[12rem_1fr] sm:items-start">
            <img src={visual(result, "mask")} alt="Crop around the mosquito with the U-Net outline in orange" className="w-full rounded-2xl" />
            <p className="text-sm leading-6 text-ink/70">The mosquito covers <b className="text-ink">{Math.round(seg.area_share * 100)}%</b> of
              the crop (orange). {seg.note}</p>
          </div>
        ) : <p className="text-sm text-ink/60">{(p.segmentation as NotRun | undefined)?.reason ?? "Not run for this observation."}</p>}
      </Step>

      <Step n={3} title="Genus · two classifiers">
        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-2xl bg-paper p-4">
            <p className="text-xs text-ink/60">Classifier V2 · ConvNeXt-Tiny on the crop</p>
            {v2 ? (
              <>
                <p className="font-display text-2xl text-ink">{v2.label}</p>
                <Bars probabilities={v2.probabilities} />
                <p className={`mt-3 rounded-xl px-3 py-2 text-xs leading-5 ${v2.review_recommended ? "bg-terracotta/10 text-[#8a4a30]" : "bg-mint/60 text-forest"}`}>
                  {v2.review_recommended
                    ? `Uncertain: top score ${Math.round(v2.top_probability * 100)}% is below ${Math.round(v2.review_threshold * 100)}%, the level 95% of validation crops reach. Expert review recommended.`
                    : `Top score ${Math.round(v2.top_probability * 100)}% is above the review level (${Math.round(v2.review_threshold * 100)}%). Still an AI answer.`}</p>
                <p className="mt-2 text-xs leading-5 text-ink/60">Trained on Mosquito Alert crops (quick baseline): about 96% accurate on its
                  own test crops but about 46% on another dataset; Anopheles is weak (13 test crops).</p>
              </>
            ) : <p className="mt-1 text-sm text-ink/60">{(p.classifier_v2 as NotRun | undefined)?.reason ?? "Not run for this observation."}</p>}
          </div>
          <div className="rounded-2xl bg-paper p-4">
            <p className="text-xs text-ink/60">Baseline V1 · CNN on the whole photo (frozen)</p>
            <p className="font-display text-2xl text-ink">{p.label}</p>
            <Bars probabilities={p.probabilities} />
            <p className="mt-3 text-xs leading-5 text-ink/60">Trained on a small, different dataset whose backgrounds it partly learnt.
              Raw scores, not calibrated. {p.disclaimer}</p>
          </div>
        </div>
      </Step>

      {v2 && (
        <Step n={4} title="Where the evidence comes from · Grad-CAM">
          <div className="grid gap-4 sm:grid-cols-[12rem_1fr] sm:items-start">
            <img src={visual(result, "cam")} alt="Grad-CAM heatmap over the crop" className="w-full rounded-2xl" />
            <p className="text-sm leading-6 text-ink/70">Warm colours mark the image regions that pushed Classifier V2 towards
              {" "}<b className="text-ink">{v2.label}</b>. Heat on the mosquito is reassuring; heat on the background suggests a shortcut.
              It is an explanation aid, not proof.</p>
          </div>
        </Step>
      )}

      <Step n={v2 ? 5 : 4} title="Morphology">
        <p className="text-sm leading-6 text-ink/60">{p.morphology?.reason ?? "Not available."}</p>
      </Step>

      {demo && (
        <div className="rounded-2xl bg-sand/70 p-4 text-sm leading-6">
          <p><b>Dataset label:</b> {demo.genus} ({demo.dataset_label}).{" "}
            {v2 && <>Classifier V2: <b>{v2.label}</b> ({v2.label === demo.genus ? "matches" : "does not match"}). </>}
            Baseline V1: <b>{p.label}</b> ({p.label === demo.genus ? "matches" : "does not match"}).</p>
          <p className="mt-1 text-ink/70">This demo photo comes from the Mosquito Alert test set, the same source Classifier V2 and the detector
            were trained on (they never saw this photo), so V2 is on familiar ground here; V1 is not. Results are shown as returned.</p>
        </div>
      )}
      <Link href="/expert" className="inline-flex text-sm font-semibold text-forest underline underline-offset-4">
        Send to the expert verification queue →</Link>
    </div>
  );
}
