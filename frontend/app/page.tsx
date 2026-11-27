"use client";

import Link from "next/link";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { DetectionImage, DetectionNotice } from "@/components/DetectionImage";
import { API_URL, apiRequest, Detection, Prediction, Summary } from "@/lib/api";

interface UploadResult {
  observation_id: string;
  prediction_id: string;
  image_url: string;
  prediction: {
    label: string;
    confidence: number;
    probabilities: Record<string, number>;
    certain: boolean;
    disclaimer: string;
    detection: Detection | null;
  };
}

const emptySummary: Summary = {
  observations: 0,
  ai_predictions: 0,
  expert_verifications: 0,
  pending_expert_review: 0,
};

export default function HomePage() {
  const [summary, setSummary] = useState<Summary>(emptySummary);
  const [recent, setRecent] = useState<Prediction[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [locationConsent, setLocationConsent] = useState(false);
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [result, setResult] = useState<UploadResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [connected, setConnected] = useState<boolean | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [counts, observations] = await Promise.all([
        apiRequest<Summary>("/api/summary"),
        apiRequest<{ items: Prediction[] }>("/api/observations"),
      ]);
      setSummary(counts);
      setRecent(observations.items.slice(0, 5));
      setConnected(true);
    } catch {
      setConnected(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function submitImage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    setError("");
    setResult(null);
    if (!selectedFile) {
      setError("Choose a mosquito image before submitting.");
      return;
    }
    if (selectedFile.size > 5 * 1024 * 1024) {
      setError("Image uploads are limited to 5 MB.");
      return;
    }

    const body = new FormData();
    body.append("file", selectedFile);
    body.append("location_consent", String(locationConsent));
    if (locationConsent) {
      body.append("latitude", latitude);
      body.append("longitude", longitude);
    }
    setLoading(true);
    try {
      const prediction = await apiRequest<UploadResult>("/api/observations", {
        method: "POST",
        body,
      });
      setResult(prediction);
      setSelectedFile(null);
      form.reset();
      setLocationConsent(false);
      setLatitude("");
      setLongitude("");
      await refresh();
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The image could not be analyzed.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-5 pb-16">
      <section className="grid gap-8 pb-12 pt-12 lg:grid-cols-[1.3fr_0.7fr] lg:items-end">
        <div>
          <p className="inline-flex items-center gap-2 rounded-full border border-line bg-white/80 px-3 py-1.5 text-xs font-semibold uppercase tracking-[0.16em] text-forest">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            Local research workspace
          </p>
          <h1 className="mt-6 max-w-3xl text-4xl font-semibold leading-tight tracking-tight text-ink sm:text-6xl">
            Mosquito observations, with evidence and uncertainty in view.
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-8 text-slate-600">
            Analyze a photo with the frozen Baseline V1 model, save the AI
            output, and send it to the separate expert-verification workflow.
          </p>
        </div>
        <div className="rounded-3xl bg-forest p-6 text-white shadow-card">
          <p className="text-sm font-medium text-emerald-100">
            Service connection
          </p>
          <p className="mt-2 text-2xl font-semibold">
            {connected === null
              ? "Checking local API…"
              : connected
                ? "API connected"
                : "API not connected"}
          </p>
          <p className="mt-3 break-all text-xs leading-5 text-emerald-100/80">
            {API_URL}
          </p>
          {!connected && (
            <p className="mt-4 text-sm leading-6 text-emerald-50">
              Start the FastAPI service using the local setup instructions.
            </p>
          )}
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-label="Local record counts">
        {[
          ["Saved observations", summary.observations],
          ["AI predictions", summary.ai_predictions],
          ["Awaiting expert review", summary.pending_expert_review],
          ["Expert decisions", summary.expert_verifications],
        ].map(([label, count]) => (
          <div key={label} className="rounded-3xl border border-line bg-white p-5 shadow-card">
            <p className="text-sm text-slate-500">{label}</p>
            <p className="mt-3 text-3xl font-semibold tracking-tight text-ink">
              {count}
            </p>
            <p className="mt-2 text-xs text-slate-400">From this local database</p>
          </div>
        ))}
      </section>

      <section className="mt-12 grid gap-6 lg:grid-cols-[1fr_0.82fr]">
        <div className="rounded-3xl border border-line bg-white p-6 shadow-card sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-[0.18em] text-forest">
                Visual intelligence · Baseline V1
              </p>
              <h2 className="mt-2 text-2xl font-semibold text-ink">
                Analyze a photo
              </h2>
            </div>
            <span className="rounded-full bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
              Research only
            </span>
          </div>
          <p className="mt-3 max-w-2xl leading-7 text-slate-600">
            Uploads are stored locally under a random ID. Location is optional
            and is saved only with your consent, rounded to two decimals.
          </p>
          <form onSubmit={submitImage} className="mt-6 space-y-5">
            <label className="block rounded-2xl border-2 border-dashed border-line bg-paper px-5 py-8 text-center transition hover:border-forest">
              <span className="block font-semibold text-ink">
                {selectedFile ? selectedFile.name : "Choose a JPG, PNG, or WebP"}
              </span>
              <span className="mt-2 block text-sm text-slate-500">
                Maximum file size: 5 MB
              </span>
              <input
                className="sr-only"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(event) =>
                  setSelectedFile(event.currentTarget.files?.[0] ?? null)
                }
              />
            </label>
            <label className="flex items-start gap-3 text-sm leading-6 text-slate-600">
              <input
                className="mt-1 h-4 w-4 accent-forest"
                type="checkbox"
                checked={locationConsent}
                onChange={(event) => setLocationConsent(event.currentTarget.checked)}
              />
              <span>
                I explicitly consent to storing an approximate location for this
                observation.
              </span>
            </label>
            {locationConsent && (
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="text-sm font-medium text-slate-600">
                  Latitude
                  <input
                    className="mt-2 w-full rounded-xl border border-line px-3 py-2 text-ink"
                    type="number"
                    min="-90"
                    max="90"
                    step="any"
                    required
                    value={latitude}
                    onChange={(event) => setLatitude(event.currentTarget.value)}
                  />
                </label>
                <label className="text-sm font-medium text-slate-600">
                  Longitude
                  <input
                    className="mt-2 w-full rounded-xl border border-line px-3 py-2 text-ink"
                    type="number"
                    min="-180"
                    max="180"
                    step="any"
                    required
                    value={longitude}
                    onChange={(event) => setLongitude(event.currentTarget.value)}
                  />
                </label>
              </div>
            )}
            {error && (
              <p role="alert" className="rounded-xl bg-red-50 px-4 py-3 text-sm text-red-800">
                {error}
              </p>
            )}
            <button
              className="w-full rounded-full bg-forest px-5 py-3 font-semibold text-white transition hover:bg-ink disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto"
              type="submit"
              disabled={loading || connected === false}
            >
              {loading ? "Analyzing…" : "Analyze and save prediction"}
            </button>
          </form>

          {result && (
            <div className="mt-7 rounded-2xl border border-emerald-200 bg-emerald-50 p-5">
              <p className="text-xs font-bold uppercase tracking-[0.15em] text-forest">
                AI output · not expert-verified
              </p>
              <p className="mt-2 text-2xl font-semibold text-ink">
                {result.prediction.label}
                <span className="ml-2 text-base font-medium text-slate-600">
                  raw score {Math.round(result.prediction.confidence * 100)}%
                </span>
              </p>
              <p className="mt-2 text-sm leading-6 text-slate-600">
                Baseline V1&apos;s legacy confidence flag is not calibrated and
                does not measure reliability. {result.prediction.disclaimer}
              </p>
              <div className="mt-4 space-y-3">
                <DetectionNotice detection={result.prediction.detection} />
                <DetectionImage
                  src={`${API_URL}${result.image_url}`}
                  alt="Your submitted photo with detector boxes"
                  detection={result.prediction.detection}
                />
              </div>
              <Link
                href="/expert"
                className="mt-4 inline-flex text-sm font-semibold text-forest underline underline-offset-4"
              >
                Open expert verification portal
              </Link>
            </div>
          )}
        </div>

        <aside className="space-y-6">
          <div className="rounded-3xl border border-line bg-white p-6 shadow-card">
            <p className="text-xs font-bold uppercase tracking-[0.18em] text-forest">
              Verification workflow
            </p>
            <h2 className="mt-2 text-2xl font-semibold text-ink">
              AI output stays separate from expert decisions.
            </h2>
            <p className="mt-3 leading-7 text-slate-600">
              Configured experts can approve, correct, or reject predictions
              and leave a scientific comment. No expert identity or review is
              fabricated.
            </p>
            <Link
              href="/expert"
              className="mt-5 inline-flex rounded-full border border-forest px-4 py-2.5 text-sm font-semibold text-forest hover:bg-leaf"
            >
              Go to expert portal
            </Link>
          </div>
          <div className="rounded-3xl border border-line bg-white p-6 shadow-card">
            <p className="text-xs font-bold uppercase tracking-[0.18em] text-forest">
              Research roadmap
            </p>
            <div className="mt-4 space-y-4">
              <RoadmapRow number="01" title="Dataset audits" state="In progress" />
              <RoadmapRow number="02" title="Mosquito detection" state="Baseline trained" />
              <RoadmapRow number="03" title="Segmentation and classifier V2" state="Next" />
              <RoadmapRow number="04" title="Environmental suitability" state="Data-dependent" />
            </div>
            <Link
              href="/about"
              className="mt-5 inline-flex text-sm font-semibold text-forest underline underline-offset-4"
            >
              Read limitations and licensing
            </Link>
          </div>
        </aside>
      </section>

      <section className="mt-12">
        <div className="flex items-end justify-between gap-4">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.18em] text-forest">
              Local records
            </p>
            <h2 className="mt-2 text-2xl font-semibold text-ink">
              Recent observations
            </h2>
          </div>
          <Link href="/expert" className="text-sm font-semibold text-forest">
            Review queue →
          </Link>
        </div>
        {recent.length === 0 ? (
          <p className="mt-5 rounded-2xl border border-dashed border-line bg-white/70 p-6 text-slate-500">
            No observations saved yet. Upload an image to create an AI
            prediction; it will remain unverified until an expert records a
            decision.
          </p>
        ) : (
          <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {recent.map((item) => (
              <article
                key={item.prediction_id}
                className="overflow-hidden rounded-3xl border border-line bg-white shadow-card"
              >
                <div className="relative aspect-[4/3] bg-paper">
                  {/* eslint-disable-next-line @next/next/no-img-element -- served by the local API */}
                  <img
                    src={`${API_URL}${item.image_url}`}
                    alt={`Observation predicted as ${item.predicted_label}`}
                    className="h-full w-full object-cover"
                  />
                </div>
                <div className="p-5">
                  <p className="font-semibold text-ink">{item.predicted_label}</p>
                  <p className="mt-1 text-sm text-slate-500">
                    AI raw score {Math.round(item.confidence * 100)}% ·{" "}
                    {item.decision
                      ? `expert ${item.decision}`
                      : "awaiting expert review"}
                  </p>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function RoadmapRow({
  number,
  title,
  state,
}: {
  number: string;
  title: string;
  state: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-line pb-3 last:border-0 last:pb-0">
      <div className="flex items-center gap-3">
        <span className="grid h-8 w-8 place-items-center rounded-xl bg-leaf text-xs font-bold text-forest">
          {number}
        </span>
        <span className="text-sm font-semibold text-ink">{title}</span>
      </div>
      <span className="text-right text-xs text-slate-500">{state}</span>
    </div>
  );
}
