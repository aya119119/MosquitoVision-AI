"use client";

import { useEffect, useRef, useState } from "react";
import { AnalysisResult, Demo, UploadResult } from "@/components/AnalysisResult";
import { API_URL, apiRequest } from "@/lib/api";

const TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX = 5 * 1024 * 1024;

/** Upload or demo photo -> the real Baseline V1 classifier and detector, through the API. Nothing is simulated. */
export function VisualAnalysis({ onSaved }: { onSaved?: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [demo, setDemo] = useState<Demo | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [over, setOver] = useState(false);
  const [consent, setConsent] = useState(false);
  const [lat, setLat] = useState("");
  const [lon, setLon] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<UploadResult | null>(null);
  const [resultDemo, setResultDemo] = useState<Demo | null>(null);
  const [publicMode, setPublicMode] = useState(false);

  useEffect(() => {
    fetch("/demo/demos.json").then((r) => (r.ok ? r.json() : [])).then(setDemos).catch(() => setDemos([]));
    fetch(`${API_URL}/api/health`).then((r) => r.json()).then((h: { public_mode?: boolean }) => setPublicMode(!!h.public_mode)).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(next: File | null, fromDemo: Demo | null = null) {
    setError(""); setResult(null);
    if (!next) { setFile(null); setDemo(null); return; }
    if (!TYPES.includes(next.type)) { setError("Please choose a JPG, PNG or WebP image."); return; }
    if (next.size > MAX) { setError("Images are limited to 5 MB."); return; }
    setFile(next); setDemo(fromDemo);
  }

  async function loadDemo(d: Demo) {
    setError("");
    try {
      const blob = await (await fetch(`/demo/${d.file}`)).blob();
      choose(new File([blob], d.file, { type: "image/jpeg" }), d);
    } catch {
      setError("The demonstration photo could not be loaded.");
    }
  }

  async function analyse() {
    if (!file) return;
    setBusy(true); setError(""); setResult(null);
    const body = new FormData();
    body.append("file", file);
    body.append("location_consent", String(consent));
    if (consent) { body.append("latitude", lat); body.append("longitude", lon); }
    try {
      setResult(await apiRequest<UploadResult>("/api/observations", { method: "POST", body }));
      setResultDemo(demo);
      onSaved?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : "The image could not be analysed.");
    } finally {
      setBusy(false);
    }
  }


  return (
    <div className="grid gap-8 lg:grid-cols-[1.05fr_0.95fr]">
      <div className="space-y-5">
        {!file ? (
          <div
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files?.[0] ?? null); }}
            className={`grid min-h-[17rem] place-items-center rounded-3xl border-2 border-dashed px-6 py-10 text-center transition ${
              over ? "border-forest bg-mint/60" : "border-line bg-white"}`}>
            <div>
              <svg viewBox="0 0 24 24" className="mx-auto h-10 w-10 text-forest" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                <path d="M12 16V4m0 0-4 4m4-4 4 4M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
              </svg>
              <p className="mt-4 text-lg font-semibold text-ink">Drop a mosquito photo here</p>
              <p className="mt-1 text-sm text-ink/60">JPG, PNG or WebP · up to 5 MB · one mosquito, as sharp as possible</p>
              <button type="button" onClick={() => input.current?.click()}
                className="mt-5 rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper hover:bg-evergreen">
                Browse files</button>
              <input ref={input} className="sr-only" type="file" accept={TYPES.join(",")} aria-label="Choose a photo"
                onChange={(e) => choose(e.currentTarget.files?.[0] ?? null)} />
            </div>
          </div>
        ) : (
          <div className="overflow-hidden rounded-3xl border border-line bg-white">
            <div className="relative bg-sand">
              {/* eslint-disable-next-line @next/next/no-img-element -- local object URL preview */}
              {preview && <img src={preview} alt="Selected photo" className="mx-auto max-h-[26rem] w-auto" />}
              {demo && (
                <span className="absolute left-3 top-3 rounded-full bg-evergreen/85 px-3 py-1 text-xs font-semibold text-mint">
                  Demonstration image</span>
              )}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3 p-4">
              <p className="min-w-0 truncate text-sm text-ink/70">{file.name} · {(file.size / 1024).toFixed(0)} KB</p>
              <div className="flex gap-2">
                <button type="button" onClick={() => input.current?.click()} className="rounded-full border border-line px-4 py-2 text-sm">Replace</button>
                <button type="button" onClick={() => choose(null)} className="rounded-full border border-line px-4 py-2 text-sm">Remove</button>
                <input ref={input} className="sr-only" type="file" accept={TYPES.join(",")} aria-label="Choose another photo"
                  onChange={(e) => choose(e.currentTarget.files?.[0] ?? null)} />
              </div>
            </div>
          </div>
        )}

        {demos.length > 0 && (
          <div className="rounded-3xl bg-sand/70 p-5">
            <p className="font-semibold text-ink">Don&apos;t have a mosquito photo? Try a demo.</p>
            <p className="mt-1 text-sm leading-6 text-ink/70">
              Real photos from the Mosquito Alert 2023 dataset (CC BY-NC-SA 4.0), taken from the detector&apos;s
              held-out test set. They run through exactly the same models as your own upload.</p>
            <div className="mt-4 grid grid-cols-3 gap-3">
              {demos.map((d) => (
                <button key={d.file} type="button" onClick={() => void loadDemo(d)}
                  className={`overflow-hidden rounded-2xl border bg-white text-left transition hover:border-forest ${
                    demo?.file === d.file ? "border-forest ring-2 ring-sage" : "border-line"}`}>
                  {/* eslint-disable-next-line @next/next/no-img-element -- static demo file */}
                  <img src={`/demo/${d.file}`} alt={`Demonstration photo labelled ${d.dataset_label}`} className="aspect-square w-full object-cover" />
                  <span className="block px-3 py-2 text-xs text-ink/70">Labelled <b className="text-ink">{d.genus}</b></span>
                </button>
              ))}
            </div>
          </div>
        )}

        {publicMode ? (
          <p className="text-sm leading-6 text-ink/60">Public demo: your photo is analysed and kept only under a random ID; it is not listed for other visitors and no location is stored.</p>
        ) : (<>
        <label className="flex items-start gap-3 text-sm leading-6 text-ink/70">
          <input className="mt-1 h-4 w-4 accent-forest" type="checkbox" checked={consent} onChange={(e) => setConsent(e.currentTarget.checked)} />
          <span>Save an approximate location with this photo (optional; rounded to two decimals).</span>
        </label>
        {consent && (
          <div className="grid gap-4 sm:grid-cols-2">
            {[["Latitude", lat, setLat, -90, 90], ["Longitude", lon, setLon, -180, 180]].map(([label, value, set, min, max]) => (
              <label key={label as string} className="text-sm font-medium text-ink/70">{label as string}
                <input className="mt-2 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink" type="number" step="any"
                  min={min as number} max={max as number} required value={value as string}
                  onChange={(e) => (set as (v: string) => void)(e.currentTarget.value)} />
              </label>
            ))}
          </div>
        )}
        </>)}
        {error && <p role="alert" className="rounded-xl bg-terracotta/10 px-4 py-3 text-sm text-[#8a4a30]">{error}</p>}
        <button type="button" onClick={() => void analyse()} disabled={!file || busy}
          className="w-full rounded-full bg-forest px-6 py-3 font-semibold text-paper transition hover:bg-evergreen disabled:cursor-not-allowed disabled:opacity-40 sm:w-auto">
          {busy ? "Analysing…" : "Analyse photo"}</button>
      </div>

      <div aria-live="polite">
        {!result && (
          <div className="grid h-full min-h-[17rem] place-items-center rounded-3xl border border-line bg-white/60 p-8 text-center text-ink/60">
            <p className="max-w-xs leading-7">Detection, outline, genus from two classifiers, Grad-CAM and an uncertainty flag will appear here, exactly as
              the models return them. The first analysis takes longer while the models load.</p>
          </div>
        )}
        {result && <AnalysisResult result={result} demo={resultDemo} />}
      </div>
    </div>
  );
}
