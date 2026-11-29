"use client";

import { FormEvent, useEffect, useState } from "react";
import { DetectionImage, DetectionNotice } from "@/components/DetectionImage";
import { API_URL, apiRequest, Prediction, Verification } from "@/lib/api";

export default function ExpertPortalPage() {
  const [token, setToken] = useState("");
  const [items, setItems] = useState<Prediction[]>([]);
  const [history, setHistory] = useState<Record<string, Verification[]>>({});
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const savedToken = window.sessionStorage.getItem("mv_expert_token");
    if (savedToken) {
      setToken(savedToken);
      void loadQueue(savedToken);
    }
    setReady(true);
  }, []);

  async function loadQueue(accessToken: string) {
    setError("");
    setLoading(true);
    try {
      const response = await apiRequest<{ items: Prediction[] }>(
        "/api/review-queue?include_reviewed=true",
        { headers: { Authorization: `Bearer ${accessToken}` } },
      );
      setItems(response.items);
      window.sessionStorage.setItem("mv_expert_token", accessToken);
    } catch (requestError) {
      setItems([]);
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load the expert review queue.",
      );
      window.sessionStorage.removeItem("mv_expert_token");
    } finally {
      setLoading(false);
    }
  }

  async function connect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await loadQueue(token);
  }

  async function loadHistory(predictionId: string) {
    try {
      const response = await apiRequest<{ items: Verification[] }>(
        `/api/predictions/${predictionId}/verifications`,
        { headers: { Authorization: `Bearer ${token}` } },
      );
      setHistory((previous) => ({ ...previous, [predictionId]: response.items }));
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load decision history.",
      );
    }
  }

  async function submitDecision(
    predictionId: string,
    decision: "approved" | "corrected" | "rejected",
    label: string,
    comment: string,
  ) {
    setError("");
    const body: { decision: string; label?: string; comment?: string } = {
      decision,
    };
    if (decision === "corrected") body.label = label;
    if (comment.trim()) body.comment = comment.trim();
    try {
      await apiRequest(`/api/predictions/${predictionId}/verifications`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(body),
      });
      await loadQueue(token);
      await loadHistory(predictionId);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The expert decision could not be saved.",
      );
    }
  }

  function disconnect() {
    window.sessionStorage.removeItem("mv_expert_token");
    setToken("");
    setItems([]);
    setHistory({});
    setError("");
  }

  if (!ready) return null;

  return (
    <div className="mx-auto max-w-7xl px-5 pb-16 pt-12">
      <section className="max-w-3xl">
        <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">
          Expert verification portal
        </p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight text-ink sm:text-5xl">
          Human review is a separate, recorded decision.
        </h1>
        <p className="mt-5 text-lg leading-8 text-slate-600">
          Review the original image and AI prediction. Approve, correct, or
          reject it, and add a scientific comment. The AI output remains
          unchanged; each expert decision is stored separately with its
          configured reviewer identity and timestamp.
        </p>
      </section>

      <section className="mt-8 rounded-3xl border border-line bg-white p-6 shadow-card">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-ink">Expert access</h2>
            <p className="mt-1 text-sm leading-6 text-slate-500">
              Enter a bearer token configured by the local project owner. The
              token is held only in this browser session.
            </p>
          </div>
          {token && (
            <button
              type="button"
              onClick={disconnect}
              className="rounded-full border border-line px-4 py-2 text-sm font-semibold text-slate-600 hover:bg-paper"
            >
              Disconnect
            </button>
          )}
        </div>
        <form onSubmit={connect} className="mt-5 flex flex-col gap-3 sm:flex-row">
          <label className="sr-only" htmlFor="expert-token">
            Expert bearer token
          </label>
          <input
            id="expert-token"
            type="password"
            autoComplete="current-password"
            value={token}
            onChange={(event) => setToken(event.currentTarget.value)}
            placeholder="Configured expert token"
            className="min-w-0 flex-1 rounded-xl border border-line px-4 py-3"
          />
          <button
            type="submit"
            disabled={!token || loading}
            className="rounded-full bg-forest px-5 py-3 font-semibold text-white hover:bg-ink disabled:opacity-50"
          >
            {loading ? "Connecting…" : "Connect and load queue"}
          </button>
        </form>
        {error && (
          <p role="alert" className="mt-4 rounded-xl bg-red-50 px-4 py-3 text-sm text-red-800">
            {error}
          </p>
        )}
      </section>

      <section className="mt-10">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.18em] text-forest">
              Review queue
            </p>
            <h2 className="mt-2 text-2xl font-semibold text-ink">
              {items.filter((item) => !item.decision).length} awaiting review
            </h2>
          </div>
          <p className="text-sm text-slate-500">
            {items.length} saved prediction{items.length === 1 ? "" : "s"}
          </p>
        </div>
        {items.length === 0 ? (
          <p className="mt-5 rounded-2xl border border-dashed border-line bg-white/70 p-6 text-slate-500">
            {token
              ? "No saved predictions are available for this review queue."
              : "Connect with a configured expert token to view submitted images."}
          </p>
        ) : (
          <div className="mt-5 space-y-5">
            {items.map((item) => (
              <ReviewCard
                key={item.prediction_id}
                item={item}
                history={history[item.prediction_id]}
                token={token}
                onDecision={submitDecision}
                onLoadHistory={loadHistory}
              />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function ReviewCard({
  item,
  history,
  token,
  onDecision,
  onLoadHistory,
}: {
  item: Prediction;
  history?: Verification[];
  token: string;
  onDecision: (
    predictionId: string,
    decision: "approved" | "corrected" | "rejected",
    label: string,
    comment: string,
  ) => Promise<void>;
  onLoadHistory: (predictionId: string) => Promise<void>;
}) {
  const [decision, setDecision] = useState<"approved" | "corrected" | "rejected">("approved");
  const [label, setLabel] = useState(item.predicted_label);
  const [comment, setComment] = useState("");
  const [saving, setSaving] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSaving(true);
    await onDecision(item.prediction_id, decision, label, comment);
    setComment("");
    setSaving(false);
  }

  return (
    <article className="overflow-hidden rounded-3xl border border-line bg-white shadow-card">
      <div className="grid lg:grid-cols-[0.85fr_1.15fr]">
        <div className="flex min-h-64 items-center justify-center bg-paper p-3">
          <DetectionImage
            src={`${API_URL}${item.image_url}`}
            alt="Submitted mosquito observation"
            detection={item.model_output.detection}
          />
        </div>
        <div className="p-6 sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-[0.16em] text-forest">
                AI prediction · {item.model_version}
              </p>
              <h3 className="mt-2 text-2xl font-semibold text-ink">
                {item.predicted_label}
              </h3>
              <p className="mt-1 text-sm text-slate-500">
                Raw score {Math.round(item.confidence * 100)}% ·{" "}
                {new Date(item.created_at).toLocaleString()}
              </p>
            </div>
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold ${
                item.decision
                  ? "bg-leaf text-forest"
                  : "bg-amber-50 text-amber-800"
              }`}
            >
              {item.decision ?? "awaiting review"}
            </span>
          </div>
          <p className="mt-4 rounded-xl bg-paper px-4 py-3 text-sm leading-6 text-slate-600">
            The V1 score is not calibrated reliability. This is an AI-generated
            suggestion, not a confirmed identification.
          </p>
          <div className="mt-3">
            <DetectionNotice detection={item.model_output.detection} />
          </div>
          {item.model_output.classifier_v2?.status === "ok" && (
            <p className={`mt-3 rounded-xl px-4 py-3 text-sm leading-6 ${item.model_output.classifier_v2.review_recommended
              ? "bg-terracotta/10 text-[#8a4a30]" : "bg-mint/60 text-forest"}`}>
              Second opinion, Classifier V2 (crop): <strong>{item.model_output.classifier_v2.label}</strong>, top score{" "}
              {Math.round((item.model_output.classifier_v2.top_probability ?? 0) * 100)}%
              {item.model_output.classifier_v2.review_recommended ? " · uncertain, flagged for review" : ""}
              <a className="ml-2 underline" href={`${API_URL}/api/observations/${item.observation_id}/visual/cam`} target="_blank" rel="noreferrer">Grad-CAM</a>
              {item.model_output.segmentation?.status === "ok" && (
                <a className="ml-2 underline" href={`${API_URL}/api/observations/${item.observation_id}/visual/mask`} target="_blank" rel="noreferrer">outline</a>)}
            </p>
          )}
          {item.decision && (
            <p className="mt-3 text-sm text-slate-600">
              Latest decision: <strong>{item.decision}</strong>
              {item.verified_label ? ` · ${item.verified_label}` : ""}
              {item.expert_id ? ` · ${item.expert_id}` : ""}
            </p>
          )}
          {token && (
            <form onSubmit={submit} className="mt-5 space-y-4 border-t border-line pt-5">
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="text-sm font-medium text-slate-600">
                  Decision
                  <select
                    value={decision}
                    onChange={(event) =>
                      setDecision(event.currentTarget.value as typeof decision)
                    }
                    className="mt-2 w-full rounded-xl border border-line bg-white px-3 py-2.5 text-ink"
                  >
                    <option value="approved">Approve AI prediction</option>
                    <option value="corrected">Correct taxon</option>
                    <option value="rejected">Reject / not identifiable</option>
                  </select>
                </label>
                {decision === "corrected" && (
                  <label className="text-sm font-medium text-slate-600">
                    Corrected genus
                    <select
                      value={label}
                      onChange={(event) => setLabel(event.currentTarget.value as typeof label)}
                      className="mt-2 w-full rounded-xl border border-line bg-white px-3 py-2.5 text-ink"
                    >
                      <option>Aedes</option>
                      <option>Anopheles</option>
                      <option>Culex</option>
                    </select>
                  </label>
                )}
              </div>
              <label className="block text-sm font-medium text-slate-600">
                Scientific comment (optional)
                <textarea
                  rows={3}
                  maxLength={2000}
                  value={comment}
                  onChange={(event) => setComment(event.currentTarget.value)}
                  className="mt-2 w-full resize-y rounded-xl border border-line px-3 py-2.5 text-ink"
                  placeholder="Evidence, uncertainty, or reason for the decision"
                />
              </label>
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="submit"
                  disabled={saving}
                  className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-white hover:bg-ink disabled:opacity-50"
                >
                  {saving ? "Saving…" : "Record expert decision"}
                </button>
                <button
                  type="button"
                  onClick={() => void onLoadHistory(item.prediction_id)}
                  className="rounded-full border border-line px-4 py-2.5 text-sm font-semibold text-slate-600 hover:bg-paper"
                >
                  View decision history
                </button>
              </div>
            </form>
          )}
          {history && (
            <ol className="mt-4 space-y-2 border-t border-line pt-4">
              {history.map((entry) => (
                <li key={entry.verification_id} className="text-sm leading-6 text-slate-600">
                  <strong>{entry.decision}</strong>
                  {entry.verified_label ? ` · ${entry.verified_label}` : ""}
                  {entry.comment ? ` — ${entry.comment}` : ""}
                  <span className="block text-xs text-slate-400">
                    {entry.expert_id} · {new Date(entry.created_at).toLocaleString()}
                  </span>
                </li>
              ))}
            </ol>
          )}
        </div>
      </div>
    </article>
  );
}
