"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { MaskEditor, type MaskItem } from "@/components/MaskEditor";
import { API_URL } from "@/lib/api";

interface MaskList {
  available: boolean;
  folder: string;
  counts: Record<string, number>;
  items: MaskItem[];
}

const STATUS_STYLE: Record<MaskItem["status"], string> = {
  todo: "bg-white text-slate-600",
  accepted: "bg-leaf text-forest",
  needs_second_review: "bg-amber-100 text-amber-900",
  unusable: "bg-red-50 text-red-800",
};
const STATUS_TEXT: Record<MaskItem["status"], string> = {
  todo: "to do", accepted: "done", needs_second_review: "second look", unusable: "unusable",
};

export default function MasksPage() {
  const [list, setList] = useState<MaskList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [token, setToken] = useState("");
  const [draftToken, setDraftToken] = useState("");
  const [current, setCurrent] = useState<string | null>(null);
  const [onlyTodo, setOnlyTodo] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const r = await fetch(`${API_URL}/api/masks`, { cache: "no-store" });
      if (!r.ok) throw new Error(`The API answered ${r.status}.`);
      const body = (await r.json()) as MaskList;
      setList(body);
      return body;
    } catch (e) {
      setError(`${(e as Error).message} Is the Python API running?`);
      return null;
    }
  }, []);

  useEffect(() => {
    try { setToken(window.sessionStorage.getItem("mv_annotator_token") ?? ""); } catch { /* storage blocked */ }
    void refresh().then((body) => {
      const first = body?.items.find((i) => i.status === "todo") ?? body?.items[0];
      if (first) setCurrent(first.mask_id);
    });
  }, [refresh]);

  const shown = useMemo(() => (list?.items ?? []).filter((i) => !onlyTodo || i.status === "todo" || i.mask_id === current),
    [list, onlyTodo, current]);
  const item = list?.items.find((i) => i.mask_id === current) ?? null;
  const done = list ? list.counts.total - list.counts.todo : 0;

  async function afterSave() {
    const body = await refresh();
    if (!body || !item) return;
    const next = body.items.find((i) => i.status === "todo" && i.order > item.order) ?? body.items.find((i) => i.status === "todo");
    setCurrent(next ? next.mask_id : item.mask_id);
  }

  return (
    <section className="mx-auto max-w-7xl px-5 py-10">
      <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">Phase 3 · Segmentation gold set</p>
      <h1 className="mt-3 text-4xl font-semibold tracking-tight text-ink">Mask correction</h1>
      <p className="mt-3 max-w-3xl leading-7 text-slate-600">
        SAM 2 drew a first outline (pink) of each mosquito. Make it match the mosquito exactly, then save. Saved masks
        become the gold set that trains and tests U-Net. Drafts are not ground truth until you have saved them.
      </p>

      {error && <p className="mt-6 rounded-2xl border border-line bg-white p-5 text-slate-700">{error}</p>}
      {list && !list.available && (
        <div className="mt-6 rounded-2xl border border-line bg-white p-6 leading-7 text-slate-700">
          <p className="font-semibold text-ink">No drafts found yet.</p>
          <p>Run <code className="break-all">notebooks/04_sam2_mask_proposals.ipynb</code> on Kaggle or Colab and unzip
            <code className="break-all"> mask_proposals_v1.zip</code> into <code className="break-all">{list.folder}</code>, then reload.</p>
        </div>
      )}

      {list?.available && !token && (
        <form className="mt-6 flex max-w-xl flex-wrap gap-2" onSubmit={(e) => {
          e.preventDefault(); setToken(draftToken);
          try { window.sessionStorage.setItem("mv_annotator_token", draftToken); } catch { /* storage blocked */ } }}>
          <label className="w-full text-sm text-slate-600" htmlFor="annotator-token">
            Annotator token (the value of MV_ANNOTATOR_TOKEN you set when starting the API; kept only in this tab)</label>
          <input id="annotator-token" type="password" value={draftToken} onChange={(e) => setDraftToken(e.currentTarget.value)}
            className="min-w-0 flex-1 rounded-xl border border-line bg-white px-3 py-2" autoComplete="off" />
          <button className="rounded-full bg-forest px-5 py-2 text-sm font-semibold text-white" type="submit">Start</button>
        </form>
      )}

      {list?.available && token && (
        <div className="mt-6 grid gap-6 lg:grid-cols-[16rem_1fr]">
          <aside className="space-y-3">
            <div className="rounded-2xl border border-line bg-white p-4 text-sm">
              <p className="font-semibold text-ink">{done} of {list.counts.total} finished</p>
              <div className="mt-2 h-2 rounded-full bg-slate-200">
                <div className="h-2 rounded-full bg-forest" style={{ width: `${(100 * done) / Math.max(1, list.counts.total)}%` }} />
              </div>
              <p className="mt-2 text-slate-600">done {list.counts.accepted} · second look {list.counts.needs_second_review} · unusable {list.counts.unusable}</p>
              <a href={`${API_URL}/api/masks/export.zip`} className="mt-3 inline-block font-semibold text-forest underline">
                Download finished masks (for notebook 05)</a>
            </div>
            <label className="flex items-center gap-2 text-sm text-ink">
              <input type="checkbox" checked={onlyTodo} onChange={(e) => setOnlyTodo(e.currentTarget.checked)} /> Show only “to do”</label>
            <ol className="max-h-[60vh] space-y-1 overflow-auto pr-1">
              {shown.map((i) => (
                <li key={i.mask_id}>
                  <button type="button" onClick={() => setCurrent(i.mask_id)}
                    className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-sm ${
                      i.mask_id === current ? "border-forest" : "border-line"} ${STATUS_STYLE[i.status]}`}>
                    <span>#{i.order} {i.class_label}{i.check_first ? " ⚑" : ""}</span>
                    <span className="text-xs">{STATUS_TEXT[i.status]}</span>
                  </button>
                </li>
              ))}
            </ol>
            <button type="button" className="text-sm text-slate-500 underline" onClick={() => {
              setToken(""); try { window.sessionStorage.removeItem("mv_annotator_token"); } catch { /* ignore */ } }}>
              Forget token</button>
          </aside>

          <div className="min-w-0 space-y-4">
            {item && (
              <>
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="text-xl font-semibold text-ink">#{item.order} · {item.class_label} · {item.mask_id}</h2>
                  <span className={`rounded-full px-3 py-1 text-xs ${STATUS_STYLE[item.status]}`}>{STATUS_TEXT[item.status]}</span>
                </div>
                {item.check_first && (
                  <p className="rounded-xl bg-amber-50 px-4 py-2 text-sm text-amber-900">
                    ⚑ Check this draft carefully: {item.check_first.replaceAll(";", ", ").replaceAll("_", " ")}.</p>
                )}
                <MaskEditor key={item.mask_id} item={item} token={token} onSaved={() => void afterSave()} />
              </>
            )}
            <details className="rounded-2xl border border-line bg-white p-5 text-sm leading-6 text-slate-700">
              <summary className="cursor-pointer font-semibold text-ink">The rules (read once, then keep them the same for every photo)</summary>
              <ul className="mt-3 list-disc space-y-1 pl-5">
                <li><b>Mosquito = everything that belongs to it:</b> body, head, proboscis, antennae, wings, all visible legs.</li>
                <li><b>Not mosquito:</b> shadow, reflections, the surface, hair or skin, dirt, other insects, ruler or labels.</li>
                <li>Only the mosquito inside the dashed box of the dataset counts. A second mosquito stays background; write it in the note.</li>
                <li>Thin legs: paint them with a small brush (2–4 px). If a leg part is too blurred to see, leave it out.</li>
                <li>See-through wings: the whole wing area is mosquito, even where the background shows through.</li>
                <li>Unsure after zooming? Use “needs a second look”. Blurry, cut-off, or not a mosquito? Use “Photo unusable”.</li>
                <li>Work big to small: fix body and wings at Fit zoom, then zoom in (+) for legs and antennae, then zoom out to check.</li>
                <li>Keys: B brush, E eraser, [ and ] brush size, M hide/show mask, Ctrl+Z undo.</li>
              </ul>
            </details>
          </div>
        </div>
      )}
    </section>
  );
}
