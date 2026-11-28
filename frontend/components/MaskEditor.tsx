"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/api";

export interface MaskItem {
  mask_id: string;
  order: number;
  class_label: string | null;
  check_first: string;
  status: "todo" | "accepted" | "needs_second_review" | "unusable";
}

interface Props {
  item: MaskItem;
  token: string;
  onSaved: (status: MaskItem["status"]) => void;
}

type Tool = "brush" | "eraser";
const TINT: [number, number, number] = [255, 40, 190]; // magenta: visible on brown, grey and white backgrounds
const MAX_UNDO = 30;

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous"; // the API is on another port; needed so the mask canvas can be exported
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

/** Brush/eraser editor. The mask lives in an off-screen canvas at the photo's full size (alpha = mosquito). */
export function MaskEditor({ item, token, onSaved }: Props) {
  const view = useRef<HTMLCanvasElement>(null);
  const mask = useRef<HTMLCanvasElement | null>(null);
  const photo = useRef<HTMLImageElement | null>(null);
  const undo = useRef<ImageData[]>([]);
  const drawing = useRef<{ x: number; y: number } | null>(null);
  const pointer = useRef<{ x: number; y: number } | null>(null);
  const opened = useRef(Date.now());
  const [tool, setTool] = useState<Tool>("brush");
  const [size, setSize] = useState(8);
  const [zoom, setZoom] = useState(1);
  const [opacity, setOpacity] = useState(0.5);
  const [showMask, setShowMask] = useState(true);
  const [notes, setNotes] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);

  /** Zoom at which the whole photo fits in about 760 px (and in the screen width on a phone). */
  const fitZoom = () => {
    const c = view.current;
    if (!c || !c.width) return 1;
    const room = Math.min(760, (c.parentElement?.clientWidth ?? 760) - 4);
    return Math.min(1, room / Math.max(c.width, c.height));
  };

  const render = useCallback(() => {
    const canvas = view.current, img = photo.current, m = mask.current;
    if (!canvas || !img || !m) return;
    const ctx = canvas.getContext("2d")!;
    ctx.globalAlpha = 1;
    ctx.drawImage(img, 0, 0);
    if (showMask) {
      ctx.globalAlpha = opacity;
      ctx.drawImage(m, 0, 0);
      ctx.globalAlpha = 1;
    }
    const p = pointer.current;
    if (p) { // brush outline, so the size is visible before painting
      ctx.beginPath();
      ctx.arc(p.x, p.y, size / 2, 0, Math.PI * 2);
      ctx.lineWidth = Math.max(1, 1.5 / zoom);
      ctx.strokeStyle = tool === "brush" ? "#ffffff" : "#000000";
      ctx.stroke();
    }
  }, [opacity, showMask, size, tool, zoom]);

  const loadMask = useCallback(async (source: "current" | "proposal") => {
    const img = await loadImage(`${API_URL}/api/masks/${item.mask_id}/mask?source=${source}&t=${Date.now()}`);
    const m = mask.current!;
    const ctx = m.getContext("2d", { willReadFrequently: true })!;
    ctx.clearRect(0, 0, m.width, m.height);
    ctx.drawImage(img, 0, 0, m.width, m.height);
    const data = ctx.getImageData(0, 0, m.width, m.height);
    for (let i = 0; i < data.data.length; i += 4) { // white -> opaque tint, black -> transparent
      const on = data.data[i] > 127;
      data.data[i] = TINT[0]; data.data[i + 1] = TINT[1]; data.data[i + 2] = TINT[2];
      data.data[i + 3] = on ? 255 : 0;
    }
    ctx.putImageData(data, 0, 0);
  }, [item.mask_id]);

  useEffect(() => {
    let cancelled = false;
    setReady(false); setMessage(null); setNotes(""); undo.current = []; opened.current = Date.now();
    loadImage(`${API_URL}/api/masks/${item.mask_id}/image`).then(async (img) => {
      if (cancelled) return;
      photo.current = img;
      const m = document.createElement("canvas");
      m.width = img.naturalWidth; m.height = img.naturalHeight;
      mask.current = m;
      if (view.current) { view.current.width = img.naturalWidth; view.current.height = img.naturalHeight; }
      setZoom(fitZoom());
      await loadMask("current");
      if (!cancelled) setReady(true);
    }).catch((e: Error) => !cancelled && setMessage(e.message));
    return () => { cancelled = true; };
  }, [item.mask_id, loadMask]);

  useEffect(() => { if (ready) render(); }, [ready, render]);

  const toPhoto = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * e.currentTarget.width,
             y: ((e.clientY - r.top) / r.height) * e.currentTarget.height };
  };

  const paint = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = mask.current!.getContext("2d")!;
    ctx.globalCompositeOperation = tool === "brush" ? "source-over" : "destination-out";
    ctx.strokeStyle = ctx.fillStyle = `rgb(${TINT.join(",")})`;
    ctx.lineWidth = size; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.lineTo(to.x, to.y); ctx.stroke();
    ctx.beginPath(); ctx.arc(to.x, to.y, size / 2, 0, Math.PI * 2); ctx.fill();
    ctx.globalCompositeOperation = "source-over";
  };

  const snapshot = () => {
    const m = mask.current!;
    undo.current.push(m.getContext("2d")!.getImageData(0, 0, m.width, m.height));
    if (undo.current.length > MAX_UNDO) undo.current.shift();
  };

  const doUndo = useCallback(() => {
    const last = undo.current.pop();
    if (last) { mask.current!.getContext("2d")!.putImageData(last, 0, 0); render(); }
  }, [render]);

  const resetToDraft = async () => { snapshot(); await loadMask("proposal"); render(); };

  async function save(status: "accepted" | "needs_second_review" | "unusable") {
    setBusy(true); setMessage(null);
    try {
      const form = new FormData();
      form.append("status", status);
      form.append("notes", notes);
      form.append("seconds_spent", String(Math.round((Date.now() - opened.current) / 1000)));
      if (status !== "unusable") {
        const m = mask.current!;
        const out = document.createElement("canvas");
        out.width = m.width; out.height = m.height;
        const src = m.getContext("2d")!.getImageData(0, 0, m.width, m.height);
        const dst = out.getContext("2d")!.createImageData(m.width, m.height);
        for (let i = 0; i < src.data.length; i += 4) { // opaque black/white PNG: white = mosquito
          const v = src.data[i + 3] > 127 ? 255 : 0;
          dst.data[i] = dst.data[i + 1] = dst.data[i + 2] = v; dst.data[i + 3] = 255;
        }
        out.getContext("2d")!.putImageData(dst, 0, 0);
        const blob = await new Promise<Blob | null>((r) => out.toBlob(r, "image/png"));
        if (!blob) throw new Error("Could not export the mask.");
        form.append("mask", blob, `${item.mask_id}.png`);
      }
      const r = await fetch(`${API_URL}/api/masks/${item.mask_id}`, {
        method: "PUT", body: form, headers: { Authorization: `Bearer ${token}` } });
      if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: string } | null)?.detail
        ?? `Save failed (${r.status}).`);
      onSaved(status);
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "TEXTAREA") return;
      if (e.key === "b") setTool("brush");
      else if (e.key === "e") setTool("eraser");
      else if (e.key === "[") setSize((s) => Math.max(1, Math.round(s / 1.4)));
      else if (e.key === "]") setSize((s) => Math.min(120, Math.round(s * 1.4) + 1));
      else if (e.key === "m") setShowMask((v) => !v);
      else if (e.key === "z" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); doUndo(); }
      else return;
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [doUndo]);

  const button = (active: boolean) =>
    `rounded-full px-3 py-1.5 text-sm ${active ? "bg-forest text-white" : "border border-line bg-white text-ink"}`;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className={button(tool === "brush")} onClick={() => setTool("brush")}>Brush (B): add mosquito</button>
        <button type="button" className={button(tool === "eraser")} onClick={() => setTool("eraser")}>Eraser (E): remove background</button>
        <label className="flex items-center gap-2 text-sm text-ink">Size {size}px
          <input type="range" min={1} max={120} value={size} onChange={(e) => setSize(Number(e.currentTarget.value))} />
        </label>
        <button type="button" className={button(false)} onClick={doUndo}>Undo (Ctrl+Z)</button>
        <button type="button" className={button(false)} onClick={() => void resetToDraft()}>Back to SAM draft</button>
      </div>
      <div className="flex flex-wrap items-center gap-3 text-sm text-ink">
        <span>Zoom</span>
        <button type="button" className={button(false)} aria-label="Zoom out"
          onClick={() => setZoom((z) => Math.max(0.1, z / 1.5))}>−</button>
        <button type="button" className={button(false)} onClick={() => setZoom(fitZoom())}>Fit</button>
        <button type="button" className={button(false)} aria-label="Zoom in"
          onClick={() => setZoom((z) => Math.min(8, z * 1.5))}>+</button>
        <span className="text-slate-500">{Math.round(zoom * 100)}%</span>
        <label className="flex items-center gap-2"><input type="checkbox" checked={showMask}
          onChange={(e) => setShowMask(e.currentTarget.checked)} /> Show mask (M)</label>
        <label className="flex items-center gap-2">Opacity
          <input type="range" min={0.1} max={0.9} step={0.05} value={opacity}
            onChange={(e) => setOpacity(Number(e.currentTarget.value))} /></label>
      </div>

      <div className="max-h-[75vh] overflow-auto rounded-2xl border border-line bg-slate-100">
        <canvas ref={view} aria-label="Photo with editable mask"
          className="block touch-none" style={{ width: (view.current?.width ?? 0) * zoom || undefined,
            cursor: "none", imageRendering: zoom > 1.5 ? "pixelated" : "auto" }}
          onPointerDown={(e) => { if (!ready) return; e.currentTarget.setPointerCapture(e.pointerId); snapshot();
            const p = toPhoto(e); drawing.current = p; paint(p, p); render(); }}
          onPointerMove={(e) => { const p = toPhoto(e); pointer.current = p;
            if (drawing.current) { paint(drawing.current, p); drawing.current = p; } render(); }}
          onPointerUp={() => { drawing.current = null; }}
          onPointerLeave={() => { pointer.current = null; drawing.current = null; render(); }} />
      </div>

      <textarea value={notes} onChange={(e) => setNotes(e.currentTarget.value)} maxLength={2000} rows={2}
        placeholder="Optional note (e.g. 'leg behind the wing unclear', 'two mosquitoes in the photo')"
        className="w-full rounded-xl border border-line bg-white px-3 py-2 text-sm" />
      <div className="flex flex-wrap gap-2">
        <button type="button" disabled={busy || !ready} onClick={() => void save("accepted")}
          className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-white disabled:opacity-50">
          Save: mask is right</button>
        <button type="button" disabled={busy || !ready} onClick={() => void save("needs_second_review")}
          className="rounded-full border border-line bg-white px-5 py-2.5 text-sm font-semibold text-ink disabled:opacity-50">
          Save: needs a second look</button>
        <button type="button" disabled={busy || !ready} onClick={() => void save("unusable")}
          className="rounded-full border border-line bg-white px-5 py-2.5 text-sm font-semibold text-red-700 disabled:opacity-50">
          Photo unusable</button>
      </div>
      {message && <p className="rounded-xl bg-red-50 px-4 py-3 text-sm text-red-800">{message}</p>}
    </div>
  );
}
