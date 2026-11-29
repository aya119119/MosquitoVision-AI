"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { FormEvent, Suspense, useCallback, useEffect, useState } from "react";
import { API_URL } from "@/lib/api";

type Status = "planned" | "in_progress" | "completed" | "awaiting_verification" | "verified" | "rejected"
  | "insufficient_evidence" | "cancelled";
interface Finding {
  finding_id: string; visit_date: string; outcome: "mosquitoes_found" | "none_found" | "not_inspected";
  genus_reported: string | null; sites_inspected: number; method: string | null; notes: string | null;
  observation_id: string | null; recorded_by: string;
}
interface Investigation {
  investigation_id: string; cell_id: string; lat: number; lon: number; genus: string; reason: string;
  priority_category: string | null; priority_rank: number | null; created_by: string; created_at: string;
  status: Status; next_statuses: Status[]; findings: Finding[];
  events: { status: Status; actor: string; actor_role: string; note: string | null; created_at: string }[];
}
interface Summary {
  investigations: number; by_status: Record<Status, number>; findings: number; verified_found: number;
  verified_none_found: number; planned_from_high_priority: number; places: number;
}

const LABEL: Record<Status, string> = {
  planned: "Planned", in_progress: "In progress", completed: "Completed", awaiting_verification: "Awaiting verification",
  verified: "Verified", rejected: "Rejected", insufficient_evidence: "Insufficient evidence", cancelled: "Cancelled",
};
const STYLE: Record<Status, string> = {
  planned: "bg-sand text-ink", in_progress: "bg-[#dfe8ef] text-[#28465a]", completed: "bg-mint text-forest",
  awaiting_verification: "bg-amber-100 text-amber-900", verified: "bg-forest text-paper",
  rejected: "bg-terracotta/20 text-[#8a4a30]", insufficient_evidence: "bg-terracotta/10 text-[#8a4a30]",
  cancelled: "bg-white text-ink/50 ring-1 ring-line",
};
const OUTCOME = { mosquitoes_found: "Mosquitoes found", none_found: "None found (not proof of absence)",
  not_inspected: "Could not inspect" };
const ACTIVE: Status[] = ["planned", "in_progress", "completed", "awaiting_verification", "insufficient_evidence"];

async function call<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const r = await fetch(`${API_URL}${path}`, { ...init, headers: { ...(init.headers ?? {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}), ...(init.body && typeof init.body === "string" ? { "Content-Type": "application/json" } : {}) } });
  if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: unknown } | null)?.detail?.toString() ?? `Error ${r.status}`);
  return (await r.json()) as T;
}

function Investigations() {
  const params = useSearchParams();
  const [token, setToken] = useState("");
  const [draft, setDraft] = useState("");
  const [items, setItems] = useState<Investigation[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showClosed, setShowClosed] = useState(false);
  const planCell = params.get("cell"), planGenus = params.get("genus") ?? "Aedes";

  const refresh = useCallback(async () => {
    try {
      const [list, s] = await Promise.all([call<{ items: Investigation[] }>("/api/investigations", ""),
        call<Summary>("/api/investigations/summary", "")]);
      setItems(list.items); setSummary(s);
    } catch (e) { setError(`${(e as Error).message}. Is the Python API running?`); }
  }, []);

  useEffect(() => {
    try { setToken(window.sessionStorage.getItem("mv_field_token") ?? ""); } catch { /* storage blocked */ }
    void refresh();
  }, [refresh]);

  const run = async (fn: () => Promise<Investigation>) => {
    setError(null);
    try { const inv = await fn(); setOpen(inv.investigation_id); await refresh(); return true; }
    catch (e) { setError((e as Error).message); return false; }
  };

  const shown = items.filter((i) => showClosed || ACTIVE.includes(i.status) || i.investigation_id === open);

  return (
    <section className="mx-auto max-w-6xl px-5 py-12">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Act · Field investigations</p>
      <h1 className="mt-3 font-display text-4xl text-ink sm:text-5xl">Field investigations</h1>
      <p className="mt-4 max-w-3xl leading-7 text-ink/70">Plan a visit to a prioritised place, record what the team found, and
        send it to an expert. Only expert-verified findings with mosquitoes count as evidence in the priorities; &quot;none
        found&quot; is recorded as surveillance done, never as absence.</p>

      {summary && (
        <div className="mt-8 grid gap-6 sm:grid-cols-2 lg:grid-cols-5" aria-label="What happened">
          {[["Investigations", summary.investigations], ["Active", ACTIVE.reduce((n, s) => n + summary.by_status[s], 0)],
            ["Awaiting an expert", summary.by_status.awaiting_verification], ["Verified: mosquitoes found", summary.verified_found],
            ["Planned from high priority", summary.planned_from_high_priority]].map(([label, n]) => (
            <div key={label} className="border-l-2 border-sage pl-4">
              <p className="text-sm text-ink/60">{label}</p><p className="mt-1 text-3xl font-semibold tabular-nums text-ink">{n}</p>
            </div>
          ))}
        </div>
      )}

      {!token ? (
        <form className="mt-8 flex max-w-xl flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); setToken(draft.trim()); setDraft("");
          try { window.sessionStorage.setItem("mv_field_token", draft.trim()); } catch { /* ignore */ } }}>
          <label htmlFor="field-token" className="w-full text-sm text-ink/70">Coordinator or expert token (from
            MV_COORDINATOR_TOKENS or MV_EXPERT_TOKENS; kept only in this tab). Reading needs no token.</label>
          <input id="field-token" type="password" value={draft} onChange={(e) => setDraft(e.currentTarget.value)} autoComplete="off"
            className="min-w-0 flex-1 rounded-xl border border-line bg-white px-3 py-2" />
          <button type="submit" className="rounded-full bg-forest px-5 py-2 text-sm font-semibold text-paper">Sign in</button>
        </form>
      ) : (
        <button type="button" onClick={() => { setToken(""); setDraft(""); try { window.sessionStorage.removeItem("mv_field_token"); } catch { /* */ } }}
          className="mt-6 text-sm text-ink/60 underline">Forget token</button>
      )}

      {error && <p role="alert" className="mt-4 rounded-xl bg-terracotta/10 px-4 py-3 text-sm text-[#8a4a30]">{error}</p>}

      {planCell && token && (
        <PlanForm cell={planCell} genus={planGenus} onSubmit={(reason, note) => run(() =>
          call<Investigation>("/api/investigations", token, { method: "POST",
            body: JSON.stringify({ cell_id: planCell, genus: planGenus, reason, note }) }))} />
      )}
      {planCell && !token && <p className="mt-4 text-sm text-ink/70">Sign in with a token to plan this investigation.</p>}

      <div className="mt-10 flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-2xl font-semibold text-ink">Investigations</h2>
        <label className="flex items-center gap-2 text-sm text-ink/70"><input type="checkbox" className="accent-forest" checked={showClosed}
          onChange={(e) => setShowClosed(e.currentTarget.checked)} /> Show closed (verified, rejected, cancelled)</label>
      </div>
      {shown.length === 0 && (
        <p className="mt-4 rounded-2xl border border-dashed border-line bg-white/70 p-6 text-ink/60">No investigation yet. Pick a
          place on the <Link href="/dashboard" className="text-forest underline">dashboard priority list</Link> or the{" "}
          <Link href="/explore?layer=priority" className="text-forest underline">map</Link> and choose &quot;Plan a field visit&quot;.</p>
      )}
      <ul className="mt-4 space-y-3">
        {shown.map((inv) => (
          <li key={inv.investigation_id} className="rounded-3xl border border-line bg-white">
            <button type="button" onClick={() => setOpen(open === inv.investigation_id ? null : inv.investigation_id)}
              className="flex w-full flex-wrap items-center justify-between gap-3 p-5 text-left" aria-expanded={open === inv.investigation_id}>
              <span>
                <span className="font-semibold text-ink">{inv.genus} · {inv.lat.toFixed(2)}°, {inv.lon.toFixed(2)}°</span>
                <span className="ml-2 text-sm text-ink/60">{inv.priority_category?.replaceAll("_", " ")}{inv.priority_rank ? ` #${inv.priority_rank}` : ""}
                  {" "}· planned {inv.created_at.slice(0, 10)} by {inv.created_by}</span>
              </span>
              <span className={`rounded-full px-3 py-1 text-xs font-semibold ${STYLE[inv.status]}`}>{LABEL[inv.status]}</span>
            </button>
            {open === inv.investigation_id && (
              <Detail inv={inv} token={token}
                onEvent={(status, note) => run(() => call<Investigation>(`/api/investigations/${inv.investigation_id}/events`, token,
                  { method: "POST", body: JSON.stringify({ status, note }) }))}
                onFinding={(f) => run(() => call<Investigation>(`/api/investigations/${inv.investigation_id}/findings`, token,
                  { method: "POST", body: JSON.stringify(f) }))} />
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

function PlanForm({ cell, genus, onSubmit }: { cell: string; genus: string; onSubmit: (reason: string, note: string) => Promise<boolean> }) {
  const [reason, setReason] = useState("");
  const [note, setNote] = useState("");
  const [done, setDone] = useState(false);
  if (done) return <p className="mt-6 rounded-2xl bg-mint/70 px-4 py-3 text-sm text-forest">Investigation planned. It is listed below.</p>;
  return (
    <form className="mt-8 space-y-3 rounded-3xl border border-forest/30 bg-white p-6" onSubmit={async (e: FormEvent) => {
      e.preventDefault();
      if (await onSubmit(reason, note)) { setDone(true); window.history.replaceState(null, "", "/investigations"); } }}>
      <p className="font-semibold text-ink">Plan a field visit · {genus} · cell {cell}</p>
      <label className="block text-sm text-ink/70">Reason (leave empty to use the priority and rank)
        <textarea value={reason} onChange={(e) => setReason(e.currentTarget.value)} maxLength={1000} rows={2}
          className="mt-1 w-full rounded-xl border border-line px-3 py-2 text-ink" /></label>
      <label className="block text-sm text-ink/70">Note for the team (optional)
        <input value={note} onChange={(e) => setNote(e.currentTarget.value)} maxLength={2000}
          className="mt-1 w-full rounded-xl border border-line px-3 py-2 text-ink" /></label>
      <button type="submit" className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper">Plan investigation</button>
    </form>
  );
}

function Detail({ inv, token, onEvent, onFinding }: {
  inv: Investigation; token: string; onEvent: (s: Status, note: string) => Promise<boolean>;
  onFinding: (f: Record<string, unknown>) => Promise<boolean>;
}) {
  const [note, setNote] = useState("");
  const [f, setF] = useState({ visit_date: new Date().toISOString().slice(0, 10), outcome: "mosquitoes_found",
    genus_reported: inv.genus, sites_inspected: 1, method: "", notes: "" });
  const [photo, setPhoto] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const canFind = token && (inv.status === "in_progress" || inv.status === "completed");

  async function submitFinding(e: FormEvent) {
    e.preventDefault(); setBusy(true);
    let observation_id: string | null = null;
    try {
      if (photo) {                                   // the photo goes through the existing analysis pipeline
        const body = new FormData(); body.append("file", photo); body.append("location_consent", "false");
        const r = await fetch(`${API_URL}/api/observations`, { method: "POST", body });
        if (!r.ok) throw new Error("The photo could not be analysed.");
        observation_id = ((await r.json()) as { observation_id: string }).observation_id;
      }
      const ok = await onFinding({ ...f, genus_reported: f.outcome === "mosquitoes_found" ? f.genus_reported : null, observation_id });
      if (ok) { setPhoto(null); setF({ ...f, notes: "", method: "" }); }
    } finally { setBusy(false); }
  }

  return (
    <div className="space-y-6 border-t border-line p-5">
      <p className="text-sm leading-6 text-ink/80"><b>Why:</b> {inv.reason}{" "}
        <Link href="/explore?layer=priority" className="text-forest underline">See the evidence on the map</Link></p>

      <div>
        <p className="text-sm font-semibold text-ink">History (append-only)</p>
        <ol className="mt-2 space-y-1 border-l-2 border-line pl-4 text-sm">
          {inv.events.map((e, k) => (
            <li key={k}><span className={`mr-2 rounded-full px-2 py-0.5 text-[11px] font-semibold ${STYLE[e.status]}`}>{LABEL[e.status]}</span>
              <span className="text-ink/60">{e.created_at.slice(0, 16).replace("T", " ")} · {e.actor} ({e.actor_role})</span>
              {e.note && <span className="text-ink/80"> · {e.note}</span>}</li>
          ))}
        </ol>
      </div>

      {inv.findings.length > 0 && (
        <div>
          <p className="text-sm font-semibold text-ink">Field findings</p>
          <ul className="mt-2 space-y-2 text-sm">
            {inv.findings.map((x) => (
              <li key={x.finding_id} className="rounded-xl bg-paper p-3">
                <b>{x.visit_date}</b> · {OUTCOME[x.outcome]}{x.genus_reported ? ` · genus reported: ${x.genus_reported}` : ""} ·{" "}
                {x.sites_inspected} site(s){x.method ? ` · ${x.method}` : ""}{x.notes ? ` · ${x.notes}` : ""} · by {x.recorded_by}
                {x.observation_id && <> · <a className="text-forest underline" target="_blank" rel="noreferrer"
                  href={`${API_URL}/api/observations/${x.observation_id}/image`}>photo</a> (AI analysis saved, not evidence by itself)</>}
              </li>
            ))}
          </ul>
        </div>
      )}

      {canFind && (
        <form onSubmit={submitFinding} className="grid gap-3 rounded-2xl bg-sand/60 p-4 sm:grid-cols-2">
          <p className="font-semibold text-ink sm:col-span-2">Record a field finding</p>
          <label className="text-sm text-ink/70">Visit date<input type="date" required value={f.visit_date} max={new Date().toISOString().slice(0, 10)}
            onChange={(e) => setF({ ...f, visit_date: e.currentTarget.value })} className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink" /></label>
          <label className="text-sm text-ink/70">Outcome<select value={f.outcome} onChange={(e) => setF({ ...f, outcome: e.currentTarget.value })}
            className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink">
            {Object.entries(OUTCOME).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
          {f.outcome === "mosquitoes_found" && (
            <label className="text-sm text-ink/70">Genus seen<select value={f.genus_reported} onChange={(e) => setF({ ...f, genus_reported: e.currentTarget.value })}
              className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink">
              {["Aedes", "Anopheles", "Culex", "unknown"].map((g) => <option key={g}>{g}</option>)}</select></label>
          )}
          <label className="text-sm text-ink/70">Sites inspected<input type="number" min={0} max={10000} required value={f.sites_inspected}
            onChange={(e) => setF({ ...f, sites_inspected: Number(e.currentTarget.value) })} className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink" /></label>
          <label className="text-sm text-ink/70">Method (e.g. larval dipping, BG trap)<input value={f.method} maxLength={200}
            onChange={(e) => setF({ ...f, method: e.currentTarget.value })} className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink" /></label>
          <label className="text-sm text-ink/70">Photo (optional, analysed by the AI pipeline)<input type="file" accept="image/jpeg,image/png,image/webp"
            onChange={(e) => setPhoto(e.currentTarget.files?.[0] ?? null)} className="mt-1 block w-full text-sm" /></label>
          <label className="text-sm text-ink/70 sm:col-span-2">Notes<textarea value={f.notes} maxLength={2000} rows={2}
            onChange={(e) => setF({ ...f, notes: e.currentTarget.value })} className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-ink" /></label>
          <button type="submit" disabled={busy} className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper disabled:opacity-50 sm:w-fit">
            {busy ? "Saving…" : "Save finding"}</button>
        </form>
      )}

      {token && inv.next_statuses.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm font-semibold text-ink">Next step</p>
          <input value={note} onChange={(e) => setNote(e.currentTarget.value)} maxLength={2000} placeholder="Note (required for expert decisions)"
            className="w-full rounded-xl border border-line px-3 py-2 text-sm" />
          <div className="flex flex-wrap gap-2">
            {inv.next_statuses.map((s) => (
              <button key={s} type="button" onClick={async () => { if (await onEvent(s, note)) setNote(""); }}
                className={`rounded-full px-4 py-2 text-sm font-semibold ${STYLE[s]}`}>
                {["verified", "rejected", "insufficient_evidence"].includes(s) ? `Expert: ${LABEL[s].toLowerCase()}` : `Mark ${LABEL[s].toLowerCase()}`}</button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function InvestigationsPage() {
  return <Suspense fallback={<p className="p-10 text-ink/60">Loading…</p>}><Investigations /></Suspense>;
}
