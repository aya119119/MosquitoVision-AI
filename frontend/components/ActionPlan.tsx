"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { CellMap } from "@/components/BaseMap";
import { API_URL } from "@/lib/api";
import { Country, countryAt, loadCountries } from "@/lib/geo";
import { placeName } from "@/lib/places";
import { MONTH_NAMES, MONTHS, PriorityCell, Priorities, SuitabilityData, Weather } from "@/lib/suitability";

/**
 * The action plan for one country, written for a health team: the problem, where to look, when to look, what happens
 * after a visit, and the test that shows the ranking works. Everything comes from the API (records, priorities,
 * typical-year suitability, NASA weather, field visits).
 */

const GENUS = "Aedes";
interface FieldSummary { investigations: number; findings: number; verified_found: number; by_status: Record<string, number> }

const get = async <T,>(path: string): Promise<T> => {
  const r = await fetch(`${API_URL}${path}`);
  if (!r.ok) throw new Error(String(r.status));
  return (await r.json()) as T;
};

export function ActionPlan() {
  const params = useSearchParams();
  const code = params.get("country") ?? "MA";
  const [countries, setCountries] = useState<Country[]>([]);
  const [pri, setPri] = useState<Priorities | null>(null);
  const [suit, setSuit] = useState<SuitabilityData | null>(null);
  const [field, setField] = useState<FieldSummary | null>(null);
  const [error, setError] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const [weather, setWeather] = useState<Weather | null>(null);

  useEffect(() => {
    loadCountries().then(setCountries).catch(() => setCountries([]));
    get<Priorities>(`/api/surveillance/priorities?genus=${GENUS}`).then(setPri).catch(() => setError(true));
    get<SuitabilityData>("/api/suitability").then(setSuit).catch(() => setSuit(null));
    get<FieldSummary>("/api/investigations/summary").then(setField).catch(() => setField(null));
  }, []);

  const country = countries.find((c) => c.code === code) ?? null;
  const mine = useMemo(() => (country && pri ? pri.cells.filter((c) => countryAt(c.lon, c.lat, [country])) : []), [country, pri]);
  const checkFirst = useMemo(() => mine.filter((c) => c.category === "high" || c.category === "moderate")
    .sort((a, b) => (a.rank ?? 1e9) - (b.rank ?? 1e9)).slice(0, 5), [mine]);
  const watch = useMemo(() => mine.filter((c) => c.category === "known_recent_presence")
    .sort((a, b) => (b.genus_last_year ?? 0) - (a.genus_last_year ?? 0)).slice(0, 4), [mine]);
  const blind = mine.filter((c) => c.coverage === "no_records").length;

  const focusCell = mine.find((c) => c.cell === picked) ?? checkFirst[0] ?? watch[0] ?? null;

  // typical year (2016-2025 climate) at the chosen place, from the suitability model
  const season = useMemo(() => {
    if (!suit || !focusCell) return null;
    const i = suit.cells.findIndex(([la, lo]) => Math.abs(la - focusCell.lat) < 1e-6 && Math.abs(lo - focusCell.lon) < 1e-6);
    const months = suit.genera[GENUS]?.months;
    if (i < 0 || !months) return null;
    const v = MONTHS.map((_, m) => months[String(m + 1)]?.score[i] ?? null);
    if (v.some((x) => x === null)) return null;
    return v as number[];
  }, [suit, focusCell]);

  useEffect(() => {
    setWeather(null);
    if (!focusCell) return;
    get<Weather>(`/api/explore/weather?lat=${focusCell.lat}&lon=${focusCell.lon}`).then(setWeather).catch(() => setWeather(null));
  }, [focusCell?.cell]); // eslint-disable-line react-hooks/exhaustive-deps

  const ev = pri?.evaluation;
  const top10 = ev?.status === "evaluated" ? Math.round(100 * (ev.found_top10 ?? 0)) : null;
  const best = season ? [...season.keys()].sort((a, b) => season[b] - season[a]).slice(0, 3).sort((a, b) => a - b) : [];
  const name = country?.name ?? "the study area";
  const focusName = focusCell ? placeName(focusCell.lat, focusCell.lon) : "";

  // map: only the squares of this country
  const cells = useMemo(() => mine.map((c) => [c.lat, c.lon] as [number, number]), [mine]);
  const focus = useMemo(() => (country
    ? [[country.bbox[1], country.bbox[0]], [country.bbox[3], country.bbox[2]]] as [[number, number], [number, number]]
    : null), [country]);
  const styleOf = (i: number) => {
    const c = mine[i];
    if (!c) return { fill: "#fff", opacity: 0 };
    if (c.category === "high") return { fill: "#C87958", opacity: 0.8 };
    if (c.category === "moderate") return { fill: "#E8BC9C", opacity: 0.75 };
    if (c.category === "known_recent_presence") return { fill: "#163B32", opacity: 0.7 };
    if (c.coverage === "no_records") return { fill: "#B9B1A0", opacity: 0.35, dashed: true };
    return { fill: "#fff", opacity: 0 };
  };

  if (error) {
    return <p className="mx-auto mt-24 max-w-md px-5 text-center text-ink/70">The data service is not running. Start the API
      (window 1) and refresh this page.</p>;
  }

  return (
    <div className="animate-rise">
      {/* ------------------------------------------------------------------ the problem */}
      <section className="bg-evergreen text-paper">
        <div className="mx-auto max-w-6xl px-5 pb-14 pt-12">
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-sage">Action plan · {name}</p>
          <h1 className="mt-3 max-w-3xl font-display text-4xl leading-tight sm:text-5xl">
            Find dangerous mosquitoes early, before they spread.</h1>
          <p className="mt-4 max-w-2xl text-base leading-7 text-mint/85">
            <i>Aedes</i> mosquitoes, like the tiger mosquito, can carry dengue, Zika and chikungunya.
            {code === "MA" ? " The tiger mosquito has been in Rabat since 2015." : ""} Health teams cannot check everywhere, so this plan
            tells them <b className="text-paper">where</b> and <b className="text-paper">when</b> to look.</p>

          <div className="mt-10 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <Stat big={pri ? `${blind} of ${mine.length}` : "…"} text={`areas of ${name} have never been checked for mosquitoes`} />
            <Stat big={pri ? String(checkFirst.length) : "…"} text={checkFirst.length === 1 ? "area to check first" : "areas to check first"}
              sub={checkFirst[0] ? placeName(checkFirst[0].lat, checkFirst[0].lon) : undefined} />
            <Stat big={best.length ? best.map((m) => MONTHS[m]).join(" · ") : "…"} text="best months to look there" />
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------------ where */}
      <section className="mx-auto max-w-6xl px-5 py-14">
        <Step n={1} title="Where to look" lead="Each square is about 50 km. Orange: check first. Green: already found, keep watching. Grey stripes: never checked." />
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_24rem]">
          <div className="min-w-0 overflow-hidden rounded-3xl border border-line">
            {country && <CellMap cells={cells} cellDeg={0.5} styleOf={styleOf} version={`${code}-${mine.length}`}
              selected={focusCell ? mine.indexOf(focusCell) : null} onSelect={(i) => setPicked(mine[i]?.cell ?? null)}
              tooltipOf={(i) => placeName(mine[i].lat, mine[i].lon)} focus={focus} className="h-[28rem] w-full" />}
          </div>
          <div className="space-y-6">
            <div>
              <h3 className="text-sm font-semibold uppercase tracking-wider text-[#8a4a30]">Check first</h3>
              {!pri && <p className="mt-2 text-sm text-ink/60">Ranking places…</p>}
              {pri && checkFirst.length === 0 && <p className="mt-2 text-sm text-ink/60">No priority area in {name} right now.</p>}
              <ul className="mt-2 space-y-2">
                {checkFirst.map((c) => <PlaceCard key={c.cell} c={c} active={focusCell?.cell === c.cell} onPick={setPicked} kind="check" />)}
              </ul>
            </div>
            {watch.length > 0 && (
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-forest">Keep watching</h3>
                <ul className="mt-2 space-y-2">
                  {watch.map((c) => <PlaceCard key={c.cell} c={c} active={focusCell?.cell === c.cell} onPick={setPicked} kind="watch" />)}
                </ul>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------------ when */}
      <section className="bg-white">
        <div className="mx-auto max-w-6xl px-5 py-14">
          <Step n={2} title={`When to look${focusName ? ` · ${focusName}` : ""}`}
            lead="How favourable the weather is for Aedes mosquitoes, month by month, in a typical year (climate 2016–2025)." />
          {season ? (
            <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
              <SeasonChart values={season} best={best} />
              <div className="space-y-4">
                <Outlook values={season} />
                <RightNow weather={weather} />
              </div>
            </div>
          ) : <p className="mt-6 text-sm text-ink/60">{focusCell ? "Loading the seasons…" : "Choose a place above."}</p>}
        </div>
      </section>

      {/* ------------------------------------------------------------------ what happens next */}
      <section className="mx-auto max-w-6xl px-5 py-14">
        <Step n={3} title="Go, record, confirm" lead="A visit is planned, the team writes what it found, an expert confirms it, and the map updates by itself." />
        <ol className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            ["Plan the visit", "The team leader picks a place from the plan. The reason is saved with it."],
            ["Record the finding", "On site: mosquitoes found or not, how many sites, which method, a photo."],
            ["Expert confirms", "Only an expert can confirm a finding. Every step keeps who, when and why."],
            ["The map updates", "A confirmed finding changes the plan for everyone, the same day."],
          ].map(([t, d], i) => (
            <li key={t} className="rounded-3xl border border-line bg-white p-5">
              <span className="grid h-9 w-9 place-items-center rounded-full bg-mint font-display text-lg text-forest">{i + 1}</span>
              <p className="mt-3 font-semibold text-ink">{t}</p>
              <p className="mt-1 text-sm leading-6 text-ink/70">{d}</p>
            </li>
          ))}
        </ol>
        <div className="mt-6 flex flex-wrap items-center gap-4">
          {focusCell && (
            <Link href={`/investigations?cell=${encodeURIComponent(focusCell.cell)}&genus=${GENUS}`}
              className="rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-paper hover:bg-evergreen">
              Plan a visit · {focusName}</Link>
          )}
          {field && <p className="text-sm text-ink/60">{field.investigations} visit(s) recorded so far · {field.verified_found} confirmed finding(s)</p>}
        </div>
      </section>

      {/* ------------------------------------------------------------------ proof */}
      {top10 !== null && ev && (
        <section className="bg-mint/60">
          <div className="mx-auto max-w-6xl px-5 py-14">
            <Step n={4} title="Does it work? We tested it on the past."
              lead={`We gave the method only the data up to ${ev.cutoff_year}, then checked where Aedes mosquitoes were first reported in ${ev.label_window?.join("–")}.`} />
            <div className="mt-8 max-w-3xl space-y-4">
              <Bar label="Top 10% of places chosen by MosquitoVision" value={top10} color="bg-forest" />
              <Bar label="10% of places chosen at random" value={10} color="bg-[#B9B1A0]" />
              <p className="pt-2 text-base leading-7 text-ink">
                Checking only the top 10% of places would have found <b>{top10}%</b> of the new places, almost
                <b> {Math.round(top10 / 10)} times</b> more than checking at random.</p>
            </div>
          </div>
        </section>
      )}

      <section className="mx-auto flex max-w-6xl flex-wrap gap-3 px-5 py-10">
        <Link href={`/explore?country=${code}&layer=priority&genus=${GENUS}`} className="rounded-full border border-forest px-5 py-2.5 text-sm font-semibold text-forest hover:bg-mint">Open the full map</Link>
        <Link href="/predictions" className="rounded-full border border-forest px-5 py-2.5 text-sm font-semibold text-forest hover:bg-mint">See the seasons across the region</Link>
        <Link href="/investigations" className="rounded-full border border-forest px-5 py-2.5 text-sm font-semibold text-forest hover:bg-mint">Field visits</Link>
      </section>
    </div>
  );
}

function Stat({ big, text, sub }: { big: string; text: string; sub?: string }) {
  return (
    <div className="rounded-3xl border border-sage/20 bg-forest/60 p-5">
      <p className="font-display text-3xl text-paper">{big}</p>
      <p className="mt-1 text-sm text-mint/80">{text}</p>
      {sub && <p className="mt-1 text-sm font-semibold text-terracotta">{sub}</p>}
    </div>
  );
}

function Step({ n, title, lead }: { n: number; title: string; lead: string }) {
  return (
    <div className="max-w-3xl">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest">Step {n}</p>
      <h2 className="mt-2 font-display text-3xl text-ink">{title}</h2>
      <p className="mt-2 text-base leading-7 text-ink/70">{lead}</p>
    </div>
  );
}

function PlaceCard({ c, active, onPick, kind }: { c: PriorityCell; active: boolean; onPick: (cell: string) => void; kind: "check" | "watch" }) {
  const why = kind === "check"
    ? `Found recently in ${c.nearby_cells} of the 8 neighbouring areas${c.genus_last_year ? `, but here the last record is from ${c.genus_last_year}` : ", never here"}.`
    : `Found here recently (${c.genus_last_year ?? "recent"}). Keep monitoring.`;
  return (
    <li>
      <button type="button" onClick={() => onPick(c.cell)}
        className={`w-full rounded-2xl border p-4 text-left transition ${active ? "border-forest bg-mint/50" : "border-line bg-white hover:border-forest/40"}`}>
        <span className="flex items-center gap-2">
          <span className={`h-3 w-3 rounded-sm ${kind === "check" ? "bg-terracotta" : "bg-forest"}`} />
          <span className="font-semibold text-ink">{placeName(c.lat, c.lon)}</span>
        </span>
        <span className="mt-1 block text-sm leading-6 text-ink/70">{why}</span>
      </button>
    </li>
  );
}

function SeasonChart({ values, best }: { values: number[]; best: number[] }) {
  const now = new Date().getMonth();
  return (
    <div className="min-w-0 rounded-3xl border border-line bg-paper p-5">
      <div className="flex h-56 items-end gap-1.5 sm:gap-2" role="img"
        aria-label={`Best months: ${best.map((m) => MONTH_NAMES[m]).join(", ")}`}>
        {values.map((v, m) => (
          <div key={m} className="flex h-full flex-1 flex-col items-center justify-end gap-1">
            <div className={`w-full rounded-t-md ${best.includes(m) ? "bg-terracotta" : "bg-sage"}`} style={{ height: `${Math.max(4, v * 100)}%` }} />
            <span className={`text-[11px] ${m === now ? "font-bold text-forest" : "text-ink/60"}`}>{MONTHS[m]}</span>
            {m === now && <span className="h-1.5 w-1.5 rounded-full bg-forest" aria-label="this month" />}
          </div>
        ))}
      </div>
      <p className="mt-4 text-base text-ink">
        Best months to look: <b>{best.map((m) => MONTH_NAMES[m]).join(", ")}</b>.</p>
    </div>
  );
}

function Outlook({ values }: { values: number[] }) {
  const now = new Date().getMonth();
  const next = [1, 2, 3].map((k) => (now + k) % 12);
  const avg = next.reduce((s, m) => s + values[m], 0) / 3;
  const peak = Math.max(...values);
  const level = avg >= 0.75 * peak ? "high" : avg >= 0.5 * peak ? "medium" : "low";
  const trend = avg > values[now] + 0.03 ? "rising" : avg < values[now] - 0.03 ? "falling" : "steady";
  const start = values.findIndex((v, m) => m > now && v >= 0.6 * peak);
  const text = level === "low"
    ? `A quiet period. Conditions become favourable again from ${MONTH_NAMES[start >= 0 ? start : values.findIndex((v) => v >= 0.6 * peak)]}: prepare visits before then.`
    : level === "high" ? "Favourable conditions: a good time for field visits." : `Conditions are ${trend}: plan visits now.`;
  return (
    <div className="rounded-3xl border border-line bg-paper p-5">
      <p className="text-xs font-semibold uppercase tracking-wider text-forest">Next 3 months</p>
      <p className="mt-1 font-semibold text-ink">{next.map((m) => MONTH_NAMES[m]).join(", ")}</p>
      <p className="mt-2 text-sm leading-6 text-ink/75">{text}</p>
    </div>
  );
}

function RightNow({ weather }: { weather: Weather | null }) {
  const w = weather?.observed.windows["30"];
  const normal = weather?.normal;
  if (!w || w.T2M === null || normal?.T2M === undefined) {
    return <div className="rounded-3xl border border-line bg-paper p-5 text-sm text-ink/60">Loading this month&apos;s weather (NASA)…</div>;
  }
  const diff = Math.round((w.T2M - normal.T2M) * 10) / 10;
  const feel = diff >= 1 ? "warmer than usual" : diff <= -1 ? "cooler than usual" : "close to usual";
  return (
    <div className="rounded-3xl border border-line bg-paper p-5">
      <p className="text-xs font-semibold uppercase tracking-wider text-forest">Right now · last 30 days (NASA)</p>
      <p className="mt-1 font-display text-2xl text-ink">{w.T2M.toFixed(1)} °C <span className="text-base text-ink/60">({diff > 0 ? "+" : ""}{diff} °C)</span></p>
      <p className="mt-1 text-sm leading-6 text-ink/75">
        {feel[0].toUpperCase() + feel.slice(1)} for {normal.month_name}; {w.rain_days} rainy day(s).
        {diff >= 1 ? " Warm spells help mosquitoes develop faster." : ""}</p>
    </div>
  );
}

function Bar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div>
      <div className="flex items-baseline justify-between text-sm"><span className="text-ink">{label}</span><b className="text-ink">{value}%</b></div>
      <div className="mt-1 h-5 w-full overflow-hidden rounded-full bg-white">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${value}%` }} />
      </div>
    </div>
  );
}
