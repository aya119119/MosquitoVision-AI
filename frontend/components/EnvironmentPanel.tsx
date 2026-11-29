"use client";

import { useEffect, useState } from "react";
import { DataBadge } from "@/components/DataBadge";
import { API_URL } from "@/lib/api";
import {
  CellRecords, Driver, GenusResult, MONTH_NAMES, MONTHS, Weather, WeatherWindow,
} from "@/lib/suitability";

interface Props {
  lat: number;
  lon: number;
  index: number;            // position of the cell in suitability.json
  country: string | null;
  genus: string;
  month: number;
  result: GenusResult;
  records: CellRecords | null;
  drivers: Driver[];
  onClose: () => void;
}

const fmt = (v: number | null | undefined, unit: string) => (v === null || v === undefined ? "–" : `${v}${unit}`);
const day = (d: string) => `${d.slice(6, 8)}/${d.slice(4, 6)}/${d.slice(0, 4)}`;

/** Everything known about one 0.5° cell, each piece labelled with the kind of information it is. */
export function EnvironmentPanel({ lat, lon, index, country, genus, month, result, records, drivers, onClose }: Props) {
  const [weather, setWeather] = useState<Weather | null>(null);
  const [weatherError, setWeatherError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setWeather(null); setWeatherError(null);
    fetch(`${API_URL}/api/explore/weather?lat=${lat}&lon=${lon}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { detail?: string } | null)?.detail ?? `Error ${r.status}`);
        return (await r.json()) as Weather;
      })
      .then((w) => !cancelled && setWeather(w))
      .catch((e: Error) => !cancelled && setWeatherError(e.message));
    return () => { cancelled = true; };
  }, [lat, lon]);

  const layer = result.months[String(month)];
  const score = layer?.score[index] ?? null;
  const spread = layer?.spread[index] ?? null;
  const extrapolated = layer?.extrapolated[index] ?? null;
  const all = (layer?.score ?? []).filter((v): v is number => v !== null);
  const rank = score === null ? null : Math.round((100 * all.filter((v) => v < score).length) / Math.max(1, all.length));
  const yearly = Array.from({ length: 12 }, (_, m) => result.months[String(m + 1)]?.score[index] ?? null);
  const top = drivers.filter((d) => d.pr_auc_drop > 0).slice(0, 3);
  const genusRecords = records ? (records as unknown as Record<string, number>)[genus] : 0;
  const reliable = result.reliability.level === "supported";

  return (
    <aside className="animate-rise space-y-6 rounded-3xl border border-line bg-white p-6" aria-label="Selected place">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-forest">{country ?? "Selected cell"}</p>
          <h2 className="mt-1 text-xl font-semibold text-ink">
            {Math.abs(lat).toFixed(2)}°{lat >= 0 ? "N" : "S"}, {Math.abs(lon).toFixed(2)}°{lon >= 0 ? "E" : "W"}</h2>
          <p className="text-xs text-ink/50">0.5° cell, about 50 km across</p>
        </div>
        <button type="button" onClick={onClose} className="rounded-full border border-line px-3 py-1 text-sm" aria-label="Close panel">✕</button>
      </div>

      {/* --------------------------------------------------------------- model estimate */}
      <section>
        <div className="flex flex-wrap items-center gap-2"><h3 className="font-semibold text-ink">{genus} suitability in {MONTH_NAMES[month - 1]}</h3><DataBadge kind="model" /></div>
        {score === null ? <p className="mt-2 text-sm text-ink/60">No estimate here (climate data missing for this cell).</p> : (
          <>
            <p className="mt-2 text-sm leading-6 text-ink/80">Relative score <b>{score.toFixed(2)}</b>, higher than <b>{rank}%</b> of the
              study area this month. Disagreement between the five model versions: ±{(spread ?? 0).toFixed(2)}.</p>
            <div className="mt-3 flex h-16 items-end gap-1" role="img" aria-label={`Monthly scores for this cell, ${MONTH_NAMES[month - 1]} highlighted`}>
              {yearly.map((v, m) => (
                <div key={m} className="flex flex-1 flex-col items-center gap-1">
                  <div className={`w-full rounded-t ${m + 1 === month ? "bg-forest" : "bg-sage/60"}`} style={{ height: `${Math.round(48 * (v ?? 0))}px` }} />
                  <span className="text-[9px] text-ink/50">{MONTHS[m][0]}</span>
                </div>
              ))}
            </div>
            <p className="mt-2 text-xs leading-5 text-ink/60">Period: the average weather of 2016–2025 for each month. This is a seasonal
              pattern, not a forecast. Model: {result.model.replace("_", " ")}.</p>
            {(extrapolated ?? 0) > 0.2 && (
              <p className="mt-2 rounded-xl bg-terracotta/10 px-3 py-2 text-xs leading-5 text-[#8a4a30]">
                {Math.round(100 * (extrapolated ?? 0))}% of this cell&apos;s weather values are outside the range the model was trained on:
                treat this score as extrapolation.</p>
            )}
            <p className={`mt-2 rounded-xl px-3 py-2 text-xs leading-5 ${reliable ? "bg-mint/70 text-forest" : "bg-terracotta/10 text-[#8a4a30]"}`}>
              <b>{result.reliability.label}.</b> {result.reliability.reasons.join(" ")}</p>
          </>
        )}
      </section>

      {/* --------------------------------------------------------------- why */}
      <section>
        <h3 className="font-semibold text-ink">Why might this area be suitable for mosquito activity?</h3>
        <ul className="mt-3 space-y-3 text-sm leading-6 text-ink/80">
          {score !== null && (
            <li className="flex flex-col gap-1"><span><DataBadge kind="model" /></span>
              <span>{rank !== null && rank >= 66 ? "The model rates this place among the more suitable cells for this month."
                : rank !== null && rank <= 33 ? "The model rates this place among the less suitable cells for this month."
                : "The model rates this place as average for this month."}{" "}
                {top.length > 0 && <>Across the study area, the {genus} model relies most on {top.map((d) => d.name.toLowerCase()).join(", ")}
                  {" "}(learnt associations with past records, not proof of cause).</>}
                {!reliable && <> This model did not pass its checks, so do not read much into it.</>}</span></li>
          )}
          {weather?.explanations.map((e) => (
            <li key={e.factor} className="flex flex-col gap-1">
              <span className="flex flex-wrap gap-1"><DataBadge kind="weather" /><DataBadge kind="normal" /><DataBadge kind="general" /></span>
              <span><b>{e.factor}.</b> {e.text}</span></li>
          ))}
          {!weather && !weatherError && <li className="text-ink/50">Fetching recent weather from NASA POWER…</li>}
          {weatherError && <li className="text-[#8a4a30]">Weather unavailable: {weatherError}</li>}
        </ul>
      </section>

      {/* --------------------------------------------------------------- records */}
      <section>
        <div className="flex flex-wrap items-center gap-2"><h3 className="font-semibold text-ink">Historical records</h3><DataBadge kind="record" /></div>
        {records ? (
          <p className="mt-2 text-sm leading-6 text-ink/80">GBIF holds mosquito records here in <b>{records.cell_months}</b> month(s) between
            {" "}{records.first_year} and {records.last_year}: Aedes in {records.Aedes}, Anopheles in {records.Anopheles}, Culex in {records.Culex}.
            {genusRecords === 0 && ` No ${genus} record here — that does not mean ${genus} is absent.`}</p>
        ) : (
          <p className="mt-2 text-sm leading-6 text-ink/80">No GBIF mosquito record in this cell. That usually means nobody reported one,
            not that mosquitoes are absent.</p>
        )}
      </section>

      {/* --------------------------------------------------------------- weather table */}
      <section>
        <div className="flex flex-wrap items-center gap-2"><h3 className="font-semibold text-ink">Recent weather</h3><DataBadge kind="weather" /></div>
        {weather?.observed.last_date ? (
          <>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead><tr className="text-xs text-ink/50">
                  <th className="py-1 pr-3 font-normal" />
                  <th className="pr-3 font-normal">Last 7 days</th><th className="pr-3 font-normal">Last 30 days</th>
                  <th className="font-normal">Usual {weather.normal.month_name}</th></tr></thead>
                <tbody className="tabular-nums">
                  {([["Mean temperature", "T2M", " °C", "T2M"], ["Night (min)", "T2M_MIN", " °C", null], ["Day (max)", "T2M_MAX", " °C", null],
                    ["Rainfall (total)", "PRECTOTCORR", " mm", "PRECTOTCORR_month"], ["Humidity", "RH2M", " %", "RH2M"], ["Wind", "WS2M", " m/s", "WS2M"]] as const)
                    .map(([label, key, unit, normalKey]) => (
                      <tr key={key} className="border-t border-line">
                        <td className="py-1.5 pr-3 text-ink/70">{label}</td>
                        {(["7", "30"] as const).map((n) => (
                          <td key={n} className="pr-3">{fmt((weather.observed.windows[n] as WeatherWindow | undefined)?.[key] ?? null, unit)}</td>
                        ))}
                        <td>{normalKey ? fmt(weather.normal[normalKey] ?? null, unit) : "–"}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-xs leading-5 text-ink/60">Up to {day(weather.observed.last_date)}. {weather.observed.source}
              {" "}Usual values: <DataBadge kind="normal" /> {weather.normal.period}.</p>
          </>
        ) : weatherError ? <p className="mt-2 text-sm text-ink/60">Not available right now.</p>
          : <p className="mt-2 text-sm text-ink/50">Loading…</p>}
        <p className="mt-3 flex flex-wrap items-center gap-2 text-xs text-ink/60"><DataBadge kind="forecast" />
          {weather?.forecast_note ?? "No weather forecast is connected."}</p>
      </section>
    </aside>
  );
}
