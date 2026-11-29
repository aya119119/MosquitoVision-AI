/** One look per kind of information, used everywhere on the Explore page, so a model estimate is never mistaken for
 * an observation. */
export type DataKind = "record" | "ai" | "expert" | "weather" | "normal" | "forecast" | "model" | "general";

const KINDS: Record<DataKind, { label: string; style: string; text: string }> = {
  record: { label: "Historical record", style: "bg-terracotta/15 text-[#8a4a30]", text: "GBIF occurrence records, 2000–2025 (presence only)" },
  ai: { label: "AI visual observation", style: "bg-mint text-forest", text: "Photo analysed by the detector and classifier; not verified" },
  expert: { label: "Expert-validated", style: "bg-forest text-paper", text: "An expert approved or corrected the AI answer" },
  weather: { label: "Weather data", style: "bg-[#dfe8ef] text-[#28465a]", text: "NASA POWER daily estimates for the last days" },
  normal: { label: "Climate normal", style: "bg-sand text-ink", text: "NASA POWER long-term monthly average" },
  forecast: { label: "Weather forecast", style: "border border-dashed border-ink/30 text-ink/60", text: "Not connected: no forecast is shown anywhere" },
  model: { label: "Suitability estimate", style: "bg-[#ece6f3] text-[#4b3d63]", text: "Model output: relative similarity to recorded places, not presence" },
  general: { label: "General knowledge", style: "bg-white text-ink/70 ring-1 ring-line", text: "Textbook mosquito ecology, not a measurement" },
};

export function DataBadge({ kind }: { kind: DataKind }) {
  return <span className={`inline-flex whitespace-nowrap rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${KINDS[kind].style}`}>{KINDS[kind].label}</span>;
}

export function DataKey() {
  return (
    <details className="rounded-2xl border border-line bg-white p-4 text-sm">
      <summary className="cursor-pointer font-semibold text-ink">What each label means</summary>
      <dl className="mt-3 grid gap-2 sm:grid-cols-2">
        {(Object.keys(KINDS) as DataKind[]).map((k) => (
          <div key={k} className="flex items-start gap-2"><dt><DataBadge kind={k} /></dt><dd className="text-ink/70">{KINDS[k].text}</dd></div>
        ))}
      </dl>
    </details>
  );
}
