import { ModuleNotice } from "@/components/ModuleNotice";

export default function GeographyPage() {
  return (
    <ModuleNotice
      phase="Phases 7–8 · Geospatial decision support"
      title="Geographical view"
      description="Maps will combine validated observations, environmental coverage, and suitable-area estimates. There are no real map layers to plot yet."
      requirement="A map will be added only when geospatial outputs exist, and will show observation coverage and uncertainty alongside every suitability layer."
    />
  );
}
