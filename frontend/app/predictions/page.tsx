import { ModuleNotice } from "@/components/ModuleNotice";

export default function SuitabilityPage() {
  return (
    <ModuleNotice
      phase="Phase 7 · Predictive intelligence"
      title="Relative suitability"
      description="The project plans presence-only suitability analysis with spatial and temporal validation. No suitability values are currently calculated or displayed."
      requirement="This module depends on cleaned GBIF occurrences, climate features, background sampling, and blocked validation. Missing GBIF records will not be treated as confirmed absences."
    />
  );
}
