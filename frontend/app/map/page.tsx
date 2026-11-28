import { ModuleNotice } from "@/components/ModuleNotice";

export default function GeographyPage() {
  return (
    <ModuleNotice
      phase="Phases 7–8 · Geospatial decision support"
      title="Geographical view"
      description="The monthly suitability map with GBIF record coverage and model uncertainty is on the Suitability page. This page will add expert-validated observations from the portal once real verifications exist."
      requirement="A map will be added only when geospatial outputs exist, and will show observation coverage and uncertainty alongside every suitability layer."
    />
  );
}
