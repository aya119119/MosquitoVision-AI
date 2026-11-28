import { ModuleNotice } from "@/components/ModuleNotice";

export default function EnvironmentPage() {
  return (
    <ModuleNotice
      phase="Phase 6 · Environmental intelligence"
      title="Environmental monitoring"
      description="The GBIF and NASA POWER pipeline is implemented and tested (core/mosquitovision/environmental, prediction). Its maps appear on the Suitability page after notebook 03 has run. Climate time series per area will be added here."
      requirement="A GBIF occurrence audit and DOI-backed download, the regional study-area gate, and NASA POWER data with quality checks are prerequisites. No credentials or downloaded records are included in this local build."
    />
  );
}
