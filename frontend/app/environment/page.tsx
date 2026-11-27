import { ModuleNotice } from "@/components/ModuleNotice";

export default function EnvironmentPage() {
  return (
    <ModuleNotice
      phase="Phase 6 · Environmental intelligence"
      title="Environmental monitoring"
      description="The GBIF search client and NASA POWER settings are present in the Python project. This page will display audited occurrence and climate records after the workflows produce their validated outputs."
      requirement="A GBIF occurrence audit and DOI-backed download, the regional study-area gate, and NASA POWER data with quality checks are prerequisites. No credentials or downloaded records are included in this local build."
    />
  );
}
