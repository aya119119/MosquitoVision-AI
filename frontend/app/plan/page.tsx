import { Suspense } from "react";
import { ActionPlan } from "@/components/ActionPlan";

export default function PlanPage() {
  return (
    <Suspense fallback={<p className="mt-24 text-center text-ink/60">Preparing the plan…</p>}>
      <ActionPlan />
    </Suspense>
  );
}
