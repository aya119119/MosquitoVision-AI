import { redirect } from "next/navigation";

// The geography page became the Explore page (map, records, weather and explanations).
export default function MapPage() {
  redirect("/explore");
}
