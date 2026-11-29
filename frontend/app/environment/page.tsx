import { redirect } from "next/navigation";

// Environmental monitoring now lives on the Explore page: click a place to see its recent NASA POWER weather.
export default function EnvironmentPage() {
  redirect("/explore");
}
