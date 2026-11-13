import { redirect } from "next/navigation";

/** "Compare Images" was renamed to Comparative Analysis. */
export default function CompareRedirect() {
  redirect("/comparative-analysis");
}
