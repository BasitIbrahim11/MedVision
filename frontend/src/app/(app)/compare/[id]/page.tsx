import { redirect } from "next/navigation";

export default async function CompareRedirect({ params }: { params: Promise<{ id: string }> }) {
  redirect(`/comparative-analysis/${(await params).id}`);
}
