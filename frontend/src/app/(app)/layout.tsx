import { AppShell } from "@/components/medvision/app-shell";
import { AuthProvider } from "@/components/medvision/providers";

export default function AppLayout({ children }: { children: React.ReactNode }) {
  return (
    <AuthProvider>
      <AppShell>{children}</AppShell>
    </AuthProvider>
  );
}
