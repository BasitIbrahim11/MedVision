"use client";

import { ThemeProvider } from "next-themes";
import { useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import type { Detail, Permission, User } from "@/lib/types";

interface AuthState {
  user: User | null;
  loading: boolean;
  refresh: () => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthState>({
  user: null,
  loading: true,
  refresh: async () => undefined,
  logout: async () => undefined,
});

export function useAuth() {
  return useContext(AuthContext);
}

/** Permission check for the interface. The API enforces the same permissions on every request; hiding a control
 * here only keeps the interface honest about what the account can do. */
export function useCan() {
  const { user } = useContext(AuthContext);
  return useCallback((perm: Permission) => !!user?.permissions?.includes(perm), [user]);
}

/** Notify once when a document the user is watching finishes generating (Settings > Notifications). */
export function useReadyNotice(status: string | undefined, label: string) {
  const { user } = useContext(AuthContext);
  const enabled = user?.preferences?.notify_ready !== false;
  const prev = useRef(status);
  useEffect(() => {
    const was = prev.current;
    prev.current = status;
    if (!enabled || !status || !was || was === status) return;
    if ((was === "queued" || was === "running") && status === "completed") toast.success(`${label} is ready`);
    if ((was === "queued" || was === "running") && status === "failed") toast.error(`${label} could not be generated`);
  }, [status, label, enabled]);
}

/** The user's preferred answer/report detail level (Settings), defaulting to "balanced". */
export function usePreferredDetail(): Detail {
  const { user } = useContext(AuthContext);
  const d = user?.preferences?.default_detail;
  return d === "short" || d === "detailed" ? d : "balanced";
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      setUser(await api<User>("/auth/me"));
    } catch {
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  const router = useRouter();
  const logout = useCallback(async () => {
    await api("/auth/logout", { method: "POST" });
    setUser(null);
    router.replace("/login");
    router.refresh();
  }, [router]);

  // role and permission changes made by an administrator apply when the user returns to the window
  useEffect(() => {
    const onFocus = () => void refresh();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [refresh]);

  useEffect(() => {
    let cancelled = false;
    api<User>("/auth/me")
      .then((u) => !cancelled && setUser(u))
      .catch(() => !cancelled && setUser(null))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, []);

  return <AuthContext.Provider value={{ user, loading, refresh, logout }}>{children}</AuthContext.Provider>;
}

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider attribute="class" defaultTheme="dark" enableSystem disableTransitionOnChange>
      <TooltipProvider>
        {children}
        <Toaster richColors closeButton position="top-right" />
      </TooltipProvider>
    </ThemeProvider>
  );
}
