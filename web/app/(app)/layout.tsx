"use client";

import { useRouter } from "next/navigation";
import { useEffect, type ReactNode } from "react";
import Sidebar from "@/components/Sidebar";
import { ToastProvider } from "@/components/toast";
import { Spinner } from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { WorkspaceProvider } from "@/lib/workspace";

/** Authenticated shell: redirects to /login when there is no valid session. */
export default function AppLayout({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user) router.replace("/login");
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-500">
        <Spinner /> Yükleniyor…
      </div>
    );
  }

  return (
    <WorkspaceProvider>
      <ToastProvider>
        <div className="flex min-h-full">
          <Sidebar />
          <main className="min-w-0 flex-1">
            <div className="mx-auto max-w-[1400px] px-8 py-7 print:max-w-none print:p-0">{children}</div>
          </main>
        </div>
      </ToastProvider>
    </WorkspaceProvider>
  );
}
