"use client";

// Toast notifications (UI redesign §2): short feedback after save / approve / render actions.

import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { cx } from "@/components/ui";

type ToastTone = "success" | "error" | "info";

interface ToastItem {
  id: number;
  tone: ToastTone;
  title: string;
  body?: string;
}

interface ToastApi {
  success: (title: string, body?: string) => void;
  error: (title: string, body?: string) => void;
  info: (title: string, body?: string) => void;
}

const ToastContext = createContext<ToastApi | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const nextId = useRef(1);

  const dismiss = useCallback((id: number) => setItems((xs) => xs.filter((x) => x.id !== id)), []);

  const push = useCallback(
    (tone: ToastTone, title: string, body?: string) => {
      const id = nextId.current++;
      setItems((xs) => [...xs.slice(-3), { id, tone, title, body }]);
      window.setTimeout(() => dismiss(id), tone === "error" ? 8000 : 4500);
    },
    [dismiss],
  );

  const api = useMemo<ToastApi>(
    () => ({
      success: (t, b) => push("success", t, b),
      error: (t, b) => push("error", t, b),
      info: (t, b) => push("info", t, b),
    }),
    [push],
  );

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed bottom-4 print:hidden right-4 z-50 flex w-80 flex-col gap-2">
        {items.map((t) => (
          <div
            key={t.id}
            className="pointer-events-auto flex gap-3 rounded-xl bg-white px-4 py-3 shadow-lg ring-1 ring-slate-200"
          >
            <span
              className={cx(
                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full",
                t.tone === "success" && "bg-emerald-100 text-emerald-700",
                t.tone === "error" && "bg-rose-100 text-rose-700",
                t.tone === "info" && "bg-sky-100 text-sky-700",
              )}
            >
              <Icon name={t.tone === "success" ? "check" : t.tone === "error" ? "alert" : "info"} className="h-3 w-3" />
            </span>
            <div className="min-w-0 flex-1 text-sm">
              <div className="font-medium text-slate-900">{t.title}</div>
              {t.body && <div className="mt-0.5 break-words text-slate-500">{t.body}</div>}
            </div>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              className="self-start rounded p-0.5 text-slate-400 hover:text-slate-700"
              aria-label="Kapat"
            >
              <Icon name="x" className="h-3.5 w-3.5" />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

const NOOP: ToastApi = { success: () => undefined, error: () => undefined, info: () => undefined };

export function useToast(): ToastApi {
  return useContext(ToastContext) ?? NOOP;
}
