"use client";

// Shared bits for the media library screens (UC02–UC05).

import { useEffect, useState } from "react";
import { StatusPill } from "@/components/ui";
import { useProjectScope } from "@/lib/workspace";
import { mediaApi } from "@/lib/api";

/** Seconds with fixed decimals, "–" for missing values. */
export function fmtSec(v: number | null | undefined, digits = 2): string {
  return v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits);
}

export function fmtNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return Number.isInteger(v) ? String(v) : v.toFixed(digits);
}

export function humanize(key: string): string {
  return key.replace(/_/g, " ");
}

export function StatusBadge({ status }: { status: string }) {
  return <StatusPill status={status} />;
}

/** 1–5 feature score as a small colored chip. */
export function ScoreChip({ value, title }: { value: number | null | undefined; title?: string }) {
  const v = value ?? null;
  const cls =
    v === null
      ? "bg-slate-50 text-slate-400 ring-slate-200"
      : v >= 4
        ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
        : v >= 3
          ? "bg-slate-50 text-slate-700 ring-slate-200"
          : "bg-rose-50 text-rose-700 ring-rose-200";
  return (
    <span title={title} className={`inline-block min-w-[1.75rem] rounded-md px-1.5 py-0.5 text-center text-xs font-semibold tabular-nums ring-1 ring-inset ${cls}`}>
      {v === null ? "–" : fmtNum(v)}
    </span>
  );
}

/** Short labels for the 8 T3.3 features in compact tables. */
export const FEATURE_ABBR: Record<string, string> = {
  technical_quality: "TQ",
  aesthetics: "AE",
  product_clarity: "PC",
  brand_visibility: "BV",
  attention: "AT",
  emotion: "EM",
  human_presence: "HP",
  information_value: "IV",
};

/**
 * Project-scoped signed token for <img>/<video> URLs (valid 4 h on the server).
 * Re-fetched every 3 h so a page left open keeps working.
 */
export function useMediaToken(projectId: number | null | undefined): { token: string | null; error: string | null } {
  const [token, setToken] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!projectId) return;
    let cancelled = false;
    const load = () =>
      mediaApi
        .mediaToken(projectId)
        .then((r) => {
          if (!cancelled) {
            setToken(r.token);
            setError(null);
          }
        })
        .catch((e: unknown) => {
          if (!cancelled) setError(e instanceof Error ? e.message : String(e));
        });
    void load();
    const timer = window.setInterval(load, 3 * 60 * 60 * 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [projectId]);

  return { token, error };
}

/**
 * Declares the project scope for the shell and renders nothing; the project navigation itself is in the sidebar.
 */
export function ProjectTabs({
  projectId,
}: {
  projectId: number;
  active?: "overview" | "media" | "library" | "references" | "plans";
}) {
  useProjectScope(projectId);
  return null;
}
