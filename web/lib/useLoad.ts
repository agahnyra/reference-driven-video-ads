"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage } from "./api";

export interface LoadState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  reload: () => Promise<void>;
  setData: (data: T | null) => void;
}

/** Run an async loader on mount (and when deps change); exposes data/error/loading/reload. */
export function useLoad<T>(loader: () => Promise<T>, deps: readonly unknown[] = []): LoadState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const loaderRef = useRef(loader);
  loaderRef.current = loader;

  const reload = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await loaderRef.current());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error, loading, reload, setData };
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("tr-TR", { dateStyle: "medium", timeStyle: "short" });
}

export interface PollState<T> extends LoadState<T> {
  /** last background refresh failed (shown as a small warning instead of being swallowed) */
  pollError: string | null;
  polling: boolean;
}

/**
 * useLoad + background refresh every `intervalMs` while `isActive(data)` is true.
 * A failed refresh keeps the last data and exposes `pollError`; the next successful refresh clears it.
 */
export function usePoll<T>(
  loader: () => Promise<T>,
  deps: readonly unknown[],
  isActive: (data: T) => boolean,
  intervalMs = 3000,
): PollState<T> {
  const state = useLoad<T>(loader, deps);
  const [pollError, setPollError] = useState<string | null>(null);
  const loaderRef = useRef(loader);
  loaderRef.current = loader;
  const activeRef = useRef(isActive);
  activeRef.current = isActive;
  const polling = state.data !== null && activeRef.current(state.data);
  const { setData } = state;

  useEffect(() => {
    if (!polling) return;
    const timer = window.setInterval(() => {
      loaderRef.current().then(
        (d) => {
          setData(d);
          setPollError(null);
        },
        (e: unknown) => setPollError(errorMessage(e)),
      );
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [polling, intervalMs, setData]);

  return { ...state, pollError, polling };
}

/** Short relative time in Turkish ("3 dk önce"), falls back to the date. */
export function timeAgo(iso: string | null | undefined): string {
  if (!iso) return "–";
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return iso;
  const s = Math.round((Date.now() - t) / 1000);
  if (s < 60) return "az önce";
  if (s < 3600) return `${Math.floor(s / 60)} dk önce`;
  if (s < 86400) return `${Math.floor(s / 3600)} sa önce`;
  if (s < 7 * 86400) return `${Math.floor(s / 86400)} gün önce`;
  return new Date(iso).toLocaleDateString("tr-TR");
}
