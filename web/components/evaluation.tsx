"use client";

// Evaluation UI pieces shared by the researcher (/evaluation, Turkish UI) and participant (/eval/[token]) screens.
// Participant-facing wording is part of the research protocol and stays as written; `lang="tr"` only switches the
// small researcher-side labels.

import { useEffect, useRef, useState } from "react";
import { Icon } from "@/components/icons";
import { cx } from "@/components/ui";

type Lang = "en" | "tr";

/** Production time in Turkish units for researcher screens ("12 dk 5 sn", "1 sa 4 dk"). */
export function fmtDuration(s: number | null | undefined): string {
  if (s === null || s === undefined) return "–";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m >= 60 ? `${Math.floor(m / 60)} sa ${m % 60} dk` : `${m} dk ${sec} sn`;
}

/**
 * Plays only the window [start, end] of a video (a candidate clip inside the proxy). Seeking outside the
 * window is clamped and playback stops at the end, so coders judge the same clip as the model.
 * Times are shown relative to the window start; no file name or id is shown.
 */
export function WindowedVideo({
  src,
  start,
  end,
  seekTo,
  onEnded,
  className,
  lang = "en",
}: {
  src: string;
  start?: number | null;
  end?: number | null;
  seekTo?: { t: number; n: number } | null;
  onEnded?: () => void;
  className?: string;
  lang?: Lang;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);
  const s = start ?? 0;
  const e = end ?? null;
  const unit = lang === "tr" ? "sn" : "s";

  useEffect(() => {
    if (seekTo && ref.current) {
      ref.current.currentTime = Math.max(s, seekTo.t);
      void ref.current.play().catch(() => undefined);
    }
  }, [seekTo, s]);

  return (
    <div className={className}>
      <div className="overflow-hidden rounded-lg bg-black ring-1 ring-slate-900/10">
        <video
          key={src}
          ref={ref}
          src={src}
          controls
          playsInline
          preload="metadata"
          controlsList="nodownload noplaybackrate"
          disablePictureInPicture
          onContextMenu={(ev) => ev.preventDefault()}
          className="mx-auto block max-h-[60vh] w-full bg-black"
          onLoadedMetadata={(ev) => {
            ev.currentTarget.currentTime = s;
          }}
          onSeeking={(ev) => {
            const v = ev.currentTarget;
            if (v.currentTime < s - 0.05) v.currentTime = s;
            if (e !== null && v.currentTime > e) v.currentTime = s;
          }}
          onTimeUpdate={(ev) => {
            const v = ev.currentTarget;
            setNow(v.currentTime - s);
            if (e !== null && v.currentTime >= e) {
              v.pause();
              v.currentTime = s;
              onEnded?.();
            }
          }}
          onEnded={() => onEnded?.()}
        />
      </div>
      <div className="mt-1.5 flex justify-between text-xs tabular-nums text-slate-500">
        <span>
          {e !== null
            ? `${lang === "tr" ? "Klip" : "Clip"}: 0.0 – ${(e - s).toFixed(1)} ${unit}`
            : lang === "tr"
              ? "Tüm video"
              : "Whole video"}
        </span>
        <span>
          {Math.max(0, now).toFixed(1)} {unit}
        </span>
      </div>
    </div>
  );
}

/** One fixed-answer question as a row of radio buttons (large tap targets on the participant screen). */
export function OptionGroup({
  name,
  options,
  value,
  onChange,
  disabled,
  size = "md",
}: {
  name: string;
  options: string[];
  value: string | undefined;
  onChange: (v: string) => void;
  disabled?: boolean;
  size?: "sm" | "md";
}) {
  return (
    <div className="flex flex-wrap gap-2" role="radiogroup">
      {options.map((o) => {
        const on = value === o;
        return (
          <label
            key={o}
            className={cx(
              "inline-flex select-none items-center justify-center rounded-lg font-medium ring-1 ring-inset transition-colors",
              "has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-indigo-600",
              size === "sm" ? "min-h-8 px-3 text-xs" : "min-h-11 min-w-[3.5rem] px-4 text-sm",
              on
                ? "bg-indigo-600 text-white ring-indigo-600 shadow-sm"
                : "bg-white text-slate-700 ring-slate-300 hover:bg-indigo-50 hover:ring-indigo-300",
              disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer",
            )}
          >
            <input
              type="radio"
              className="sr-only"
              name={name}
              value={o}
              checked={on}
              disabled={disabled}
              onChange={() => onChange(o)}
            />
            {o.replace(/_/g, " ")}
          </label>
        );
      })}
    </div>
  );
}

const CONTEXT_LABELS: Record<Lang, { category: string; product: string; brand: string; terms: string }> = {
  en: { category: "Category", product: "Product", brand: "Brand", terms: "Terms" },
  tr: { category: "Kategori", product: "Ürün", brand: "Marka", terms: "Terimler" },
};

export function ContextBox({ context, lang = "en" }: { context: Record<string, unknown>; lang?: Lang }) {
  const tm = (context.term_mapping ?? {}) as Record<string, string>;
  const l = CONTEXT_LABELS[lang];
  const row = (label: string, value: string) => (
    <>
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="text-slate-900">{value}</dd>
    </>
  );
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 rounded-lg bg-slate-50 px-3 py-2.5 text-sm ring-1 ring-inset ring-slate-200">
      {context.category ? row(l.category, String(context.category)) : null}
      {context.product_name ? row(l.product, String(context.product_name)) : null}
      {context.brand_name ? row(l.brand, String(context.brand_name)) : null}
      {Object.keys(tm).length > 0 &&
        row(
          l.terms,
          Object.entries(tm)
            .map(([k, v]) => (lang === "tr" ? `"${k}": ${v}` : `"${k}" means ${v}`))
            .join("; "),
        )}
    </dl>
  );
}

export function ProtocolBox({ text, title = "Coding protocol (the same questions the model answers)" }: { text: string; title?: string }) {
  if (!text) return null;
  return (
    <details className="group rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
      <summary className="flex min-h-11 cursor-pointer list-none items-center justify-between gap-2 px-4 py-3 text-sm font-medium text-slate-800 [&::-webkit-details-marker]:hidden">
        <span className="flex items-center gap-2">
          <Icon name="file" className="h-4 w-4 shrink-0 text-slate-400" />
          {title}
        </span>
        <Icon name="chevronDown" className="h-4 w-4 shrink-0 text-slate-400 transition-transform group-open:rotate-180" />
      </summary>
      <pre className="max-h-80 overflow-auto whitespace-pre-wrap border-t border-slate-100 px-4 py-3 font-sans text-xs leading-relaxed text-slate-700">
        {text}
      </pre>
    </details>
  );
}

/** Compact done/total bar for participant progress. */
export function ProgressBar({ done, total, className }: { done: number; total: number; className?: string }) {
  const pct = total > 0 ? Math.round((done / total) * 100) : 0;
  return (
    <div className={cx("flex items-center gap-2", className)}>
      <div
        className="h-2 w-28 overflow-hidden rounded-full bg-slate-200 sm:w-32"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={done}
      >
        <div
          className={cx("h-full rounded-full transition-all", pct >= 100 ? "bg-emerald-500" : "bg-indigo-600")}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="text-xs font-medium tabular-nums text-slate-600">
        {done}/{total}
      </span>
    </div>
  );
}
