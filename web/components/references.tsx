"use client";

// Shared bits for the reference screens (UC15–UC20, DFD 7.0 / 9.0, store D6).

import type { ReactNode } from "react";
import { Badge, Callout, StatusPill } from "@/components/ui";
import { fmtNum, humanize } from "@/components/media";
import { CHANNEL_LABEL, CLIP_ROLE_LABEL, label } from "@/lib/labels";

export const R9_ACK_TEXT =
  "Bu rakip medyasının yalnızca iç analizde kullanılacağını ve hiçbir zaman yeniden yayınlanmayacağını onaylıyorum.";

/** Turkish label for a reference source_type. */
export const SOURCE_LABEL: Record<string, string> = {
  competitor: "Rakip",
  winner: "Kendi içeriğimiz",
};

export function platformLabel(p: string | null | undefined): string {
  return label(CHANNEL_LABEL, p);
}

/** Standing R9 / report §3.4 note shown on every reference screen. */
export function InternalUseNote({ className = "mb-6" }: { className?: string }) {
  return (
    <Callout tone="warning" className={className} title="Rakip içerikleri yalnızca iç analiz içindir">
      Rakip medyası hiçbir çıktıda kullanılmaz ve yeniden yayınlanmaz; kullanıcı adları saklanmaz. Sistem veri kazımaz
      (scraping yok): içerikler resmi API ile gelir ya da Meta Ad Library medyasını resmi snapshot bağlantısından siz
      elle eklersiniz.
    </Callout>
  );
}

export function SourceBadge({ source }: { source: string }) {
  return source === "winner" ? (
    <Badge tone="accent" title="Kendi kazanan içeriğiniz">
      {SOURCE_LABEL.winner}
    </Badge>
  ) : (
    <Badge>{label(SOURCE_LABEL, source)}</Badge>
  );
}

export function AnalysisBadge({ status }: { status: string | null | undefined }) {
  if (!status) return <span className="text-xs text-slate-400">Analiz edilmedi</span>;
  return <StatusPill status={status} />;
}

export function isAnalysisActive(status: string | null | undefined): boolean {
  return status === "queued" || status === "processing";
}

export function ApprovalBadge({ status }: { status: string }) {
  return <StatusPill status={status} />;
}

export function SuccessCell({ score, successful }: { score: number | null; successful: boolean }) {
  if (score === null || score === undefined) return <span className="text-xs text-slate-400">Puanlanmadı</span>;
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="font-semibold tabular-nums">{fmtNum(score, 2)}</span>
      {successful && <Badge tone="success">Başarılı</Badge>}
    </span>
  );
}

const ROLE_COLORS: Record<string, string> = {
  hook: "bg-rose-400",
  establishing: "bg-sky-400",
  feature: "bg-indigo-400",
  usage: "bg-emerald-400",
  climax: "bg-amber-400",
  closing: "bg-violet-400",
};

export function roleColor(role: string): string {
  return ROLE_COLORS[role] ?? "bg-slate-400";
}

export function roleLabel(role: string): string {
  return label(CLIP_ROLE_LABEL, role);
}

export function RoleSequence({ roles }: { roles: string[] | null | undefined }) {
  if (!roles || roles.length === 0) return <span className="text-xs text-slate-400">–</span>;
  return (
    <span className="inline-flex flex-wrap items-center gap-1 text-xs">
      {roles.map((r, i) => (
        <span key={i} className="inline-flex items-center gap-1">
          {i > 0 && <span className="text-slate-300">→</span>}
          <span
            title={r}
            className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-1.5 py-0.5 text-slate-700 ring-1 ring-inset ring-slate-200"
          >
            <span className={`inline-block h-2 w-2 rounded-full ${roleColor(r)}`} />
            {roleLabel(r)}
          </span>
        </span>
      ))}
    </span>
  );
}

/** One horizontal bar per slot, length proportional to its (median) duration. */
export function SlotBars({ roles, durations }: { roles: string[]; durations: (number | null | undefined)[] }) {
  const max = Math.max(1e-6, ...durations.map((d) => d ?? 0));
  return (
    <div className="space-y-1.5">
      {roles.map((r, i) => {
        const d = durations[i];
        return (
          <div key={i} className="flex items-center gap-2 text-xs">
            <span className="w-28 shrink-0 truncate text-slate-600" title={r}>
              {i + 1}. {roleLabel(r)}
            </span>
            <div className="h-4 flex-1 overflow-hidden rounded bg-slate-100">
              <div
                className={`h-full rounded ${roleColor(r)}`}
                style={{ width: `${d ? Math.max(2, (d / max) * 100) : 0}%` }}
              />
            </div>
            <span className="w-14 shrink-0 text-right tabular-nums text-slate-700">
              {d === null || d === undefined ? "–" : `${fmtNum(d, 2)} sn`}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Comma/newline separated text → trimmed non-empty list. */
export function parseList(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Model yes/no answers and booleans in Turkish; other values unchanged. */
export function yesNo(v: string | boolean | null | undefined): string {
  if (v === true || v === "yes") return "evet";
  if (v === false || v === "no") return "hayır";
  if (v === null || v === undefined || v === "") return "–";
  return String(v);
}

export function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "string") return v;
  if (typeof v === "number") return fmtNum(v, 3);
  if (typeof v === "boolean") return yesNo(v);
  if (Array.isArray(v)) return v.map((x) => show(x)).join(" / ");
  return JSON.stringify(v);
}

export function Item({ label, children, title }: { label: string; children: ReactNode; title?: string }) {
  return (
    <div title={title}>
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="mt-1 break-words text-sm text-slate-900">{children}</dd>
    </div>
  );
}

/** Small uppercase-free sub-heading inside cards. */
export function SubLabel({ children }: { children: ReactNode }) {
  return <div className="mb-1.5 text-xs font-medium text-slate-500">{children}</div>;
}

export { humanize };
