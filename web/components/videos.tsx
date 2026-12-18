"use client";

// Video lists (UI redesign §8.3): every rendered video of a brief, a storyboard or a project, with preview, the
// storyboard and concept it came from, format and approval state. Shared by the brief "Videolar" tab, the
// storyboard "Videolar" tab and the project Videos page. Data: GET /briefs/{id}/creatives (UC13) + plan summaries.

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { useMediaToken } from "@/components/media";
import { Button, EmptyState, ErrorBox, Select, StatusPill, cx } from "@/components/ui";
import { CHANNEL_LABEL, CONCEPT_LABEL, GOAL_LABEL, HOOK_ANGLE_LABEL, humanizeKey, label, statusMeta } from "@/lib/labels";
import { planApi, type CreativeOut, type PlanSummary } from "@/lib/planApi";
import { formatDate } from "@/lib/useLoad";

/** Approval states in review order; the chips show these first, then any other state found in the data. */
const STATUS_ORDER = ["pending", "approved", "rejected"];

export function conceptText(p: PlanSummary | undefined | null): string | null {
  if (!p?.concept_name) return null;
  const c = CONCEPT_LABEL[p.concept_name] ?? humanizeKey(p.concept_name);
  const h = p.hook_angle ? HOOK_ANGLE_LABEL[p.hook_angle] ?? humanizeKey(p.hook_angle) : null;
  return h && h !== c ? `${c} · kanca: ${h.toLocaleLowerCase("tr")}` : c;
}

/** Briefs often share a product name; "Product #3 · Dönüşüm" tells them apart. */
export function briefName(b: { brief_id: number; product_name: string; goal: string }): string {
  return `${b.product_name} #${b.brief_id} · ${label(GOAL_LABEL, b.goal)}`;
}

export function videoStatusCounts(videos: CreativeOut[]): { status: string; count: number }[] {
  const m = new Map<string, number>();
  for (const v of videos) m.set(v.approval_status, (m.get(v.approval_status) ?? 0) + 1);
  const keys = [...STATUS_ORDER.filter((k) => m.has(k)), ...[...m.keys()].filter((k) => !STATUS_ORDER.includes(k))];
  return keys.map((k) => ({ status: k, count: m.get(k) ?? 0 }));
}

const DOT: Record<string, string> = {
  success: "bg-emerald-500",
  warning: "bg-amber-500",
  danger: "bg-rose-500",
  info: "bg-sky-500",
  accent: "bg-indigo-500",
  neutral: "bg-slate-400",
};

/** Clickable status chips: "Tümü 96 · Onay bekliyor 90 · Onaylandı 4 · Reddedildi 2". */
export function VideoStatusChips({
  videos,
  value,
  onChange,
}: {
  videos: CreativeOut[];
  value: string;
  onChange: (status: string) => void;
}) {
  const counts = videoStatusCounts(videos);
  const chip = (key: string, text: string, count: number, dot?: string) => (
    <button
      key={key}
      type="button"
      aria-pressed={value === key}
      onClick={() => onChange(key)}
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset transition-colors",
        value === key ? "bg-indigo-50 text-indigo-700 ring-indigo-200" : "bg-white text-slate-600 ring-slate-200 hover:bg-slate-50",
      )}
    >
      {dot && <span className={cx("h-1.5 w-1.5 rounded-full", dot)} />}
      {text}
      <span className="tabular-nums text-slate-400">{count}</span>
    </button>
  );
  return (
    <div className="flex flex-wrap gap-1.5">
      {chip("all", "Tümü", videos.length)}
      {counts.map((c) => {
        const m = statusMeta(c.status);
        return chip(c.status, m.label, c.count, DOT[m.tone] ?? DOT.neutral);
      })}
    </div>
  );
}

/** Loads the video only when the card scrolls into view; plays muted on hover. */
function Preview({ src, ratio }: { src: string | null; ratio: string | null }) {
  const box = useRef<HTMLDivElement>(null);
  const vid = useRef<HTMLVideoElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const el = box.current;
    if (!el || visible) return;
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        setVisible(true);
        io.disconnect();
      }
    }, { rootMargin: "200px" });
    io.observe(el);
    return () => io.disconnect();
  }, [visible]);
  return (
    <div
      ref={box}
      className="flex h-56 items-center justify-center bg-slate-900"
      onMouseEnter={() => void vid.current?.play().catch(() => undefined)}
      onMouseLeave={() => {
        if (!vid.current) return;
        vid.current.pause();
        vid.current.currentTime = 0.5;
      }}
    >
      {src && visible ? (
        <video
          ref={vid}
          src={`${src}#t=0.5`}
          preload="metadata"
          muted
          playsInline
          loop
          className="max-h-full max-w-full"
          style={{ aspectRatio: (ratio ?? "9:16").replace(":", " / ") }}
        />
      ) : (
        <span className="text-xs text-slate-500">{src ? "" : "Dosya yok"}</span>
      )}
    </div>
  );
}

function VideoCard({
  v,
  plan,
  brief,
  src,
}: {
  v: CreativeOut;
  plan: PlanSummary | undefined;
  brief?: string;
  src: string | null;
}) {
  const concept = conceptText(plan);
  return (
    <div className="group overflow-hidden rounded-xl bg-white shadow-sm ring-1 ring-slate-200 transition hover:shadow-md hover:ring-indigo-300">
      <Link href={`/creatives/${v.creative_id}`} aria-label={`Video #${v.creative_id}`} className="relative block">
        <Preview src={v.has_file ? src : null} ratio={v.aspect_ratio} />
        <span className="absolute left-2 top-2 rounded-full bg-white/95 shadow-sm">
          <StatusPill status={v.approval_status} />
        </span>
      </Link>
      <div className="space-y-1.5 px-4 py-3">
        <div className="flex items-center justify-between gap-2">
          <Link
            href={`/creatives/${v.creative_id}`}
            className="min-w-0 truncate whitespace-nowrap text-sm font-semibold text-slate-900 hover:text-indigo-700"
          >
            Video #{v.creative_id}
            <span className="ml-1.5 font-normal text-slate-500">{v.aspect_ratio ?? "–"}</span>
          </Link>
        </div>
        <div className="truncate text-xs text-slate-600" title={concept ?? undefined}>
          {v.plan_id ? (
            <Link href={`/plans/${v.plan_id}`} className="text-indigo-700 hover:underline">
              Storyboard #{v.plan_id}
            </Link>
          ) : (
            "–"
          )}
          {concept && <span className="text-slate-500"> · {concept}</span>}
        </div>
        <div className="truncate text-xs text-slate-400">
          {brief && (
            <>
              <Link href={`/briefs/${v.brief_id}`} className="hover:text-indigo-700 hover:underline">
                {brief}
              </Link>{" "}
              ·{" "}
            </>
          )}
          {v.channel ? `${label(CHANNEL_LABEL, v.channel)} · ` : ""}
          {formatDate(v.created_at)}
        </div>
      </div>
    </div>
  );
}

/**
 * All videos with filters (status chips, format, storyboard, brief) and paging. Filter state lives in the URL owner
 * when `status`/`onStatus` are given (so a status chip on the overview can open the filtered list); otherwise local.
 */
export function VideoList({
  creatives,
  plans = [],
  briefs,
  projectId,
  status: statusProp,
  onStatus,
  planFilter: planProp,
  onPlanFilter,
  hidePlanFilter = false,
  error,
  emptyHint = "Storyboard onaylanıp render edilince videolar burada görünür.",
  pageSize = 24,
}: {
  creatives: CreativeOut[];
  plans?: PlanSummary[];
  /** brief_id → name; shows the brief on each card and a brief filter (project page). */
  briefs?: Record<number, string>;
  projectId: number;
  status?: string;
  onStatus?: (s: string) => void;
  planFilter?: number | null;
  onPlanFilter?: (id: number | null) => void;
  hidePlanFilter?: boolean;
  error?: string | null;
  emptyHint?: string;
  pageSize?: number;
}) {
  const { token, error: tokenError } = useMediaToken(projectId);
  const [statusLocal, setStatusLocal] = useState("all");
  const [planLocal, setPlanLocal] = useState<number | null>(null);
  const [format, setFormat] = useState("all");
  const [briefId, setBriefId] = useState<number | null>(null);
  const [shown, setShown] = useState(pageSize);
  const status = statusProp ?? statusLocal;
  const setStatus = onStatus ?? setStatusLocal;
  const planId = planProp !== undefined ? planProp : planLocal;
  const setPlanId = onPlanFilter ?? setPlanLocal;

  const videos = useMemo(
    () => creatives.filter((c) => c.type === "video").sort((a, b) => b.creative_id - a.creative_id),
    [creatives],
  );
  const planById = useMemo(() => new Map(plans.map((p) => [p.plan_id, p])), [plans]);
  // Filters narrow each other: chips count within the other filters, the other selects list what exists.
  const scoped = videos.filter(
    (v) =>
      (format === "all" || v.aspect_ratio === format) &&
      (planId === null || v.plan_id === planId) &&
      (briefId === null || v.brief_id === briefId),
  );
  const filtered = scoped.filter((v) => status === "all" || v.approval_status === status);
  const formats = [...new Set(videos.map((v) => v.aspect_ratio).filter(Boolean))] as string[];
  const planIds = [...new Set(videos.map((v) => v.plan_id).filter((x): x is number => x !== null))].sort((a, b) => b - a);
  const briefIds = briefs ? [...new Set(videos.map((v) => v.brief_id))].sort((a, b) => b - a) : [];

  useEffect(() => setShown(pageSize), [status, format, planId, briefId, pageSize]);

  if (error) return <ErrorBox message={error} />;
  if (videos.length === 0)
    return <EmptyState icon="clapper" title="Henüz video yok" description={emptyHint} className="py-10" />;

  const src = (id: number) => (token ? planApi.creativeFileUrl(id, token) : null);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <VideoStatusChips videos={scoped} value={status} onChange={setStatus} />
        <div className="flex flex-wrap items-center gap-2">
          {briefs && briefIds.length > 1 && (
            <Select
              aria-label="Brief"
              className="!w-52"
              value={briefId ?? ""}
              onChange={(e) => setBriefId(e.target.value ? Number(e.target.value) : null)}
            >
              <option value="">Tüm brief&apos;ler</option>
              {briefIds.map((id) => (
                <option key={id} value={id}>
                  {briefs[id] ?? `Brief #${id}`}
                </option>
              ))}
            </Select>
          )}
          {!hidePlanFilter && planIds.length > 1 && (
            <Select
              aria-label="Storyboard"
              className="!w-64"
              value={planId ?? ""}
              onChange={(e) => setPlanId(e.target.value ? Number(e.target.value) : null)}
            >
              <option value="">Tüm storyboard&apos;lar</option>
              {planIds.map((id) => {
                const c = conceptText(planById.get(id));
                return (
                  <option key={id} value={id}>
                    Storyboard #{id}
                    {c ? ` · ${c}` : ""}
                  </option>
                );
              })}
            </Select>
          )}
          {formats.length > 1 && (
            <Select aria-label="Format" className="!w-36" value={format} onChange={(e) => setFormat(e.target.value)}>
              <option value="all">Tüm formatlar</option>
              {formats.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </Select>
          )}
        </div>
      </div>
      <ErrorBox message={tokenError} />
      {filtered.length === 0 ? (
        <EmptyState icon="search" title="Bu filtreyle video yok" className="py-8" />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4">
            {filtered.slice(0, shown).map((v) => (
              <VideoCard
                key={v.creative_id}
                v={v}
                plan={v.plan_id ? planById.get(v.plan_id) : undefined}
                brief={briefs ? briefs[v.brief_id] ?? `Brief #${v.brief_id}` : undefined}
                src={src(v.creative_id)}
              />
            ))}
          </div>
          <div className="flex items-center justify-between gap-3 text-xs text-slate-500">
            <span>
              {Math.min(shown, filtered.length)} / {filtered.length} video gösteriliyor
            </span>
            {shown < filtered.length && (
              <Button size="sm" variant="secondary" onClick={() => setShown((n) => n + pageSize)}>
                {Math.min(pageSize, filtered.length - shown)} video daha göster
              </Button>
            )}
          </div>
        </>
      )}
    </div>
  );
}

/** Compact strip for overviews: status chips that open the filtered list + the latest few previews. */
export function LatestVideos({
  creatives,
  plans = [],
  projectId,
  count = 4,
  onOpen,
}: {
  creatives: CreativeOut[];
  plans?: PlanSummary[];
  projectId: number;
  count?: number;
  /** Opens the full list, optionally filtered by status. */
  onOpen: (status?: string) => void;
}) {
  const { token } = useMediaToken(projectId);
  const videos = creatives.filter((c) => c.type === "video").sort((a, b) => b.creative_id - a.creative_id);
  const planById = new Map(plans.map((p) => [p.plan_id, p]));
  if (videos.length === 0)
    return (
      <EmptyState
        className="py-6"
        icon="clapper"
        title="Henüz video yok"
        description="Storyboard onaylanıp render edilince burada görünür."
      />
    );
  return (
    <div className="space-y-4">
      <VideoStatusChips videos={videos} value="" onChange={(s) => onOpen(s === "all" ? undefined : s)} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {videos.slice(0, count).map((v) => (
          <VideoCard
            key={v.creative_id}
            v={v}
            plan={v.plan_id ? planById.get(v.plan_id) : undefined}
            src={token ? planApi.creativeFileUrl(v.creative_id, token) : null}
          />
        ))}
      </div>
    </div>
  );
}
