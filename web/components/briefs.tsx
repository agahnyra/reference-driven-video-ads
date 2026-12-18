"use client";

// Brief list with per-brief progress (UI redesign §3.2), used on the project overview and the brief list page.

import Link from "next/link";
import { StepDots, useBriefProgress } from "@/components/flow";
import { Icon } from "@/components/icons";
import { Badge, EmptyState, LinkButton, Skeleton } from "@/components/ui";
import { DEFAULT_LANGUAGE, type Brief } from "@/lib/api";
import { CHANNEL_LABEL, GOAL_LABEL, LANGUAGE_LABEL, label } from "@/lib/labels";
import { timeAgo } from "@/lib/useLoad";

function BriefRow({ brief }: { brief: Brief }) {
  const progress = useBriefProgress(brief);
  const next = progress.current;
  const doneCount = progress.steps.filter((s) => s.state === "done").length;
  const videoCount = (progress.data?.creatives ?? []).filter((c) => c.type === "video").length;
  return (
    <li className="flex flex-wrap items-center gap-x-6 gap-y-3 px-5 py-4 hover:bg-slate-50/60">
      <div className="min-w-0 flex-1 basis-72">
        <Link href={`/briefs/${brief.brief_id}`} className="group inline-flex items-center gap-2">
          <span className="text-sm font-semibold text-slate-900 group-hover:text-indigo-700">{brief.product_name}</span>
          <span className="text-xs text-slate-400">#{brief.brief_id}</span>
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
          <Badge tone="accent">{label(GOAL_LABEL, brief.goal)}</Badge>
          <span>{brief.target_sec} sn</span>
          <span aria-hidden="true">·</span>
          <span>{label(LANGUAGE_LABEL, brief.language ?? DEFAULT_LANGUAGE)}</span>
          <span aria-hidden="true">·</span>
          <span>{brief.channels.map((c) => label(CHANNEL_LABEL, c)).join(", ")}</span>
          <span aria-hidden="true">·</span>
          <span>{timeAgo(brief.created_at)}</span>
          {videoCount > 0 && (
            <>
              <span aria-hidden="true">·</span>
              <Link href={`/briefs/${brief.brief_id}?tab=videos`} className="text-indigo-700 hover:underline">
                {videoCount} video
              </Link>
            </>
          )}
        </div>
        {brief.purpose && (
          <p className="mt-1 line-clamp-1 max-w-xl text-xs text-slate-600" title={brief.purpose}>
            <span className="font-medium text-slate-500">Amaç:</span> {brief.purpose}
          </p>
        )}
      </div>
      <div className="w-56 shrink-0">
        {progress.data ? (
          <>
            <StepDots steps={progress.steps} />
            <div className="mt-1.5 text-xs text-slate-500">
              {next ? (
                <>
                  <span className="font-medium text-slate-700">{next.title}</span> · {next.detail}
                </>
              ) : (
                <span className="font-medium text-emerald-700">Tamamlandı · {doneCount}/5</span>
              )}
            </div>
          </>
        ) : (
          <Skeleton className="h-6 w-48" />
        )}
      </div>
      <div className="w-40 shrink-0 text-right">
        {next?.action?.href ? (
          <LinkButton href={next.action.href} size="sm" variant="secondary" iconRight="arrowRight">
            {next.action.label}
          </LinkButton>
        ) : (
          <LinkButton href={`/briefs/${brief.brief_id}`} size="sm" variant="ghost" iconRight="arrowRight">
            Aç
          </LinkButton>
        )}
      </div>
    </li>
  );
}

export function BriefList({
  briefs,
  projectId,
  canEdit,
  limit,
}: {
  briefs: Brief[];
  projectId: number;
  canEdit: boolean;
  limit?: number;
}) {
  if (briefs.length === 0) {
    return (
      <EmptyState
        icon="file"
        title="Henüz brief yok"
        description="Brief; ürün, hedef, kanal ve süreyi tanımlar. Plan ve videolar brief'ten üretilir."
        action={
          canEdit && (
            <LinkButton href={`/projects/${projectId}/briefs/new`} icon="plus">
              Yeni brief
            </LinkButton>
          )
        }
      />
    );
  }
  const sorted = [...briefs].sort((a, b) => b.brief_id - a.brief_id);
  const shown = limit ? sorted.slice(0, limit) : sorted;
  return (
    <>
      <ul className="divide-y divide-slate-100">
        {shown.map((b) => (
          <BriefRow key={b.brief_id} brief={b} />
        ))}
      </ul>
      {limit && sorted.length > limit && (
        <Link
          href={`/projects/${projectId}/briefs`}
          className="flex items-center justify-center gap-1 border-t border-slate-100 py-3 text-sm font-medium text-indigo-700 hover:bg-slate-50"
        >
          Tüm brief&apos;ler ({sorted.length}) <Icon name="arrowRight" className="h-4 w-4" />
        </Link>
      )}
    </>
  );
}
