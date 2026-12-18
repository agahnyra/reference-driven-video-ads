"use client";

// Brief progress stepper (UI redesign §3.2). The five steps follow DFD order: 1.0 brief → 2.0/3.0 media and analysis →
// 4.0 planning (storyboard, UC10) → 5.0 render (UC13) → final approval. Status is derived from existing endpoints only.

import Link from "next/link";
import { useCallback } from "react";
import { Icon, type IconName } from "@/components/icons";
import { Button, cx, LinkButton, Spinner } from "@/components/ui";
import { DEFAULT_LANGUAGE, mediaApi, type Brief, type Media } from "@/lib/api";
import { isPlanning, isRendering, planApi, type CreativeOut, type PlanSummary } from "@/lib/planApi";
import { usePoll } from "@/lib/useLoad";

export type StepKey = "brief" | "media" | "plan" | "render" | "approve";
export type StepState = "done" | "current" | "busy" | "blocked" | "upcoming" | "failed";

export interface FlowStep {
  key: StepKey;
  title: string;
  icon: IconName;
  state: StepState;
  /** short status line under the title */
  detail: string;
  /** the one next action for this step */
  action?: { label: string; href?: string };
}

export interface BriefProgressData {
  media: Media[];
  plans: PlanSummary[];
  creatives: CreativeOut[];
}

export interface BriefProgress {
  data: BriefProgressData | null;
  steps: FlowStep[];
  current: FlowStep | null;
  /** best plan to continue with (approved > ready draft > newest) */
  mainPlan: PlanSummary | null;
  error: string | null;
  pollError: string | null;
  reload: () => Promise<void>;
}

function pickMainPlan(plans: PlanSummary[], latestVideoPlan: number | null): PlanSummary | null {
  if (plans.length === 0) return null;
  const sorted = [...plans].sort((a, b) => b.plan_id - a.plan_id);
  return (
    sorted.find((p) => p.plan_id === latestVideoPlan) ??
    sorted.find((p) => p.render?.status === "done") ??
    sorted.find((p) => p.status === "approved") ??
    sorted.find((p) => p.planning_status === "ready") ??
    sorted[0]
  );
}

export function computeSteps(brief: Brief, d: BriefProgressData | null): { steps: FlowStep[]; mainPlan: PlanSummary | null } {
  const media = d?.media ?? [];
  const plans = d?.plans ?? [];
  const videos = (d?.creatives ?? []).filter((c) => c.type === "video").sort((a, b) => b.creative_id - a.creative_id);
  const latestVideo = videos[0] ?? null;
  const mainPlan = pickMainPlan(plans, latestVideo?.plan_id ?? null);
  const pid = brief.project_id;

  // 2 · media and analysis: at least one rights-cleared, analysed video/photo
  const usable = media.filter((m) => m.rights_cleared && m.processing_status === "ready" && m.type !== "logo");
  const processing = media.filter((m) => m.processing_status === "processing" || m.processing_status === "uploaded");
  const rightsPending = media.filter((m) => !m.rights_cleared);
  const mediaDone = usable.length > 0;
  const mediaBusy = !mediaDone && processing.length > 0;

  // 3 · plan and storyboard
  const approvedPlan = plans.find((p) => p.status === "approved");
  const planBusy = plans.some((p) => isPlanning(p.planning_status));
  const planFailed = !approvedPlan && plans.length > 0 && plans.every((p) => p.planning_status === "failed");

  // 4 · render
  // A video creative is the evidence of a render; plan.render only tracks the last render job of that plan.
  const renderedPlan = plans.find((p) => p.render?.status === "done");
  const rendered = latestVideo ?? renderedPlan;
  const renderBusy = plans.some((p) => isRendering(p.render));
  const renderFailed = !rendered && plans.some((p) => p.render?.status === "failed");

  // 5 · approval
  const approvedVideo = videos.find((c) => c.approval_status === "approved");
  const pendingVideo = videos.find((c) => c.approval_status === "pending") ?? videos[0];

  const steps: FlowStep[] = [
    {
      key: "brief",
      title: "Brief",
      icon: "file",
      state: "done",
      detail: `${brief.target_sec} sn · ${brief.channels.length} kanal · ${(brief.language ?? DEFAULT_LANGUAGE).toUpperCase()}`,
      action: { label: "Brief'i düzenle", href: `/briefs/${brief.brief_id}?tab=edit` },
    },
    {
      key: "media",
      title: "Medya ve analiz",
      icon: "upload",
      state: mediaDone ? "done" : mediaBusy ? "busy" : "current",
      detail: mediaDone
        ? `${usable.length} kullanılabilir medya${rightsPending.length ? ` · ${rightsPending.length} hak onayı bekliyor` : ""}`
        : mediaBusy
          ? `${processing.length} medya analiz ediliyor`
          : rightsPending.length
            ? `${rightsPending.length} medya hak onayı bekliyor`
            : "Henüz medya yok",
      action: { label: mediaDone ? "Medyayı yönet" : "Medya yükle", href: `/projects/${pid}/media` },
    },
    {
      key: "plan",
      title: "Plan ve storyboard",
      icon: "layers",
      state: approvedPlan ? "done" : planBusy ? "busy" : planFailed ? "failed" : mediaDone ? "current" : "blocked",
      detail: approvedPlan
        ? `Storyboard #${approvedPlan.plan_id} onaylandı`
        : planBusy
          ? "Kurgu planı hazırlanıyor"
          : planFailed
            ? "Planlama başarısız oldu"
            : mainPlan
              ? `Storyboard #${mainPlan.plan_id} onay bekliyor`
              : "Henüz plan yok",
      action: mainPlan
        ? { label: approvedPlan ? "Storyboard'u aç" : "Storyboard'u incele", href: `/plans/${(approvedPlan ?? mainPlan).plan_id}` }
        : { label: "Plan oluştur", href: `/briefs/${brief.brief_id}?tab=plans` },
    },
    {
      key: "render",
      title: "Render",
      icon: "clapper",
      state: rendered ? "done" : renderBusy ? "busy" : renderFailed ? "failed" : approvedPlan ? "current" : "blocked",
      detail: rendered
        ? latestVideo
          ? `${videos.length > 1 ? `${videos.length} video · son ` : ""}${latestVideo.aspect_ratio ?? "9:16"} hazır`
          : `${renderedPlan?.render?.aspect_ratio ?? "9:16"} video hazır`
        : renderBusy
          ? "Video render ediliyor"
          : renderFailed
            ? "Render başarısız oldu"
            : approvedPlan
              ? "Format ve stil seçip render edin"
              : "Önce storyboard onaylanmalı",
      action: approvedPlan ? { label: "Render seçenekleri", href: `/plans/${approvedPlan.plan_id}#render` } : undefined,
    },
    {
      key: "approve",
      title: "Onay",
      icon: "check",
      state: approvedVideo ? "done" : pendingVideo ? "current" : "blocked",
      detail: approvedVideo
        ? `Video #${approvedVideo.creative_id} onaylandı`
        : pendingVideo
          ? `Video #${pendingVideo.creative_id} inceleme bekliyor`
          : "Render sonrası",
      action: approvedVideo
        ? { label: "Videoyu aç", href: `/creatives/${approvedVideo.creative_id}` }
        : pendingVideo
          ? { label: "Videoyu incele", href: `/creatives/${pendingVideo.creative_id}` }
          : undefined,
    },
  ];
  return { steps, mainPlan };
}

function anyActive(d: BriefProgressData): boolean {
  return (
    d.media.some((m) => m.processing_status === "processing" || m.processing_status === "uploaded") ||
    d.plans.some((p) => isPlanning(p.planning_status) || isRendering(p.render))
  );
}

export function useBriefProgress(brief: Brief | null): BriefProgress {
  const briefId = brief?.brief_id ?? 0;
  const projectId = brief?.project_id ?? 0;
  const loader = useCallback(async (): Promise<BriefProgressData> => {
    const [media, plans, creatives] = await Promise.all([
      mediaApi.list(projectId),
      planApi.briefPlans(briefId),
      planApi.briefCreatives(briefId),
    ]);
    return { media, plans, creatives };
  }, [briefId, projectId]);
  const st = usePoll<BriefProgressData>(
    () => (briefId ? loader() : Promise.resolve({ media: [], plans: [], creatives: [] })),
    [briefId, projectId],
    anyActive,
    4000,
  );
  const { steps, mainPlan } = brief ? computeSteps(brief, st.data) : { steps: [], mainPlan: null };
  const current = steps.find((s) => s.state !== "done") ?? null;
  return { data: st.data, steps, current, mainPlan, error: st.error, pollError: st.pollError, reload: st.reload };
}

const STATE_STYLE: Record<StepState, { ring: string; text: string }> = {
  done: { ring: "bg-emerald-500 text-white", text: "text-slate-900" },
  current: { ring: "bg-indigo-600 text-white ring-4 ring-indigo-100", text: "text-slate-900" },
  busy: { ring: "bg-sky-500 text-white ring-4 ring-sky-100", text: "text-slate-900" },
  failed: { ring: "bg-rose-500 text-white ring-4 ring-rose-100", text: "text-slate-900" },
  blocked: { ring: "bg-white text-slate-400 ring-1 ring-slate-300", text: "text-slate-500" },
  upcoming: { ring: "bg-white text-slate-400 ring-1 ring-slate-300", text: "text-slate-500" },
};

function StepDot({ step, index }: { step: FlowStep; index: number }) {
  const s = STATE_STYLE[step.state];
  return (
    <span className={cx("flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-semibold", s.ring)}>
      {step.state === "done" ? (
        <Icon name="check" className="h-4 w-4" />
      ) : step.state === "busy" ? (
        <Spinner className="h-4 w-4" />
      ) : step.state === "failed" ? (
        <Icon name="alert" className="h-4 w-4" />
      ) : (
        index + 1
      )}
    </span>
  );
}

/**
 * Full stepper with the "next action" bar. `highlight` marks the step whose page is open
 * (e.g. "plan" on the storyboard page), so the user sees where they are and what comes next.
 */
export function BriefStepper({
  progress,
  highlight,
  compactAction = false,
}: {
  progress: BriefProgress;
  highlight?: StepKey;
  compactAction?: boolean;
}) {
  const { steps, current } = progress;
  if (steps.length === 0) return null;
  return (
    <div className="mb-6 rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
      <ol className="grid grid-cols-5 gap-2 px-5 pb-4 pt-5">
        {steps.map((s, i) => {
          const here = highlight === s.key;
          const body = (
            <div className="flex min-w-0 flex-col items-center text-center">
              <div className="relative flex w-full items-center justify-center">
                {i > 0 && (
                  <span
                    className={cx(
                      "absolute right-1/2 top-1/2 mr-5 h-0.5 w-[calc(100%-2.5rem)] -translate-y-1/2",
                      steps[i - 1].state === "done" ? "bg-emerald-400" : "bg-slate-200",
                    )}
                    aria-hidden="true"
                  />
                )}
                <StepDot step={s} index={i} />
              </div>
              <div className={cx("mt-2 text-sm font-medium", STATE_STYLE[s.state].text, here && "text-indigo-700")}>
                {s.title}
              </div>
              <div className="mt-0.5 line-clamp-2 text-xs text-slate-500">{s.detail}</div>
              {here && <div className="mt-1 h-0.5 w-8 rounded-full bg-indigo-600" aria-label="Bu sayfa" />}
            </div>
          );
          return (
            <li key={s.key} className="min-w-0">
              {s.action?.href && s.state !== "blocked" ? (
                <Link href={s.action.href} className="block rounded-lg py-1 transition hover:bg-slate-50" title={s.action.label}>
                  {body}
                </Link>
              ) : (
                <div className="py-1">{body}</div>
              )}
            </li>
          );
        })}
      </ol>
      {current && !compactAction && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-b-xl border-t border-slate-100 bg-slate-50/70 px-5 py-3">
          <div className="flex items-center gap-2 text-sm">
            <span className="font-medium text-slate-500">Sıradaki adım:</span>
            <span className="font-semibold text-slate-900">{current.title}</span>
            <span className="text-slate-500">· {current.detail}</span>
          </div>
          {current.action?.href && highlight !== current.key && (
            <LinkButton href={current.action.href} size="sm" iconRight="arrowRight">
              {current.action.label}
            </LinkButton>
          )}
        </div>
      )}
      {progress.pollError && (
        <div className="flex items-center justify-between gap-2 border-t border-amber-100 bg-amber-50 px-5 py-2 text-xs text-amber-800">
          Durum yenilenemedi, yeniden deneniyor… ({progress.pollError})
          <Button size="xs" variant="ghost" onClick={() => void progress.reload()}>
            Şimdi yenile
          </Button>
        </div>
      )}
    </div>
  );
}

/** Five small dots for lists (project overview, brief list). */
export function StepDots({ steps }: { steps: FlowStep[] }) {
  return (
    <span className="inline-flex items-center gap-1" aria-label="İlerleme">
      {steps.map((s) => (
        <span
          key={s.key}
          title={`${s.title}: ${s.detail}`}
          className={cx(
            "h-1.5 w-6 rounded-full",
            s.state === "done"
              ? "bg-emerald-500"
              : s.state === "busy"
                ? "animate-pulse bg-sky-500"
                : s.state === "failed"
                  ? "bg-rose-500"
                  : s.state === "current"
                    ? "bg-indigo-500"
                    : "bg-slate-200",
          )}
        />
      ))}
    </span>
  );
}
