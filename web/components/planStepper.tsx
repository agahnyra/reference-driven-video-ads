"use client";

// Storyboard page header stepper: every step and the "next step" bar describe THIS plan (lib/planSteps.ts).
// The brief-level progress (components/flow.tsx) stays available as one secondary, clearly labelled line.

import Link from "next/link";
import { type BriefProgress } from "@/components/flow";
import { Icon } from "@/components/icons";
import { cx, LinkButton, Spinner } from "@/components/ui";
import { type IssueLevels } from "@/lib/issueLevels";
import { computePlanSteps, type PlanAudioInput, type PlanStep, type PlanStepInput, type PlanStepState } from "@/lib/planSteps";

const STATE_STYLE: Record<PlanStepState, { ring: string; text: string }> = {
  done: { ring: "bg-emerald-500 text-white", text: "text-slate-900" },
  current: { ring: "bg-indigo-600 text-white ring-4 ring-indigo-100", text: "text-slate-900" },
  busy: { ring: "bg-sky-500 text-white ring-4 ring-sky-100", text: "text-slate-900" },
  failed: { ring: "bg-rose-500 text-white ring-4 ring-rose-100", text: "text-slate-900" },
  blocked: { ring: "bg-white text-slate-400 ring-1 ring-slate-300", text: "text-slate-500" },
  upcoming: { ring: "bg-white text-slate-400 ring-1 ring-slate-300", text: "text-slate-500" },
};

/** "#approve" / "?tab=audio" are relative to this plan's page; other hrefs are absolute. */
function resolve(planId: number, href: string): string {
  return href.startsWith("#") || href.startsWith("?") ? `/plans/${planId}${href}` : href;
}

function Dot({ step, index }: { step: PlanStep; index: number }) {
  return (
    <span className={cx("flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold", STATE_STYLE[step.state].ring)}>
      {step.state === "done" ? (
        <Icon name="check" className="h-3.5 w-3.5" />
      ) : step.state === "busy" ? (
        <Spinner className="h-3.5 w-3.5" />
      ) : step.state === "failed" ? (
        <Icon name="alert" className="h-3.5 w-3.5" />
      ) : (
        index + 1
      )}
    </span>
  );
}

export function PlanStepper({
  plan,
  audio,
  levels,
  briefProgress,
  briefId,
}: {
  plan: PlanStepInput;
  audio: PlanAudioInput | null;
  levels?: IssueLevels;
  briefProgress?: BriefProgress | null;
  briefId: number;
}) {
  const { steps, next } = computePlanSteps(plan, audio, levels);
  const briefNext = briefProgress?.current ?? null;
  return (
    <div className="mb-6 rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
      <div className="px-5 pt-4 text-xs font-medium uppercase tracking-wide text-slate-400">Bu storyboard&apos;un adımları</div>
      <ol className="grid grid-cols-3 gap-2 px-5 pb-4 pt-3 md:grid-cols-6">
        {steps.map((s, i) => {
          const body = (
            <div className="flex min-w-0 flex-col items-center text-center">
              <div className="relative flex w-full items-center justify-center">
                {i > 0 && (
                  <span
                    className={cx(
                      "absolute right-1/2 top-1/2 mr-4 hidden h-0.5 w-[calc(100%-2rem)] -translate-y-1/2 md:block",
                      steps[i - 1].state === "done" ? "bg-emerald-400" : "bg-slate-200",
                    )}
                    aria-hidden="true"
                  />
                )}
                <Dot step={s} index={i} />
              </div>
              <div className={cx("mt-2 text-sm font-medium", STATE_STYLE[s.state].text, next?.key === s.key && "text-indigo-700")}>{s.title}</div>
              <div className={cx("mt-0.5 line-clamp-2 text-xs", s.key === "checks" && s.state === "current" ? "font-medium text-rose-700" : "text-slate-500")}>
                {s.detail}
              </div>
            </div>
          );
          return (
            <li key={s.key} className="min-w-0">
              {s.action && s.state !== "blocked" ? (
                <Link href={resolve(plan.plan_id, s.action.href)} className="block rounded-lg py-1 transition hover:bg-slate-50" title={s.action.label}>
                  {body}
                </Link>
              ) : (
                <div className="py-1">{body}</div>
              )}
            </li>
          );
        })}
      </ol>
      {next && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 bg-slate-50/70 px-5 py-3">
          <div className="flex items-center gap-2 text-sm">
            <span className="font-medium text-slate-500">Sıradaki adım:</span>
            <span className="font-semibold text-slate-900">{next.title}</span>
            <span className="text-slate-500">· {next.detail}</span>
          </div>
          {next.action && (
            <LinkButton href={resolve(plan.plan_id, next.action.href)} size="sm" iconRight="arrowRight">
              {next.action.label}
            </LinkButton>
          )}
        </div>
      )}
      {briefNext && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-b-xl border-t border-slate-100 px-5 py-2 text-xs text-slate-500">
          <span className="font-medium">Brief geneli (tüm storyboard&apos;lar):</span>
          <span>
            {briefNext.title} · {briefNext.detail}
          </span>
          <Link href={`/briefs/${briefId}`} className="ml-auto font-medium text-indigo-700 hover:underline">
            Brief sayfası →
          </Link>
        </div>
      )}
    </div>
  );
}
