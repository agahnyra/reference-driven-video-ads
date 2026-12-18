"use client";

// Plan rule issues for the user: a short Turkish line and concrete actions per issue (lib/issueGuide.ts), errors
// separated from warnings. The code's English message, rule key, source and ref stay behind "Kaynak / ayrıntı" (R8).

import Link from "next/link";
import { useState } from "react";
import { Icon } from "@/components/icons";
import { IssueMessage } from "@/components/issueText";
import { cx } from "@/components/ui";
import { guideIssue, type IssueAction, type IssueField } from "@/lib/issueGuide";
import { adviceLabel, capitalize, FALLBACK_LEVELS, isBlocking, isInfo, levelLabel, plural, splitIssues, type IssueLevels } from "@/lib/issueLevels";
import type { PlanIssue, PlanSlot } from "@/lib/planApi";

export const SLOT_FOCUS_EVENT = "plan-slot-focus";

export interface SlotFocusDetail {
  slotId: number;
  field: IssueField;
}

/** Scroll to a slot card and open / focus the field an issue action names (SlotCard listens). */
export function focusSlot(slotId: number, field: IssueField) {
  window.dispatchEvent(new CustomEvent<SlotFocusDetail>(SLOT_FOCUS_EVENT, { detail: { slotId, field } }));
}

function ActionButton({ action, slots, planId }: { action: IssueAction; slots: PlanSlot[]; planId: number }) {
  const cls =
    "inline-flex items-center gap-1 rounded-md bg-white px-2 py-1 text-xs font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200 hover:bg-indigo-50";
  if (action.field === "audio" || action.slot === null) {
    return (
      <Link href={`/plans/${planId}?tab=audio`} className={cls}>
        <Icon name="music" className="h-3 w-3" /> {action.label}
      </Link>
    );
  }
  const s = slots.find((x) => x.index === action.slot);
  if (!s) return null;
  return (
    <a
      href={`#slot-${s.slot_id}`}
      className={cls}
      onClick={(e) => {
        e.preventDefault();
        focusSlot(s.slot_id, action.field);
      }}
    >
      <Icon name={action.field === "clip" ? "film" : "edit"} className="h-3 w-3" /> {action.label}
    </a>
  );
}

/** Code message, rule key, source and ref, collapsed (R8 traceability). */
function SourceToggle({ issue }: { issue: PlanIssue }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-1.5">
      <button type="button" onClick={() => setOpen((v) => !v)} className="inline-flex items-center gap-1 text-[11px] font-medium opacity-70 hover:opacity-100">
        <Icon name={open ? "chevronDown" : "chevronRight"} className="h-3 w-3" /> Kaynak / ayrıntı
      </button>
      {open && (
        <div className="mt-1 space-y-1 rounded-md bg-white/70 px-2 py-1.5 text-[11px] leading-snug opacity-90">
          <div>{issue.message}</div>
          <div>
            <span className="font-mono">{issue.rule}</span>
            {issue.source ? ` · ${issue.source}` : ""}
          </div>
          {issue.ref && <div className="opacity-80">{issue.ref}</div>}
        </div>
      )}
    </div>
  );
}

export function IssueRow({
  issue,
  slots,
  planId,
  projectId,
  compact = false,
  levels = FALLBACK_LEVELS,
}: {
  issue: PlanIssue;
  slots: PlanSlot[];
  planId: number;
  projectId?: number;
  /** slot card: no slot chips, actions only for this slot's fields */
  compact?: boolean;
  /** selection.json issue_levels: which levels block approval, and their labels */
  levels?: IssueLevels;
}) {
  const err = isBlocking(issue.level, levels);
  const info = !err && isInfo(issue.level);
  const g = guideIssue(issue);
  const actions = g?.actions ?? [];
  return (
    <li
      className={cx(
        "rounded-lg px-3 py-2 ring-1 ring-inset",
        compact ? "text-xs" : "text-sm",
        err ? "bg-rose-50 text-rose-900 ring-rose-200" : info ? "bg-slate-50 text-slate-700 ring-slate-200" : "bg-amber-50 text-amber-900 ring-amber-200",
      )}
    >
      <div className="flex items-start gap-2">
        <Icon name={info ? "info" : "alert"} className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        <div className="min-w-0 flex-1">
          {compact && (
            <span className="mr-1.5 rounded bg-white/80 px-1 text-[10px] font-semibold uppercase tracking-wide">
              {levelLabel(issue.level, levels)}
            </span>
          )}
          {g ? (
            <>
              <div className={cx("font-medium", compact && "inline")}>{g.title}</div>
              {g.detail && <div className="mt-0.5 text-[0.92em] opacity-80">{g.detail}</div>}
            </>
          ) : (
            <IssueMessage rule={issue.rule} message={issue.message} projectId={projectId} />
          )}
          {actions.length > 0 && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {actions.map((a, k) => (
                <ActionButton key={k} action={a} slots={slots} planId={planId} />
              ))}
            </div>
          )}
          {!compact && actions.length === 0 && issue.slots.length > 0 && issue.slots.length < slots.length && (
            <div className="mt-1.5 flex flex-wrap gap-1 text-xs">
              {issue.slots.map((i) => {
                const s = slots.find((x) => x.index === i);
                return s ? (
                  <a key={i} href={`#slot-${s.slot_id}`} className="rounded bg-white/80 px-1.5 font-medium underline-offset-2 hover:underline">
                    Slot {i + 1}
                  </a>
                ) : null;
              })}
            </div>
          )}
          {g && <SourceToggle issue={issue} />}
          {!g && (
            <div className="mt-1 text-[11px] opacity-70">
              <span className="font-mono">{issue.rule}</span>
              {issue.source ? ` · ${issue.source}` : ""}
            </div>
          )}
        </div>
      </div>
    </li>
  );
}

/** Blocking issues, recommendations (advisory_retry, warning) and info, in visibly separate groups. Which levels block
 *  and what each level is called come from selection.json issue_levels. */
export function IssueGroups({
  issues,
  levels,
  slots,
  planId,
  projectId,
}: {
  issues: PlanIssue[];
  levels: IssueLevels;
  slots: PlanSlot[];
  planId: number;
  projectId: number;
}) {
  const { blocking, advice, info } = splitIssues(issues, levels);
  const [showAdvice, setShowAdvice] = useState(blocking.length === 0);
  const [showInfo, setShowInfo] = useState(false);
  const errWord = plural(levelLabel(levels.blocking[0] ?? "error", levels));
  const adviceWord = capitalize(plural(adviceLabel(advice.map((i) => i.level), levels)));
  const infoWord = capitalize(levelLabel("info", levels));
  const row = (i: PlanIssue, k: number) => <IssueRow key={k} issue={i} slots={slots} planId={planId} projectId={projectId} levels={levels} />;
  return (
    <div className="space-y-4">
      {blocking.length > 0 && (
        <section>
          <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-rose-700">
            <Icon name="alert" className="h-3.5 w-3.5" /> Onayı engelleyen {errWord} ({blocking.length})
          </h4>
          <ul className="space-y-2">{blocking.map(row)}</ul>
        </section>
      )}
      {advice.length > 0 && (
        <section>
          <button
            type="button"
            onClick={() => setShowAdvice((v) => !v)}
            className="mb-1.5 flex w-full items-center gap-1.5 text-left text-xs font-semibold uppercase tracking-wide text-amber-700"
          >
            <Icon name={showAdvice ? "chevronDown" : "chevronRight"} className="h-3.5 w-3.5" /> {adviceWord} ({advice.length})
            <span className="font-normal normal-case tracking-normal text-slate-500">· onayı engellemez</span>
          </button>
          {showAdvice && <ul className="max-h-96 space-y-2 overflow-y-auto pr-1">{advice.map(row)}</ul>}
        </section>
      )}
      {info.length > 0 && (
        <section>
          <button
            type="button"
            onClick={() => setShowInfo((v) => !v)}
            className="mb-1.5 flex w-full items-center gap-1.5 text-left text-xs font-semibold uppercase tracking-wide text-slate-500"
          >
            <Icon name={showInfo ? "chevronDown" : "chevronRight"} className="h-3.5 w-3.5" /> {infoWord} ({info.length})
          </button>
          {showInfo && <ul className="space-y-2">{info.map(row)}</ul>}
        </section>
      )}
    </div>
  );
}
