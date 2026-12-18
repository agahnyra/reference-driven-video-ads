// Storyboard-scoped progress (plan page header). Unlike the brief stepper (components/flow.tsx), every step here
// describes THIS plan only: planning (DFD 4.0) → rule checks (T3.5) → audio plan → approval (UC10) →
// render (UC13) → review of this plan's own video. Pure: derived from GET /plans/{id} and GET /plans/{id}/audio.
// Which issue levels block approval and their labels come from selection.json issue_levels (lib/issueLevels.ts).

import { FALLBACK_LEVELS, adviceLabel, capitalize, levelLabel, splitIssues, type IssueLevels } from "./issueLevels.ts";

export type PlanStepKey = "planning" | "checks" | "audio" | "approve" | "render" | "review";
export type PlanStepState = "done" | "current" | "busy" | "blocked" | "upcoming" | "failed";

export interface PlanStepAction {
  label: string;
  /** in-page anchor ("#approve"), plan tab ("?tab=audio") or another page ("/creatives/12") */
  href: string;
}

export interface PlanStep {
  key: PlanStepKey;
  title: string;
  state: PlanStepState;
  detail: string;
  action?: PlanStepAction;
}

export interface PlanStepInput {
  plan_id: number;
  planning_status: string | null;
  status: string;
  issues: { level: string }[];
  render: { status: string; aspect_ratio?: string | null } | null;
  creatives: { creative_id: number; type: string; approval_status: string }[];
}

export interface PlanAudioInput {
  status: string | null;
}

/** States that ask for the user's attention; the first one is the "next step". */
const ACTIVE: PlanStepState[] = ["current", "busy", "failed"];

export function computePlanSteps(
  p: PlanStepInput,
  audio: PlanAudioInput | null,
  lv: IssueLevels = FALLBACK_LEVELS,
): { steps: PlanStep[]; next: PlanStep | null } {
  const planning = p.planning_status === "queued" || p.planning_status === "planning";
  const planFailed = p.planning_status === "failed";
  const ready = p.planning_status === "ready";
  const split = splitIssues(p.issues, lv);
  const errs = split.blocking.length;
  const warns = split.advice.length;
  const errWord = levelLabel(lv.blocking[0] ?? "error", lv);
  const adviceWord = adviceLabel(split.advice.map((i) => i.level), lv);
  const approved = p.status === "approved";
  const rendering = p.render?.status === "queued" || p.render?.status === "rendering";
  const videos = p.creatives.filter((c) => c.type !== "visual").sort((a, b) => b.creative_id - a.creative_id);
  const latest = videos[0] ?? null;
  const approvedVideo = videos.find((c) => c.approval_status === "approved") ?? null;
  const audioStatus = audio?.status ?? null;
  const audioBuilding = audioStatus === "queued" || audioStatus === "building";

  const steps: PlanStep[] = [
    {
      key: "planning",
      title: "Kurgu planı",
      state: planning ? "busy" : planFailed ? "failed" : ready ? "done" : "upcoming",
      detail: planning ? "Hazırlanıyor" : planFailed ? "Planlama başarısız" : ready ? "Hazır" : "Bekliyor",
    },
    {
      key: "checks",
      title: "Kontroller",
      state: !ready ? "blocked" : errs > 0 ? "current" : "done",
      detail: !ready
        ? "Plan hazır olunca"
        : errs > 0
          ? `${errs} ${errWord} onayı engelliyor`
          : warns > 0
            ? `${capitalize(errWord)} yok · ${warns} ${adviceWord}`
            : "Sorun yok",
      action: ready && errs > 0 ? { label: "Hataları düzelt", href: "#checks" } : undefined,
    },
    {
      key: "audio",
      title: "Ses planı",
      state: !ready
        ? "blocked"
        : audioBuilding
          ? "busy"
          : audioStatus === "ready"
            ? "done"
            : audioStatus === "failed"
              ? "failed"
              : approved || errs > 0
                ? "upcoming"
                : "current",
      detail: !ready
        ? "Plan hazır olunca"
        : audioBuilding
          ? "Seslendirme hazırlanıyor"
          : audioStatus === "ready"
            ? "Hazır"
            : audioStatus === "failed"
              ? "Ses planı başarısız"
              : "Seslendirme ve müzik henüz hazırlanmadı",
      action: ready ? { label: "Ses sekmesini aç", href: "?tab=audio" } : undefined,
    },
    {
      key: "approve",
      title: "Onay",
      // Audio comes before approval (voiceover on every creative); approval is still possible, so not blocked.
      state: approved ? "done" : !ready || errs > 0 ? "blocked" : audioStatus === "ready" ? "current" : "upcoming",
      detail: approved
        ? "Onaylandı"
        : !ready
          ? "Plan hazır olunca"
          : errs > 0
            ? "Önce hataları düzeltin"
            : audioStatus === "ready"
              ? "Storyboard'u onaylayın"
              : "Ses planından sonra",
      action: ready && !approved && errs === 0 ? { label: "Onaya git", href: "#approve" } : undefined,
    },
    {
      key: "render",
      title: "Render",
      state: rendering ? "busy" : latest ? "done" : p.render?.status === "failed" ? "failed" : approved ? "current" : "blocked",
      detail: rendering
        ? "Video render ediliyor"
        : latest
          ? `${videos.length > 1 ? `${videos.length} video · ` : ""}Video #${latest.creative_id} hazır`
          : p.render?.status === "failed"
            ? "Render başarısız"
            : approved
              ? "Format seçip render edin"
              : "Onaydan sonra",
      action: approved && !rendering ? { label: latest ? "Render seçenekleri" : "Render et", href: "#render" } : undefined,
    },
    {
      key: "review",
      title: "Video inceleme",
      state: approvedVideo ? "done" : latest ? "current" : "blocked",
      detail: approvedVideo
        ? `Video #${approvedVideo.creative_id} onaylandı`
        : latest
          ? `Video #${latest.creative_id} inceleme bekliyor`
          : "Render sonrası",
      action: approvedVideo
        ? { label: "Videoyu aç", href: `/creatives/${approvedVideo.creative_id}` }
        : latest
          ? { label: "Videoyu incele", href: `/creatives/${latest.creative_id}` }
          : undefined,
    },
  ];
  const next = steps.find((s) => ACTIVE.includes(s.state)) ?? null;
  return { steps, next };
}
