"use client";

// Shared bits for the plan / storyboard / creative screens (UC06, UC07 core, UC10–UC13; DFD 4.0 / 5.0).

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type ReactNode } from "react";
import { fmtNum, fmtSec } from "@/components/media";
import { roleColor } from "@/components/references";
import { toolLabel } from "@/components/slotEdit";
import { useToast } from "@/components/toast";
import { useIssueLevels } from "@/components/useIssueLevels";
import {
  Badge,
  Button,
  Callout,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Select,
  StatusPill,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { errorMessage, type Brief } from "@/lib/api";
import { levelLabel } from "@/lib/issueLevels";
import { CHANNEL_LABEL, CLIP_ROLE_LABEL, EDIT_PROFILE_LABEL, GOAL_LABEL, PACING_LABEL, humanizeKey, label, statusMeta } from "@/lib/labels";
import {
  isPlanning,
  isRendering,
  planApi,
  type ChangeLogEntry,
  type PlanSummary,
  type PlanTiming,
  type RenderState,
  type PlanOptions,
  type CreativeOut,
} from "@/lib/planApi";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";
import { conceptText } from "@/components/videos";

export { roleColor };

export function PlanStatusBadge({ status }: { status: string }) {
  return <StatusPill status={status} />;
}

export function PlanningBadge({ status }: { status: string | null | undefined }) {
  if (!status) return <span className="text-xs text-slate-400">–</span>;
  return <StatusPill status={status} />;
}

export function RenderBadge({ render }: { render: RenderState | null | undefined }) {
  if (!render) return <span className="text-xs text-slate-400">Render yok</span>;
  return <StatusPill status={render.status} />;
}

/** "profile:<id>" → link to the approved reference profile; "channel:<name>" → channel default template. */
export function TemplateSource({ source }: { source: string | null | undefined }) {
  if (!source) return <span className="text-slate-400">–</span>;
  const [kind, value] = [source.slice(0, source.indexOf(":")), source.slice(source.indexOf(":") + 1)];
  if (kind === "profile") {
    return (
      <Link href={`/profiles/${value}`} className="text-indigo-700 hover:underline">
        Referans profili #{value}
      </Link>
    );
  }
  if (kind === "channel") return <span>Kanal şablonu ({label(CHANNEL_LABEL, value)})</span>;
  if (kind === "goal") {
    const [goal, pacing] = value.split("/");
    return (
      <span className="whitespace-nowrap" title={source}>
        {label(GOAL_LABEL, goal)}
        {pacing ? ` · ${PACING_LABEL[pacing] ?? pacing}` : ""}
      </span>
    );
  }
  return <span>{source}</span>;
}

/** Plan list counts: `errors` = blocking levels only (planning_routes._plan_summary), labels from selection.json issue_levels. */
export function IssueCounts({ errors, warnings }: { errors: number; warnings: number }) {
  const levels = useIssueLevels();
  if (errors === 0 && warnings === 0) return <Badge tone="success">Sorun yok</Badge>;
  return (
    <span className="inline-flex gap-1">
      {errors > 0 && (
        <Badge tone="danger">
          {errors} {levelLabel(levels.blocking[0] ?? "error", levels)}
        </Badge>
      )}
      {warnings > 0 && (
        <Badge tone="warning">
          {warnings} {levelLabel("warning", levels)}
        </Badge>
      )}
    </span>
  );
}

const SHORT_STATE: Record<string, string> = { pending: "bekliyor", approved: "onaylı", rejected: "reddedildi" };

/** Counts of a plan's videos by approval state, as small dots: "3 video · 2 bekliyor · 1 onaylı". */
function VideoStateSummary({ vids }: { vids: CreativeOut[] }) {
  const counts = new Map<string, number>();
  for (const v of vids) counts.set(v.approval_status, (counts.get(v.approval_status) ?? 0) + 1);
  const dot: Record<string, string> = { success: "bg-emerald-500", warning: "bg-amber-500", danger: "bg-rose-500" };
  return (
    <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-slate-500">
      {[...counts.entries()].map(([st, n]) => {
        const m = statusMeta(st);
        return (
          <span key={st} className="inline-flex items-center gap-1" title={m.label}>
            <span className={`h-1.5 w-1.5 rounded-full ${dot[m.tone] ?? "bg-slate-400"}`} />
            <span className="tabular-nums">{n}</span> {SHORT_STATE[st] ?? m.label.toLocaleLowerCase("tr")}
          </span>
        );
      })}
    </span>
  );
}

/** Storyboard list used on the brief page and the project Storyboards page. */
export function PlansTable({
  plans,
  showBrief = false,
  creatives = [],
  briefNames,
}: {
  plans: PlanSummary[];
  showBrief?: boolean;
  /** Videos of the shown briefs; the source of truth for "has a video" (plan.render only tracks the last job). */
  creatives?: CreativeOut[];
  briefNames?: Record<number, string>;
}) {
  if (plans.length === 0) {
    return (
      <EmptyState
        icon="layers"
        title="Henüz storyboard yok"
        description="Plan, brief ve referans profilinden kurgu iskeletini çıkarır; klipleri kod seçer, model gerekçe yazar."
      />
    );
  }
  return (
    <Table>
      <thead>
        <tr>
          <Th>Storyboard</Th>
          {showBrief && <Th>Brief</Th>}
          <Th>Durum</Th>
          <Th className="text-right">Süre</Th>
          <Th>Kontroller</Th>
          <Th>Videolar</Th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {[...plans]
          .sort((a, b) => b.plan_id - a.plan_id)
          .map((p) => {
            const vids = creatives
              .filter((c) => c.plan_id === p.plan_id && c.type === "video")
              .sort((a, b) => b.creative_id - a.creative_id);
            const rendering = isRendering(p.render);
            const concept = conceptText(p);
            return (
              <tr key={p.plan_id} className="hover:bg-slate-50/60">
                <Td className="min-w-[17rem]">
                  <Link href={`/plans/${p.plan_id}`} className="font-medium text-indigo-700 hover:underline">
                    Storyboard #{p.plan_id}
                  </Link>
                  <div className="text-xs text-slate-700">
                    {concept && <span>{concept} · </span>}
                    <TemplateSource source={p.template_source} />
                  </div>
                  <div className="text-xs text-slate-400">
                    {formatDate(p.created_at)} · {label(CHANNEL_LABEL, p.channel)}
                    {p.parent_plan_id ? ` · #${p.parent_plan_id} planından` : ""}
                  </div>
                </Td>
                {showBrief && (
                  <Td className="whitespace-nowrap">
                    <Link href={`/briefs/${p.brief_id}`} className="text-indigo-700 hover:underline">
                      {briefNames?.[p.brief_id] ?? `Brief #${p.brief_id}`}
                    </Link>
                  </Td>
                )}
                <Td>
                  {p.planning_status && p.planning_status !== "ready" ? (
                    <PlanningBadge status={p.planning_status} />
                  ) : (
                    <PlanStatusBadge status={p.status} />
                  )}
                  {p.planning_status === "failed" && p.error && (
                    <div className="mt-1 max-w-[12rem] truncate text-xs text-rose-700" title={p.error}>
                      {p.error}
                    </div>
                  )}
                </Td>
                <Td className="whitespace-nowrap text-right tabular-nums">{p.total_sec !== null ? `${fmtSec(p.total_sec, 1)} sn` : "–"}</Td>
                <Td>
                  <IssueCounts errors={p.errors} warnings={p.warnings} />
                </Td>
                <Td className="min-w-[11rem]">
                  {rendering && (
                    <div className="mb-1 flex items-center gap-2">
                      <RenderBadge render={p.render} />
                      {p.render?.aspect_ratio && <span className="text-xs text-slate-500">{p.render.aspect_ratio}</span>}
                    </div>
                  )}
                  {vids.length > 0 ? (
                    <div className="space-y-0.5">
                      <Link
                        href={`/briefs/${p.brief_id}?tab=videos&plan=${p.plan_id}`}
                        className="text-xs font-medium text-indigo-700 hover:underline"
                      >
                        {vids.length} video →
                      </Link>
                      <VideoStateSummary vids={vids} />
                    </div>
                  ) : !rendering ? (
                    p.render?.status === "failed" ? (
                      <RenderBadge render={p.render} />
                    ) : (
                      <span className="text-xs text-slate-400">Henüz video yok</span>
                    )
                  ) : null}
                </Td>
              </tr>
            );
          })}
      </tbody>
    </Table>
  );
}

function plansActive(ps: PlanSummary[]): boolean {
  return ps.some((p) => isPlanning(p.planning_status) || isRendering(p.render));
}

/** Plans of one brief + "create plan" (UC06). Polls while planning/rendering. */
export function BriefPlans({ brief, canEdit }: { brief: Brief; canEdit: boolean }) {
  const plans = usePoll<PlanSummary[]>(() => planApi.briefPlans(brief.brief_id), [brief.brief_id], plansActive);
  const creatives = useLoad<CreativeOut[]>(() => planApi.briefCreatives(brief.brief_id), [brief.brief_id]);
  const [open, setOpen] = useState(false);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-slate-500">
          Her storyboard bir kanal ve bir kurgu konsepti için kurulur. Onaylanan storyboard render edilir; videoları
          &quot;Videolar&quot; sütunundan ya da Videolar sekmesinden görürsünüz.
        </p>
        {canEdit && (
          <Button icon="plus" onClick={() => setOpen(true)}>
            Yeni storyboard
          </Button>
        )}
      </div>
      <ErrorBox message={plans.error} onRetry={() => void plans.reload()} />
      {plans.pollError && (
        <p className="text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor… ({plans.pollError})</p>
      )}
      {plans.data && <PlansTable plans={plans.data} creatives={creatives.data ?? []} />}
      <CreatePlanDialog brief={brief} open={open} onClose={() => setOpen(false)} />
    </div>
  );
}

/** UC06: pick the channel (and a goal-based template when the backend offers them). */
export function CreatePlanDialog({ brief, open, onClose }: { brief: Brief; open: boolean; onClose: () => void }) {
  const router = useRouter();
  const toast = useToast();
  const [channel, setChannel] = useState<string>(brief.channels[0] ?? "");
  const [pacing, setPacing] = useState<string>("");
  const [profile, setProfile] = useState<string>("");
  const opts = useLoad<PlanOptions | null>(() => (open ? planApi.planOptions(brief.brief_id) : Promise.resolve(null)), [brief.brief_id, open]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function create() {
    setBusy(true);
    setError(null);
    try {
      const p = await planApi.createPlan(brief.brief_id, channel || null, { pacing: pacing || null, edit_profile: profile || null });
      toast.info("Plan hazırlanıyor", "Kod klipleri seçiyor, model gerekçeleri yazıyor. Bu birkaç dakika sürebilir.");
      router.push(`/plans/${p.plan_id}`);
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Yeni kurgu planı"
      description="Plan, brief'in hedefine ve onaylı referans profiline göre kurulur. Klipleri kod seçer, model yalnızca en iyi adaylar arasından seçip gerekçe yazar."
      footer={
        <>
          <Button variant="secondary" onClick={onClose} disabled={busy}>
            Vazgeç
          </Button>
          <Button onClick={() => void create()} loading={busy} icon="sparkles">
            Planı oluştur
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <Field label="Kanal" hint="Kanal; süre sınırlarını, güvenli alanı ve varsayılan şablonu belirler.">
          <Select value={channel} onChange={(e) => setChannel(e.target.value)}>
            {brief.channels.map((c) => (
              <option key={c} value={c}>
                {label(CHANNEL_LABEL, c)}
              </option>
            ))}
          </Select>
        </Field>
        <PlanChoices opts={opts.data} error={opts.error} pacing={pacing} setPacing={setPacing} profile={profile} setProfile={setProfile} />
        <ErrorBox message={error} />
      </div>
    </Dialog>
  );
}


/** Goal template choices. Empty choice = the model picks among the same code-made options (concept stage). */
function PlanChoices({
  opts,
  error,
  pacing,
  setPacing,
  profile,
  setProfile,
}: {
  opts: PlanOptions | null;
  error: string | null;
  pacing: string;
  setPacing: (v: string) => void;
  profile: string;
  setProfile: (v: string) => void;
}) {
  if (error) return <ErrorBox message={error} />;
  if (!opts) return <p className="text-sm text-slate-500">Şablon seçenekleri yükleniyor…</p>;
  const locked = !!opts.profile_locked;
  return (
    <div className="space-y-4">
      <div className="rounded-lg bg-slate-50 px-3 py-2.5 ring-1 ring-slate-200">
        <div className="text-xs font-medium text-slate-500">
          Hedef yapısı ({opts.template_source.startsWith("goal:") ? "hedefe göre şablon" : opts.template_source})
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-1">
          {opts.structure.role_sequence.map((r, i) => (
            <span key={i} className={`rounded px-1.5 py-0.5 text-[11px] font-medium text-white ${roleColor(r)}`}>
              {label(CLIP_ROLE_LABEL, r)}
            </span>
          ))}
        </div>
        {opts.structure.arc && <p className="mt-1.5 text-xs text-slate-600">{opts.structure.arc}</p>}
      </div>

      <div>
        <div className="mb-1.5 text-sm font-medium text-slate-700">Tempo</div>
        {locked ? (
          <Callout tone="neutral">Tempo ve yapı onaylı referans profilinden gelir ({opts.profile_locked}); burada değiştirilemez.</Callout>
        ) : (
          <div className="grid gap-2 sm:grid-cols-2">
            <ChoiceTile selected={pacing === ""} onClick={() => setPacing("")} title="Model seçsin" body="Koddan gelen seçenekler arasından, gerekçesiyle." />
            {opts.pacing.map((p) => (
              <ChoiceTile
                key={p.id}
                selected={pacing === p.id}
                onClick={() => setPacing(p.id)}
                title={`${PACING_LABEL[p.id] ?? p.label ?? p.id}${p.default ? " · hedef varsayılanı" : ""}`}
                body={`${p.slots_preview.length} slot${p.mean_shot_sec ? ` · ort. çekim ${fmtNum(p.mean_shot_sec)} sn` : ""}`}
              >
                <div className="mt-1.5 flex h-2 overflow-hidden rounded-full">
                  {p.slots_preview.map((s, i) => (
                    <span key={i} className={`${roleColor(s.role)} border-r border-white last:border-r-0`} style={{ flexGrow: s.duration }} title={`${label(CLIP_ROLE_LABEL, s.role)} ${fmtSec(s.duration)} sn`} />
                  ))}
                </div>
              </ChoiceTile>
            ))}
          </div>
        )}
      </div>

      <Field label="Kurgu profili" hint="Efekt yoğunluğu ve geçiş tarzı (edit_tools.json). Boş: model seçer.">
        <Select value={profile} onChange={(e) => setProfile(e.target.value)}>
          <option value="">Model seçsin</option>
          {opts.edit_profiles.map((p) => (
            <option key={p.id} value={p.id}>
              {EDIT_PROFILE_LABEL[p.id] ?? p.label}
              {p.default ? " (hedef varsayılanı)" : ""}
            </option>
          ))}
        </Select>
      </Field>
    </div>
  );
}

function ChoiceTile({ selected, onClick, title, body, children }: { selected: boolean; onClick: () => void; title: string; body: string; children?: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      className={`rounded-lg p-2.5 text-left ring-1 transition ${selected ? "bg-indigo-50 ring-2 ring-indigo-600" : "bg-white ring-slate-200 hover:bg-slate-50"}`}
    >
      <div className="text-sm font-medium text-slate-900">{title}</div>
      <div className="text-xs text-slate-500">{body}</div>
      {children}
    </button>
  );
}

const TIMING_POINTS: [keyof PlanTiming, string][] = [
  ["plan_requested", "Plan istendi"],
  ["plan_created", "Plan oluşturuldu"],
  ["storyboard_opened", "Storyboard açıldı"],
  ["plan_approved", "Storyboard onaylandı"],
  ["render_started", "Render başladı"],
  ["render_finished", "Render bitti"],
  ["creative_approved", "Video onaylandı"],
];

function secondsBetween(a?: unknown, b?: unknown): number | null {
  if (typeof a !== "string" || typeof b !== "string") return null;
  const d = (new Date(b).getTime() - new Date(a).getTime()) / 1000;
  return Number.isFinite(d) ? d : null;
}

export function fmtDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "–";
  if (sec < 60) return `${fmtNum(sec, 1)} sn`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec - m * 60);
  if (m < 60) return `${m} dk ${s} sn`;
  const h = Math.floor(m / 60);
  return `${h} sa ${m - h * 60} dk`;
}

/** R10 timing: each timing point with the time since the previous one, plus the production measurement. */
export function TimingBlock({ timing }: { timing: PlanTiming | null | undefined }) {
  const t = timing ?? {};
  const prod = t.production;
  let prev: string | undefined;
  return (
    <div className="space-y-4 text-sm">
      <ol className="relative space-y-3 border-l border-slate-200 pl-4">
        {TIMING_POINTS.map(([k, lbl]) => {
          const v = typeof t[k] === "string" ? (t[k] as string) : undefined;
          const delta = v && prev ? secondsBetween(prev, v) : null;
          if (v) prev = v;
          return (
            <li key={k} className="relative">
              <span
                className={`absolute -left-[21px] top-1.5 h-2 w-2 rounded-full ring-2 ring-white ${
                  v ? "bg-indigo-500" : "bg-slate-300"
                }`}
              />
              <div className="flex items-baseline justify-between gap-2">
                <span className={v ? "text-slate-800" : "text-slate-400"}>{lbl}</span>
                {delta !== null && <span className="text-xs tabular-nums text-slate-500">+{fmtDuration(delta)}</span>}
              </div>
              {v && <div className="text-xs text-slate-500">{formatDate(v)}</div>}
            </li>
          );
        })}
      </ol>
      <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200">
        <div className="mb-2 text-xs font-medium text-slate-500" title="R10">
          Üretim süresi
        </div>
        {prod ? (
          <dl className="grid gap-3 sm:grid-cols-2">
            <div>
              <dt className="text-xs text-slate-500">Toplam (inceleme dahil)</dt>
              <dd className="text-lg font-semibold text-slate-900">{fmtDuration(prod.production_seconds)}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Storyboard incelemesi</dt>
              <dd className="text-lg font-semibold text-slate-900">
                {prod.storyboard_review_seconds === null ? "–" : fmtDuration(prod.storyboard_review_seconds)}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Kullanılan medyanın ilk yüklemesi</dt>
              <dd>{formatDate(prod.first_upload)}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Onaylı video</dt>
              <dd>{formatDate(prod.approved_video)}</dd>
            </div>
          </dl>
        ) : (
          <p className="text-xs text-slate-500">Son video onaylandığında ölçülür.</p>
        )}
      </div>
    </div>
  );
}

function showValue(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "string") return v;
  if (typeof v === "number") return fmtNum(v, 3);
  if (Array.isArray(v)) return v.map((x) => showValue(x)).join(" – ");
  return JSON.stringify(v);
}

const ACTION_LABEL: Record<string, string> = {
  approve: "Onay",
  reopen: "Yeniden açma",
  replace_clip: "Klip değişimi",
  trim: "Kırpma",
  set_in_out: "Giriş/çıkış",
  set_text: "Ekran metni",
  edit_text: "Ekran metni",
  edit_treatment: "Kurgu efekti",
  rationale_sync: "Gerekçe güncellemesi",
  audio_track: "Ses parçası",
  music_generated: "Müzik üretildi",
};

/** Readable summary of an edit_treatment before/after value (SLOT.edit): tools, transition and rationale. */
function EditValue({ v }: { v: Record<string, unknown> }) {
  const picks = Array.isArray(v.treatments) ? (v.treatments as { tool?: unknown }[]) : [];
  const tr = v.transition_out as { tool?: unknown } | null | undefined;
  const tools = picks.map((t) => toolLabel(String(t.tool)));
  if (tr?.tool) tools.push(`geçiş: ${toolLabel(String(tr.tool))}`);
  const rationale = typeof v.rationale === "string" ? v.rationale : null;
  return (
    <div className="max-w-[18rem]" title={JSON.stringify(v)}>
      <div className="text-slate-800">{tools.length ? tools.join(" · ") : "Efekt yok"}</div>
      {rationale && <div className="mt-0.5 line-clamp-2 text-slate-500">{rationale}</div>}
    </div>
  );
}

/** R6 plan change log; for clip replacements the before/after clip ids link to the clip trace. */
export function ChangeLogTable({
  entries,
  slotLabel,
}: {
  entries: ChangeLogEntry[];
  slotLabel?: (slotId: number) => string;
}) {
  if (entries.length === 0) return <p className="py-4 text-center text-sm text-slate-500">Henüz değişiklik yok.</p>;
  return (
    <Table>
      <thead>
        <tr>
          <Th>Zaman</Th>
          <Th>Kullanıcı</Th>
          <Th>İşlem</Th>
          <Th>Slot</Th>
          <Th>Önce</Th>
          <Th>Sonra</Th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {entries.map((e, i) => {
          const clip = e.action === "replace_clip";
          const text = e.action === "rationale_sync";
          const cell = (v: unknown): ReactNode =>
            e.action === "edit_treatment" && v && typeof v === "object" && !Array.isArray(v) ? (
              <EditValue v={v as Record<string, unknown>} />
            ) : text && typeof v === "string" ? (
              <span className="line-clamp-3 max-w-[18rem]" title={v}>
                {v}
              </span>
            ) : clip && typeof v === "number" ? (
              <Link href={`/clips/${v}`} className="text-indigo-700 hover:underline">
                Klip #{v}
              </Link>
            ) : (
              showValue(v)
            );
          return (
            <tr key={i}>
              <Td className="whitespace-nowrap text-xs text-slate-500">{formatDate(e.at)}</Td>
              <Td className="text-xs">{e.user_id ?? "–"}</Td>
              <Td>
                <Badge
                  tone={e.action === "approve" ? "success" : e.action === "reopen" ? "warning" : "neutral"}
                  title={e.action}
                >
                  {ACTION_LABEL[e.action] ?? humanizeKey(e.action)}
                </Badge>
              </Td>
              <Td className="text-xs">
                {e.slot_id !== undefined ? (slotLabel ? slotLabel(e.slot_id) : `#${e.slot_id}`) : "–"}
              </Td>
              <Td className="text-xs">{"before" in e ? cell(e.before) : "–"}</Td>
              <Td className="text-xs">
                {"after" in e ? cell(e.after) : "–"}
                {clip && typeof e.reason === "string" && e.reason && <div className="mt-0.5 text-slate-500">Neden: {e.reason}</div>}
              </Td>
            </tr>
          );
        })}
      </tbody>
    </Table>
  );
}
