"use client";

// Storyboard (UC10 approve, UC11 replace clip, UC12 edit on-screen text / trim), audio plan core (UC07),
// render (UC13). DFD 4.0 / 5.0. Every slot shows its rationale, role score and the rule issues that concern it;
// every change is stored as FEEDBACK + change log (R6). Layout: UI redesign §3.3 (slots left, control panel right)
// and §8.3 (tabs in usage order: Storyboard · Audio · Videos · Log; ?tab= deep links).

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState, type FormEvent } from "react";
import { AudioLane, AudioPlanPanel } from "@/components/audioPlan";
import { PlanMusicCard } from "@/components/musicChoice";
import { useBriefProgress } from "@/components/flow";
import { IssueGroups, IssueRow, SLOT_FOCUS_EVENT, type SlotFocusDetail } from "@/components/planIssues";
import { PlanStepper } from "@/components/planStepper";
import { guideIssue } from "@/lib/issueGuide";
import { adviceLabel, isBlocking, isInfo, levelLabel, readIssueLevels, splitIssues, type IssueLevels } from "@/lib/issueLevels";
import { Icon } from "@/components/icons";
import { fmtNum, fmtSec, humanize, useMediaToken } from "@/components/media";
import { ChangeLogTable, TemplateSource, TimingBlock, roleColor } from "@/components/plans";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  Checkbox,
  DescriptionList,
  Disclosure,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  Segmented,
  Select,
  Spinner,
  StatusPill,
  Table,
  Tabs,
  Td,
  Textarea,
  Th,
  cx,
} from "@/components/ui";
import { api, errorMessage, mediaApi, type Brief, type SettingsDocument } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import {
  AUDIO_MODE_LABEL,
  CHANNEL_LABEL,
  CLIP_ROLE_LABEL,
  EDIT_PROFILE_LABEL,
  GOAL_LABEL,
  LIBRARY_STATUS_LABEL,
  LOOK_LABEL,
  label,
} from "@/lib/labels";
import {
  audioApi,
  isAudioBuilding,
  isPlanning,
  isRendering,
  planApi,
  renderFormats,
  type ClipCard,
  type EditOptions,
  type FeedbackRow,
  type PlanAudio,
  type PlanDetail,
  type PlanIssue,
  type PlanSlot,
  type SlotPatch,
  type TemplateSlotSpec,
} from "@/lib/planApi";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";
import { ConceptCard } from "@/components/concept";
import { BriefPurposeSummary, hasBriefPurpose } from "@/components/projectInfo";
import { SlotEditSection } from "@/components/slotEdit";
import { MusicSourcePanel } from "@/components/musicSource";
import { VideoList } from "@/components/videos";

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "string") return v;
  if (typeof v === "number") return fmtNum(v, 3);
  if (typeof v === "boolean") return v ? "evet" : "hayır";
  return JSON.stringify(v);
}

const FORMAT_HINT: Record<string, string> = { "9:16": "Reels / Stories", "4:5": "Akış", "16:9": "Yatay" };

type PlanTab = "storyboard" | "audio" | "videos" | "log";
const PLAN_TABS: PlanTab[] = ["storyboard", "audio", "videos", "log"];

export default function StoryboardPage() {
  return (
    <Suspense fallback={<Loading />}>
      <Storyboard />
    </Suspense>
  );
}

function Storyboard() {
  const params = useParams<{ id: string }>();
  const planId = Number(params.id);
  const search = useSearchParams();
  const router = useRouter();
  const tabParam = search.get("tab") as PlanTab | null;
  const tab: PlanTab = tabParam && PLAN_TABS.includes(tabParam) ? tabParam : "storyboard";
  const setTab = (t: string) => router.replace(`/plans/${planId}${t === "storyboard" ? "" : `?tab=${t}`}`, { scroll: false });
  const { canEdit } = useAuth();
  const toast = useToast();

  const plan = usePoll<PlanDetail>(
    () => planApi.get(planId),
    [planId],
    (d) => isPlanning(d.planning_status) || isRendering(d.render),
  );
  const feedback = useLoad<FeedbackRow[]>(() => planApi.feedback(planId), [planId]);
  const p = plan.data;
  const setPlan = plan.setData;
  const brief = useLoad<Brief | null>(() => (p ? api.getBrief(p.brief_id) : Promise.resolve(null)), [p?.brief_id]);
  const project = useProjectScope(p?.project_id);
  const progress = useBriefProgress(brief.data ?? null);
  // Plan-check tolerance comes from the settings file (no magic number in the UI; Report §3.1.2).
  const selection = useLoad<SettingsDocument>(() => api.getSettings("selection"), []);
  const { token, error: tokenError } = useMediaToken(p?.project_id);
  // Audio plan; loaded once the storyboard exists (GET creates the AUDIO_PLAN row if missing).
  const planReady = p?.planning_status === "ready";
  const audio = useLoad<PlanAudio | null>(() => (planReady ? audioApi.get(planId) : Promise.resolve(null)), [planId, planReady]);
  const audioSettings = useLoad<SettingsDocument>(() => api.getSettings("audio"), []);
  // Edit decisions: code-filtered catalog tools per slot (edit_tools.json).
  const editOptions = useLoad<EditOptions | null>(
    () => (planReady ? planApi.editOptions(planId).catch(() => null) : Promise.resolve(null)),
    [planId, planReady],
  );

  const setAudio = audio.setData;
  const audioBuilding = isAudioBuilding(audio.data?.status);
  const wasAudioBuilding = useRef(false);
  useEffect(() => {
    if (!audioBuilding) return;
    const timer = window.setInterval(() => {
      audioApi
        .get(planId)
        .then(setAudio)
        .catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [audioBuilding, planId, setAudio]);
  useEffect(() => {
    if (audioBuilding) wasAudioBuilding.current = true;
    else if (wasAudioBuilding.current) {
      wasAudioBuilding.current = false;
      void plan.reload();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioBuilding]);

  // Toast when a render finishes while the page is open.
  const wasRendering = useRef(false);
  useEffect(() => {
    if (!p) return;
    if (isRendering(p.render)) wasRendering.current = true;
    else if (wasRendering.current) {
      wasRendering.current = false;
      if (p.render?.status === "done") toast.success("Video hazır", "Render tamamlandı; videoyu inceleyip onaylayabilirsiniz.");
      if (p.render?.status === "failed") toast.error("Render başarısız", p.render.error ?? undefined);
      void progress.reload();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p]);

  async function refreshAll() {
    await Promise.all([plan.reload(), feedback.reload(), audio.reload(), progress.reload()]);
  }

  async function patchSlot(slotId: number, body: SlotPatch) {
    const updated = await planApi.patchSlot(slotId, body);
    setPlan(updated);
    void feedback.reload();
  }

  if (plan.loading && !p) return <Loading />;
  if (plan.error || !p) return <ErrorBox message={plan.error ?? "Plan bulunamadı."} onRetry={() => void plan.reload()} />;

  const editable = canEdit && p.status === "draft" && p.planning_status === "ready";
  const allSlots = p.sequences.flatMap((s) => s.slots);
  const slotLabel = (slotId: number) => {
    const s = allSlots.find((x) => x.slot_id === slotId);
    return s ? `Slot ${s.index + 1}` : `#${slotId}`;
  };
  const planChecks = (selection.data?.items?.plan_checks ?? null) as
    | { value: { total_tolerance?: number }; source: string; ref: string }
    | null;
  const tol = planChecks?.value?.total_tolerance;
  const total = p.total_sec ?? allSlots.reduce((a, s) => a + s.length, 0);
  const withinTotal = tol === undefined ? null : Math.abs(total - p.target_sec) <= tol * p.target_sec + 1e-6;
  // selection.json issue_levels (v1.80): only the blocking levels stop approval; the rest are recommendations / info.
  const levels = readIssueLevels(selection.data);
  const split = splitIssues(p.issues, levels);
  const errs = split.blocking;
  const warns = [...split.advice, ...split.info];
  const b = brief.data;
  const planVideos = (progress.data?.creatives ?? p.creatives).filter((c) => c.plan_id === p.plan_id && c.type !== "visual");

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${p.project_id}`, href: `/projects/${p.project_id}` },
          { label: b?.product_name ?? `Brief #${p.brief_id}`, href: `/briefs/${p.brief_id}` },
          { label: `Storyboard #${p.plan_id}` },
        ]}
        title={`Storyboard #${p.plan_id}`}
        meta={
          <>
            {p.planning_status !== "ready" ? <StatusPill status={p.planning_status} /> : <StatusPill status={p.status} />}
            <Badge tone="accent">{label(GOAL_LABEL, p.goal)}</Badge>
            <Badge>{label(CHANNEL_LABEL, p.channel)}</Badge>
            <Badge tone={withinTotal === false ? "danger" : "neutral"} title={planChecks ? `${planChecks.ref} · ${planChecks.source}` : undefined}>
              {fmtSec(total, 1)} / {fmtNum(p.target_sec)} sn
              {withinTotal !== null && tol !== undefined && ` (±%${Math.round(tol * 100)})`}
            </Badge>
            <span className="text-xs text-slate-500">
              Şablon: <TemplateSource source={p.template_source} />
            </span>
          </>
        }
      />

      <PlanStepper plan={p} audio={audio.data ?? null} levels={levels} briefProgress={b ? progress : null} briefId={p.brief_id} />

      {isPlanning(p.planning_status) && (
        <Callout tone="info" className="mb-6" title="Kurgu planı hazırlanıyor">
          Kod şablonu ve aday listelerini kuruyor, model en iyi adaylar arasından seçip gerekçe yazıyor, ardından kod
          T3.5 kurallarını denetliyor. Sayfa kendini yeniliyor.
        </Callout>
      )}
      {p.planning_status === "failed" && <ErrorBox message={`Planlama başarısız: ${p.error ?? "bilinmeyen hata"}`} />}
      {plan.pollError && (
        <Callout tone="warning" className="mb-4">
          Durum yenilenemedi, yeniden deneniyor…
        </Callout>
      )}
      <ErrorBox message={tokenError} />

      {planReady && (
        <Tabs
          active={tab}
          onSelect={setTab}
          items={[
            { key: "storyboard", label: "Storyboard", icon: "layers", count: allSlots.length || null },
            { key: "audio", label: "Ses", icon: "music" },
            { key: "videos", label: "Videolar", icon: "clapper", count: planVideos.length },
            { key: "log", label: "Kayıt", icon: "list", count: p.change_log.length || null },
          ]}
        />
      )}

      {(tab === "storyboard" || !planReady) && (
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        {/* ------------------------------------------------------------- left: story, timeline, slots */}
        <div className="min-w-0 space-y-6">
          {b && hasBriefPurpose(b) && (
            <Disclosure
              title={
                <span className="inline-flex items-center gap-2 text-sm">
                  <Icon name="target" className="h-4 w-4 text-slate-400" />
                  Brief amacı
                  <span className="font-normal text-slate-500">· amaç, hedef kitle, kaçınılacaklar</span>
                </span>
              }
            >
              <BriefPurposeSummary brief={b} compact />
              <Link href={`/briefs/${b.brief_id}?tab=edit`} className="mt-2 inline-block text-xs text-indigo-700 hover:underline">
                Brief&apos;i düzenle
              </Link>
            </Disclosure>
          )}

          {p.story && (
            <Card bodyClassName="py-3.5">
              <div className="flex gap-3">
                <Icon name="sparkles" className="mt-0.5 h-4 w-4 shrink-0 text-indigo-500" />
                <div>
                  <div className="text-xs font-medium text-slate-500">Hikâye (model)</div>
                  <p className="mt-0.5 text-sm text-slate-800">{p.story}</p>
                  {p.template?.notes && p.template.notes.length > 0 && (
                    <ul className="mt-2 list-disc pl-5 text-xs text-slate-500">
                      {p.template.notes.map((n, i) => (
                        <li key={i}>{n}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            </Card>
          )}

          {(p.concept || p.edit?.video || (p.dropped_edits?.length ?? 0) > 0) && <ConceptCard plan={p} />}

          {allSlots.length > 0 && (
            <Card title="Zaman çizelgesi" description="Bir slota tıklayın, kartına gidin. Kırmızı çerçeve kural hatasıdır.">
              <div className="flex h-12 w-full overflow-hidden rounded-lg ring-1 ring-slate-200">
                {allSlots.map((s) => {
                  const role = p.sequences.find((q) => q.slots.includes(s))?.role ?? "";
                  const hasErr = s.issues.some((i) => isBlocking(i.level, levels));
                  return (
                    <a
                      key={s.slot_id}
                      href={`#slot-${s.slot_id}`}
                      title={`Slot ${s.index + 1} · ${label(CLIP_ROLE_LABEL, role)} · ${fmtSec(s.length)} sn`}
                      className={cx(
                        "flex flex-col items-center justify-center border-r border-white/70 text-[11px] font-semibold text-white last:border-r-0 hover:brightness-110",
                        roleColor(role),
                        hasErr && "ring-2 ring-inset ring-rose-600",
                      )}
                      style={{ width: `${(s.length / Math.max(total, 1e-6)) * 100}%` }}
                    >
                      {s.index + 1}
                      <span className="font-normal opacity-80">{fmtSec(s.length, 1)}</span>
                    </a>
                  );
                })}
              </div>
              <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
                {p.sequences.map((q) => (
                  <span key={q.sequence_id} className="inline-flex items-center gap-1.5">
                    <span className={`inline-block h-2.5 w-2.5 rounded-full ${roleColor(q.role)}`} />
                    {q.order_index + 1}. {label(CLIP_ROLE_LABEL, q.role)}
                  </span>
                ))}
                <span className="ml-auto tabular-nums text-slate-400">0 – {fmtSec(total, 1)} sn</span>
              </div>
              {audio.data && <AudioLane items={audio.data.items} total={total} />}
            </Card>
          )}

          {p.sequences.map((q) => (
            <section key={q.sequence_id}>
              <div className="mb-3 flex items-baseline gap-2">
                <span className={`inline-block h-3 w-3 rounded-full ${roleColor(q.role)}`} />
                <h2 className="text-base font-semibold text-slate-900">
                  {q.order_index + 1}. {label(CLIP_ROLE_LABEL, q.role)}
                </h2>
                {q.purpose && <p className="text-sm text-slate-500">· {q.purpose}</p>}
              </div>
              <div className="space-y-4">
                {q.slots.map((s) => (
                  <SlotCard
                    key={s.slot_id}
                    slot={s}
                    role={q.role}
                    spec={p.template?.slots?.[s.index] ?? null}
                    token={token}
                    editable={editable}
                    onPatch={(body) => patchSlot(s.slot_id, body)}
                    editOptions={editOptions.data ?? null}
                    isLast={s.index === allSlots.length - 1}
                    planId={p.plan_id}
                    levels={levels}
                  />
                ))}
              </div>
            </section>
          ))}
          {p.planning_status === "ready" && allSlots.length === 0 && (
            <Card>
              <EmptyState icon="layers" title="Bu planda slot yok" />
            </Card>
          )}
        </div>

        {/* ------------------------------------------------------------- right: control panel */}
        {p.planning_status === "ready" && (
          <aside className="space-y-6 xl:sticky xl:top-6 xl:self-start">
            <ControlPanel
              plan={p}
              canEdit={canEdit}
              errs={errs}
              warns={warns}
              levels={levels}
              slots={allSlots}
              onChanged={refreshAll}
              reloadPlan={() => plan.reload()}
              editOptions={editOptions.data ?? null}
            />
          </aside>
        )}
      </div>
      )}

      {/* ------------------------------------------------------------- audio (UC07) */}
      {planReady && tab === "audio" && (
          <div className="space-y-8">
            <section>
              <div className="mb-3">
                <h3 className="text-sm font-semibold text-slate-900">A. Videonun ana sesi</h3>
                <p className="text-xs text-slate-500">Çekirdek sistem (UC07): orijinal ses ya da tüm ses yerine kendi parçanız, ses yüksekliği hedefi.</p>
              </div>
              <div className="max-w-2xl">
                <AudioCard plan={p} canEdit={canEdit} onSaved={() => void refreshAll()} />
              </div>
            </section>
            <section>
              <div className="mb-3 flex flex-wrap items-baseline gap-2">
                <h3 className="text-sm font-semibold text-slate-900">B. Müzik ve seslendirme</h3>
                <span className="text-[11px] text-slate-400">Uzantı (rapor kapsamı dışı · F5/F5b)</span>
              </div>
              <div className="space-y-6">
                <PlanMusicCard plan={p} canEdit={canEdit} onSettled={refreshAll} />
                <AudioPlanPanel
                  plan={p}
                  audio={audio.data}
                  audioError={audio.error}
                  settings={audioSettings.data}
                  token={token}
                  canEdit={canEdit}
                  onChanged={refreshAll}
                />
                {(audio.data?.source_audio ?? p.audio_plan?.source_audio) === "user" ? (
                  <Callout tone="neutral" title="Müzik kaynağı kapalı">
                    Videonun ana sesi olarak kendi parçanız seçili; bu parça zaten müzik olduğu için ayrıca müzik yatağı eklenmez.
                  </Callout>
                ) : (
                  <MusicSourcePanel plan={p} audio={audio.data} token={token} canEdit={canEdit} onChanged={refreshAll} />
                )}
              </div>
            </section>
          </div>
      )}

      {/* ------------------------------------------------------------- videos of this storyboard (UC13) */}
      {planReady && tab === "videos" && (
        <VideoList
          creatives={planVideos}
          plans={progress.data?.plans ?? []}
          projectId={p.project_id}
          hidePlanFilter
          emptyHint="Storyboard onaylanıp render edilince bu storyboard'un videoları burada görünür."
        />
      )}

      {/* ------------------------------------------------------------- log: R6 change log + feedback, R10 timing, R8 model */}
      {planReady && tab === "log" && (
        <div className="space-y-6">
          <Card title="Değişiklik kaydı (R6)" icon="list" description="Storyboard üzerinde yapılan her değişiklik." bodyClassName="p-0">
            <ChangeLogTable entries={p.change_log} slotLabel={slotLabel} />
          </Card>
          <Card
            title="Geri bildirim (R6)"
            icon="edit"
            description="Modelin önerdiği klip ile kullanıcının seçtiği klip (FEEDBACK). Onayda değişmeyen slotlar kabul edilmiş öneri olarak kaydedilir."
          >
            <ErrorBox message={feedback.error} />
            {feedback.loading && !feedback.data ? <Loading /> : <FeedbackTable rows={feedback.data ?? []} slotLabel={slotLabel} />}
          </Card>
          <Card title="Üretim süresi (R10)" icon="clock" className="max-w-3xl">
            <TimingBlock timing={p.timing} />
          </Card>
          <ModelPanel plan={p} />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Control panel: approve (UC10) → render options (format, text style, end card) → render (UC13) → videos

function ControlPanel({
  plan: p,
  canEdit,
  errs,
  warns,
  levels,
  slots,
  onChanged,
  reloadPlan,
  editOptions,
}: {
  plan: PlanDetail;
  canEdit: boolean;
  errs: PlanIssue[];
  warns: PlanIssue[];
  levels: IssueLevels;
  slots: PlanSlot[];
  onChanged: () => Promise<void>;
  reloadPlan: () => Promise<void>;
  editOptions: EditOptions | null;
}) {
  const toast = useToast();
  const [busy, setBusy] = useState<string | null>(null);
  // C3 output formats (render.json -> formats); 9:16 is the default (output.aspect_ratio).
  const renderSettings = useLoad<SettingsDocument>(() => api.getSettings("render"), []);
  const { formats: renderRatios, defaultRatio } = renderFormats(renderSettings.data);
  const [ratio, setRatio] = useState<string | null>(null);
  const aspectRatio = ratio ?? defaultRatio;
  // Optional text style / end-card variant for one render (empty = brand kit or goal default)
  const styleOptions = useLoad(() => api.getBrandKit(p.project_id), [p.project_id]);
  const [renderTextStyle, setRenderTextStyle] = useState("");
  const [renderEndCard, setRenderEndCard] = useState("");
  // Edit profile / colour look for one render. Allowed values from edit-options
  // (profiles incl. classic; looks = the `look` tool's `name` enum); labels from the brand-kit options when present.
  const [renderProfile, setRenderProfile] = useState("");
  const [renderLook, setRenderLook] = useState("");
  const profileIds = editOptions?.profiles ?? [];
  const lookSpec = editOptions?.tools?.look?.params?.name;
  const lookIds = lookSpec && lookSpec.type === "enum" ? lookSpec.values.map(String) : [];
  const rendering = isRendering(p.render);

  async function run(key: string, fn: () => Promise<void>) {
    setBusy(key);
    try {
      await fn();
    } catch (e) {
      toast.error("İşlem başarısız", errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  const approve = () =>
    run("approve", async () => {
      try {
        await planApi.approve(p.plan_id);
        toast.success("Storyboard onaylandı", "Değişmeyen slotlar kabul edilmiş öneri olarak kaydedildi. Şimdi render seçeneklerini belirleyin.");
      } finally {
        await onChanged();
      }
    });

  const render = () =>
    run("render", async () => {
      await planApi.render(p.plan_id, aspectRatio, {
        ...(renderTextStyle ? { text_style: renderTextStyle } : {}),
        ...(renderEndCard ? { end_card_variant: renderEndCard } : {}),
        ...(renderProfile ? { edit_profile: renderProfile } : {}),
        ...(renderLook ? { look: renderLook } : {}),
      });
      toast.info("Render sıraya alındı", `${aspectRatio} · birkaç dakika sürebilir.`);
      await reloadPlan();
    });

  const reopen = () =>
    run("reopen", async () => {
      await planApi.reopen(p.plan_id);
      await onChanged();
      toast.info("Storyboard değişiklik için yeniden açıldı");
    });

  const issues = [...errs, ...warns];
  const errWord = levelLabel(levels.blocking[0] ?? "error", levels);
  const advice = warns.filter((i) => !isInfo(i.level));
  const infos = warns.length - advice.length;

  return (
    <>
      {/* Checks */}
      <Card
        id="checks"
        className="scroll-mt-6"
        title="Kural kontrolleri"
        description="T3.5 kuralları; her kural kaynağına bağlıdır. Kaynak ve kod mesajı her satırın ayrıntısında."
        actions={
          errs.length === 0 && warns.length === 0 ? (
            <Badge tone="success">Sorun yok</Badge>
          ) : (
            <span className="flex gap-1">
              {errs.length > 0 && (
                <Badge tone="danger">
                  {errs.length} {errWord}
                </Badge>
              )}
              {advice.length > 0 && (
                <Badge tone="warning">
                  {advice.length} {adviceLabel(advice.map((i) => i.level), levels)}
                </Badge>
              )}
              {infos > 0 && (
                <Badge>
                  {infos} {levelLabel("info", levels)}
                </Badge>
              )}
            </span>
          )
        }
      >
        {issues.length === 0 ? (
          <p className="flex items-center gap-2 text-sm text-emerald-700">
            <Icon name="check" className="h-4 w-4" /> Tüm kontroller geçti.
          </p>
        ) : (
          <IssueGroups issues={issues} levels={levels} slots={slots} planId={p.plan_id} projectId={p.project_id} />
        )}
      </Card>

      {/* Step 3: approve */}
      {p.status === "draft" && (
        <Card title="Storyboard onayı" icon="check" id="approve" className="scroll-mt-6">
          <p className="mb-4 text-sm text-slate-600">
            Klipleri, kırpmaları ve ekran metinlerini kontrol edin. Onaydan sonra render seçenekleri açılır.
          </p>
          {canEdit ? (
            <>
              {errs.length > 0 && (
                <div className="mb-3 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-900 ring-1 ring-inset ring-rose-200">
                  <div className="font-semibold">
                    {errs.length} {errWord} onayı engelliyor
                  </div>
                  <ul className="mt-1 space-y-0.5 text-xs">
                    {errs.map((i, k) => (
                      <li key={k}>
                        <a href="#checks" className="underline underline-offset-2 hover:no-underline">
                          {guideIssue(i)?.title ?? i.message}
                        </a>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <Button
                className="w-full"
                size="lg"
                icon="check"
                loading={busy === "approve"}
                disabled={busy !== null || errs.length > 0}
                onClick={() => void approve()}
              >
                Storyboard&apos;u onayla
              </Button>
            </>
          ) : (
            <p className="text-xs text-slate-500">Salt okunur görünüm.</p>
          )}
        </Card>
      )}

      {/* Step 4: render options */}
      {p.status === "approved" && (
        <Card title="Render seçenekleri" icon="clapper" id="render">
          {canEdit ? (
            <div className="space-y-4">
              <div>
                <div className="mb-1.5 text-sm font-medium text-slate-700">Format</div>
                <div className="grid grid-cols-3 gap-2">
                  {renderRatios.map((r) => (
                    <FormatTile key={r} ratio={r} selected={aspectRatio === r} disabled={busy !== null || rendering} onClick={() => setRatio(r)} />
                  ))}
                </div>
              </div>
              {styleOptions.data && (
                <>
                  <Field label="Metin stili" hint="Boş: marka kitindeki stil.">
                    <Select
                      value={renderTextStyle}
                      onChange={(e) => setRenderTextStyle(e.target.value)}
                      disabled={busy !== null || rendering}
                    >
                      <option value="">Marka kiti</option>
                      {styleOptions.data.options.text_styles.map((t) => (
                        <option key={t.name} value={t.name}>
                          {t.label || t.name}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="End card" hint="Boş: marka kitindeki end card.">
                    <Select value={renderEndCard} onChange={(e) => setRenderEndCard(e.target.value)} disabled={busy !== null || rendering}>
                      <option value="">Marka kiti</option>
                      {styleOptions.data.options.end_card.variants.map((v) => (
                        <option key={v.name} value={v.name}>
                          {v.label || v.name}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  {profileIds.length > 0 && (
                    <Field label="Kurgu stili" hint="Boş: plan kararı / marka kiti. classic: önceki kurgu (önce/sonra karşılaştırması).">
                      <Select value={renderProfile} onChange={(e) => setRenderProfile(e.target.value)} disabled={busy !== null || rendering}>
                        <option value="">Plan kararı</option>
                        {profileIds.map((id) => (
                          <option key={id} value={id}>
                            {EDIT_PROFILE_LABEL[id] ?? styleOptions.data?.options.edit_profiles?.find((x) => x.name === id)?.label ?? id}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  )}
                  {lookIds.length > 0 && (
                    <Field label="Renk görünümü" hint="Boş: plan kararı / marka kiti. Tüm videoya tek görünüm.">
                      <Select value={renderLook} onChange={(e) => setRenderLook(e.target.value)} disabled={busy !== null || rendering}>
                        <option value="">Plan kararı</option>
                        {lookIds.map((id) => (
                          <option key={id} value={id}>
                            {LOOK_LABEL[id] ?? styleOptions.data?.options.looks?.find((x) => x.name === id)?.label ?? id}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  )}
                  <Link href={`/projects/${p.project_id}/brand`} className="inline-flex items-center gap-1 text-xs font-medium text-indigo-700 hover:underline">
                    Stilleri marka kitinde önizle <Icon name="external" className="h-3 w-3" />
                  </Link>
                </>
              )}
              <Button className="w-full" size="lg" icon="play" loading={busy === "render" || rendering} disabled={busy !== null} onClick={() => void render()}>
                {rendering ? "Render ediliyor…" : p.render?.status === "done" ? "Yeniden render et" : "Videoyu render et"}
              </Button>
              <Button className="w-full" variant="ghost" size="sm" icon="edit" disabled={busy !== null || rendering} onClick={() => void reopen()}>
                Storyboard&apos;u değişiklik için aç
              </Button>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Salt okunur görünüm.</p>
          )}
          {p.render?.status === "failed" && (
            <div className="mt-4">
              <ErrorBox message={`Render başarısız: ${p.render.error ?? "bilinmeyen hata"}`} />
            </div>
          )}
        </Card>
      )}

      {/* Step 5: videos */}
      {(p.creatives.length > 0 || rendering) && (
        <Card title="Bu planın videoları" icon="film" bodyClassName="p-0">
          <ul className="divide-y divide-slate-100">
            {rendering && (
              <li className="flex items-center gap-2 px-5 py-3 text-sm text-sky-700">
                <Spinner /> {p.render?.aspect_ratio ?? ""} render ediliyor…
              </li>
            )}
            {[...p.creatives]
              .sort((a, c) => c.creative_id - a.creative_id)
              .slice(0, 3)
              .map((c, i) => (
                <li key={c.creative_id}>
                  <Link href={`/creatives/${c.creative_id}`} className="flex items-center justify-between gap-2 px-5 py-3 text-sm hover:bg-slate-50">
                    <span className="flex items-center gap-2">
                      <Icon name="play" className="h-3.5 w-3.5 text-slate-400" />
                      <span className="font-medium text-slate-900">Video #{c.creative_id}</span>
                      <span className="text-xs text-slate-500">{c.aspect_ratio ?? "–"}</span>
                      {i === 0 && <Badge tone="accent">Son</Badge>}
                    </span>
                    <StatusPill status={c.approval_status} />
                  </Link>
                </li>
              ))}
          </ul>
          {p.creatives.length > 3 && (
            <Link
              href={`/plans/${p.plan_id}?tab=videos`}
              className="block border-t border-slate-100 px-5 py-2.5 text-xs font-medium text-indigo-700 hover:bg-slate-50"
            >
              Tüm videolar ({p.creatives.length}) →
            </Link>
          )}
        </Card>
      )}
    </>
  );
}

function FormatTile({ ratio, selected, disabled, onClick }: { ratio: string; selected: boolean; disabled?: boolean; onClick: () => void }) {
  const [w, h] = ratio.split(":").map(Number);
  const box = w && h ? (w > h ? { width: 30, height: (30 * h) / w } : { width: (26 * w) / h, height: 26 }) : { width: 20, height: 26 };
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={selected}
      className={cx(
        "flex flex-col items-center gap-1.5 rounded-lg px-2 py-2.5 transition disabled:cursor-not-allowed disabled:opacity-60",
        selected ? "bg-indigo-50 ring-2 ring-indigo-600" : "bg-white ring-1 ring-slate-300 hover:bg-slate-50",
      )}
    >
      <span className="flex h-8 items-center">
        <span className={cx("rounded-sm border-2", selected ? "border-indigo-600" : "border-slate-400")} style={box} />
      </span>
      <span className="text-sm font-semibold text-slate-900">{ratio}</span>
      <span className="text-[11px] text-slate-500">{FORMAT_HINT[ratio] ?? ""}</span>
    </button>
  );
}

// ---------------------------------------------------------------------------------------------------------------

function TagChips({ tags }: { tags: ClipCard["tags"] }) {
  const keys = ["scale", "camera", "direction", "product_part", "setting"];
  const t = tags ?? {};
  return (
    <div className="flex flex-wrap gap-1">
      {keys
        .filter((k) => t[k] !== undefined && t[k] !== null && t[k] !== "")
        .map((k) => (
          <span key={k} className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600">
            {humanize(k)}: {show(t[k])}
          </span>
        ))}
    </div>
  );
}

function Thumb({ clipId, token, className = "" }: { clipId: number; token: string | null; className?: string }) {
  const [failed, setFailed] = useState(false);
  if (!token || failed) {
    return <div className={`flex items-center justify-center bg-slate-200 text-xs text-slate-500 ${className}`}>Klip #{clipId}</div>;
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={mediaApi.thumbUrl(clipId, token)} alt={`Klip ${clipId}`} onError={() => setFailed(true)} className={`bg-slate-900 object-contain ${className}`} />
  );
}

/** Proxy video limited to the slot's in–out range (media fragment + JS stop at the out point). */
function SlotPreview({ mediaId, inPoint, outPoint, token }: { mediaId: number; inPoint: number; outPoint: number; token: string }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState(false);
  if (error) return <p className="text-xs text-slate-500">Önizleme videosu yok.</p>;
  return (
    <video
      ref={ref}
      src={`${mediaApi.fileUrl(mediaId, token, "proxy")}#t=${inPoint.toFixed(3)},${outPoint.toFixed(3)}`}
      controls
      autoPlay
      muted
      preload="metadata"
      className="aspect-video w-full rounded-lg bg-black"
      onError={() => setError(true)}
      onLoadedMetadata={(e) => {
        e.currentTarget.currentTime = inPoint;
      }}
      onPlay={(e) => {
        const v = e.currentTarget;
        if (v.currentTime < inPoint - 0.05 || v.currentTime >= outPoint - 0.05) v.currentTime = inPoint;
      }}
      onTimeUpdate={(e) => {
        const v = e.currentTarget;
        if (v.currentTime >= outPoint) {
          v.pause();
          v.currentTime = outPoint;
        }
      }}
    />
  );
}

function SlotCard({
  slot: s,
  role,
  spec,
  token,
  editable,
  onPatch,
  editOptions,
  isLast,
  planId,
  levels,
}: {
  slot: PlanSlot;
  role: string;
  spec: TemplateSlotSpec | null;
  token: string | null;
  editable: boolean;
  onPatch: (body: SlotPatch) => Promise<void>;
  editOptions: EditOptions | null;
  isLast: boolean;
  planId: number;
  levels: IssueLevels;
}) {
  const toast = useToast();
  const [flash, setFlash] = useState(false);
  const [text, setText] = useState(s.on_screen_text ?? "");
  const [inPoint, setInPoint] = useState(String(s.in_point));
  const [preview, setPreview] = useState(false);
  const [showAlts, setShowAlts] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [reason, setReason] = useState("");

  useEffect(() => setText(s.on_screen_text ?? ""), [s.on_screen_text]);
  useEffect(() => setInPoint(String(s.in_point)), [s.in_point]);
  useEffect(() => setPreview(false), [s.clip?.clip_id, s.in_point, s.out_point]);

  // Issue actions ("Slot 2: ekran metnini düzenle") scroll here and open / focus the named field.
  useEffect(() => {
    let timer: number | undefined;
    const onFocus = (e: Event) => {
      const d = (e as CustomEvent<SlotFocusDetail>).detail;
      if (d?.slotId !== s.slot_id) return;
      if (d.field === "clip") setShowAlts(true);
      const target = document.getElementById(`slot-${s.slot_id}-${d.field}`) ?? document.getElementById(`slot-${s.slot_id}`);
      target?.scrollIntoView({ behavior: "smooth", block: "center" });
      if (target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement) {
        target.focus({ preventScroll: true });
      }
      setFlash(true);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setFlash(false), 1800);
    };
    window.addEventListener(SLOT_FOCUS_EVENT, onFocus);
    return () => {
      window.removeEventListener(SLOT_FOCUS_EVENT, onFocus);
      window.clearTimeout(timer);
    };
  }, [s.slot_id]);

  async function save(key: string, body: SlotPatch, ok: string) {
    setBusy(key);
    try {
      await onPatch(body);
      if (key.startsWith("clip")) {
        setShowAlts(false);
        setReason("");
      }
      toast.success(ok, `Slot ${s.index + 1}`);
    } catch (e) {
      toast.error("Kaydedilemedi", errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  const c = s.clip;
  const hasErr = s.issues.some((i) => isBlocking(i.level, levels));
  const hasWarn = s.issues.some((i) => !isBlocking(i.level, levels) && !isInfo(i.level));
  const inMin = c?.start_time ?? 0;
  const inMax = c ? Math.max(c.start_time, c.end_time - s.length) : 0;
  const inVal = Number(inPoint);
  const inValid = inPoint.trim() !== "" && Number.isFinite(inVal) && inVal >= inMin - 1e-6 && inVal <= inMax + 1e-6;
  const isSuggested = c && s.suggested_clip_id === c.clip_id;
  const alts = s.alternatives.filter((a): a is ClipCard => a !== null);

  return (
    <div
      id={`slot-${s.slot_id}`}
      className={cx(
        "scroll-mt-6 overflow-hidden rounded-xl bg-white shadow-sm ring-1 transition-shadow",
        hasErr ? "ring-rose-300" : hasWarn ? "ring-amber-300" : "ring-slate-200",
        flash && "ring-4 ring-indigo-400",
      )}
    >
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-100 px-4 py-2.5">
        <span className={`flex h-6 w-6 items-center justify-center rounded-md text-xs font-semibold text-white ${roleColor(role)}`}>{s.index + 1}</span>
        <span className="text-sm font-semibold text-slate-900">{label(CLIP_ROLE_LABEL, role)}</span>
        <span className="text-xs tabular-nums text-slate-500">
          {fmtSec(s.in_point, 2)} → {fmtSec(s.out_point, 2)} sn · {fmtSec(s.length, 2)} sn
        </span>
        {c &&
          (isSuggested ? (
            <Badge tone="accent">Model önerisi</Badge>
          ) : (
            <Badge tone="warning">Kullanıcı değiştirdi</Badge>
          ))}
        {c && c.library_status !== "included" && (
          <Badge tone="danger" title="Klip bu plandan sonra kütüphaneden çıktı (ör. yeniden analiz); izlenebilirlik için planda kalır.">
            {label(LIBRARY_STATUS_LABEL, c.library_status)}
          </Badge>
        )}
        {c && (
          <Link
            href={`/clips/${c.clip_id}`}
            className="ml-auto inline-flex items-center gap-1 text-xs text-slate-500 hover:text-indigo-700"
            title="Puan izini aç (T3.3 / T3.4)"
          >
            Rol puanı <span className="text-sm font-semibold text-slate-900">{fmtNum(c.role_score)}</span>
            <Icon name="chevronRight" className="h-3 w-3" />
          </Link>
        )}
      </div>

      {s.issues.length > 0 && (
        <ul className="space-y-1.5 px-4 pt-3">
          {[...s.issues]
            .sort((a, b) => Number(isBlocking(b.level, levels)) - Number(isBlocking(a.level, levels)))
            .map((i, k) => (
              <IssueRow key={k} issue={i} slots={[s]} planId={planId} levels={levels} compact />
            ))}
        </ul>
      )}

      <div className="grid gap-4 p-4 md:grid-cols-[260px_minmax(0,1fr)]">
        {/* media */}
        <div>
          {c ? (
            preview && token ? (
              <SlotPreview mediaId={c.media_id} inPoint={s.in_point} outPoint={s.out_point} token={token} />
            ) : (
              <button type="button" onClick={() => setPreview(true)} className="group relative block w-full overflow-hidden rounded-lg" title="Slotu oynat (giriş → çıkış)" disabled={!token}>
                <Thumb clipId={c.clip_id} token={token} className="aspect-video w-full" />
                <span className="absolute inset-0 flex items-center justify-center bg-black/10 transition group-hover:bg-black/30">
                  <span className="flex h-10 w-10 items-center justify-center rounded-full bg-white/90 text-slate-900 shadow">
                    <Icon name="play" className="h-4 w-4" />
                  </span>
                </span>
              </button>
            )
          ) : (
            <div className="flex aspect-video items-center justify-center rounded-lg bg-slate-100 text-xs text-slate-500">Klip yok</div>
          )}
          {c && (
            <div className="mt-2 space-y-1.5">
              <div className="truncate text-xs text-slate-500" title={c.source_file ?? ""}>
                <Link href={`/clips/${c.clip_id}`} className="font-medium text-indigo-700 hover:underline">
                  Klip #{c.clip_id}
                </Link>{" "}
                · {c.source_file ?? `Medya #${c.media_id}`}
              </div>
              <TagChips tags={c.tags} />
            </div>
          )}
        </div>

        {/* rationale, text, trim */}
        <div className="min-w-0 space-y-4">
          <div className="rounded-lg bg-slate-50 px-3 py-2.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <Icon name="sparkles" className="h-3.5 w-3.5 text-indigo-500" /> Neden bu klip?{" "}
              {s.rationale?.startsWith("User replaced clip") ? "(kullanıcı değişimi + model gerekçesi)" : "(model gerekçesi)"}
            </div>
            <p className="mt-1 text-sm text-slate-800">{s.rationale || "–"}</p>
            {c?.description && <p className="mt-1 text-xs text-slate-500">Klip: {c.description}</p>}
          </div>

          <div>
            <div className="mb-1 text-xs font-medium text-slate-500">Ekran metni</div>
            {editable ? (
              <div className="flex gap-2">
                <Textarea
                  id={`slot-${s.slot_id}-text`}
                  rows={2}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  className="min-h-[2.5rem] flex-1 py-1.5"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  className="self-end"
                  loading={busy === "text"}
                  disabled={busy !== null || text.trim() === (s.on_screen_text ?? "")}
                  onClick={() => void save("text", { on_screen_text: text }, "Ekran metni kaydedildi")}
                >
                  Kaydet
                </Button>
              </div>
            ) : (
              <p className="text-sm text-slate-800">{s.on_screen_text || <span className="text-slate-400">Yok</span>}</p>
            )}
            {editable && <div className="mt-1 text-[11px] text-slate-400">{text.length} karakter</div>}
          </div>

          {editable && c && (
            <div className="flex flex-wrap items-end gap-2">
              <Field label="Kırp: giriş noktası (sn)" className="w-44" hint={`${fmtSec(inMin)}–${fmtSec(inMax)} sn, süre korunur`}>
                <Input
                  id={`slot-${s.slot_id}-trim`}
                  type="number"
                  step={0.05}
                  min={inMin}
                  max={inMax}
                  value={inPoint}
                  onChange={(e) => setInPoint(e.target.value)}
                  className="py-1.5"
                />
              </Field>
              <Button
                size="sm"
                variant="secondary"
                className="mb-6"
                loading={busy === "trim"}
                disabled={busy !== null || !inValid || Math.abs(inVal - s.in_point) < 1e-6}
                onClick={() => void save("trim", { in_point: inVal }, "Kırpma kaydedildi")}
              >
                Kırp
              </Button>
              {spec && (
                <span className="mb-6 text-xs text-slate-400">
                  Şablon {fmtSec(spec.duration, 1)} sn ({fmtSec(spec.min_sec, 1)}–{fmtSec(spec.max_sec, 1)})
                </span>
              )}
            </div>
          )}

          {(editOptions?.catalog_version || s.edit) && (
            <div id={`slot-${s.slot_id}-edit`} className="scroll-mt-24">
            <SlotEditSection
              edit={s.edit}
              clipId={c?.clip_id ?? null}
              slotOptions={editOptions?.slots.find((o) => o.slot_id === s.slot_id)}
              options={editOptions}
              editable={editable}
              isLast={isLast}
              onSave={async (edit, ok) => {
                try {
                  await onPatch({ edit });
                  toast.success(ok, `Slot ${s.index + 1}`);
                } catch (e) {
                  toast.error("Kaydedilemedi", errorMessage(e));
                  throw e;
                }
              }}
            />
            </div>
          )}

          <div id={`slot-${s.slot_id}-clip`} className="flex scroll-mt-24 flex-wrap items-center gap-2">
            <Button size="sm" variant="secondary" icon={showAlts ? "chevronDown" : "film"} onClick={() => setShowAlts((v) => !v)}>
              {showAlts ? "Adayları gizle" : editable ? `Klibi değiştir · ${alts.length} aday` : `Adaylar (${alts.length})`}
            </Button>
            {editable && (
              <span className="text-xs text-slate-400" title="planning-storyboard / video-aesthetics">
                Geçiş, kadraj ve hız ayarları yakında
              </span>
            )}
          </div>
        </div>
      </div>

      {showAlts && (
        <div className="border-t border-slate-100 bg-slate-50/60 p-4">
          {alts.length === 0 && <p className="text-sm text-slate-500">Bu slot için kayıtlı aday yok.</p>}
          {editable && alts.length > 1 && (
            <Field label="Değişim nedeni (isteğe bağlı)" hint="Değişiklik kaydına ve slot gerekçesine yazılır (UC11, R6)." className="mb-3 max-w-xl">
              <Input
                value={reason}
                maxLength={300}
                placeholder="ör. ürün daha net görünüyor"
                onChange={(e) => setReason(e.target.value)}
                className="py-1.5"
              />
            </Field>
          )}
          <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
            {alts.map((a) => {
              const current = c?.clip_id === a.clip_id;
              const suggested = s.suggested_clip_id === a.clip_id;
              return (
                <div key={a.clip_id} className={cx("rounded-lg bg-white p-2.5 text-xs ring-1", current ? "ring-2 ring-indigo-500" : "ring-slate-200")}>
                  <Thumb clipId={a.clip_id} token={token} className="aspect-video w-full rounded-md" />
                  <div className="mt-2 flex flex-wrap items-center gap-1">
                    <Link href={`/clips/${a.clip_id}`} className="font-medium text-indigo-700 hover:underline">
                      Klip #{a.clip_id}
                    </Link>
                    <span className="text-slate-500">
                      rol puanı <strong className="text-slate-900">{fmtNum(a.role_score)}</strong>
                    </span>
                    {suggested && <Badge tone="accent">Öneri</Badge>}
                    {current && <Badge tone="success">Seçili</Badge>}
                  </div>
                  <div className="mt-0.5 truncate text-slate-500" title={a.source_file ?? ""}>
                    {a.source_file ?? `Medya #${a.media_id}`} · {fmtSec(a.start_time, 1)}–{fmtSec(a.end_time, 1)} sn
                  </div>
                  {a.description && <p className="mt-1 line-clamp-2 text-slate-600">{a.description}</p>}
                  {editable && !current && (
                    <Button
                      size="xs"
                      className="mt-2 w-full"
                      loading={busy === `clip-${a.clip_id}`}
                      disabled={busy !== null}
                      onClick={() =>
                        void save(
                          `clip-${a.clip_id}`,
                          { clip_id: a.clip_id, ...(reason.trim() ? { reason: reason.trim() } : {}) },
                          "Klip değiştirildi",
                        )
                      }
                    >
                      Bu klibi kullan
                    </Button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function AudioCard({ plan, canEdit, onSaved }: { plan: PlanDetail; canEdit: boolean; onSaved: () => void }) {
  const toast = useToast();
  const a = plan.audio_plan;
  const [source, setSource] = useState<"original" | "user">(a?.source_audio && a.source_audio !== "original" ? "user" : "original");
  const [lufs, setLufs] = useState<string>(a?.lufs_target !== null && a?.lufs_target !== undefined ? String(a.lufs_target) : "");
  const [file, setFile] = useState<File | null>(null);
  const [rights, setRights] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (source === "user" && (!file || !rights)) {
      setError("Kendi parçanız için dosya ve hak onayı gerekir (R9).");
      return;
    }
    setProgress(0);
    try {
      const r = await planApi.setAudio(
        plan.plan_id,
        { source, rights_confirmed: rights, lufs_target: lufs.trim() === "" ? null : Number(lufs), file: source === "user" ? file : null },
        setProgress,
      );
      toast.success("Ses kaydedildi", r.source_audio === "original" ? "Orijinal ses" : "Kendi parçanız");
      setFile(null);
      setRights(false);
      onSaved();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  const userTrack = a?.source_audio && a.source_audio !== "original" ? a.source_audio.split("/").pop() : null;
  const draft = plan.status === "draft";
  return (
    <Card title="Orijinal ses ya da kendi parçanız" icon="music" description="Temel ses planı (UC07).">
      <DescriptionList
        columns={3}
        items={[
          { label: "Kaynak", value: a ? (userTrack ? `Kendi parçam (${userTrack})` : "Orijinal ses") : "–" },
          { label: "Ses yüksekliği hedefi", value: a?.lufs_target !== null && a?.lufs_target !== undefined ? `${fmtNum(a.lufs_target)} LUFS` : "–" },
          { label: "Mod", value: a?.mode ? label(AUDIO_MODE_LABEL, a.mode) : "–" },
        ]}
      />
      {canEdit && !draft && <p className="mt-4 text-xs text-slate-500">Ses yalnızca taslak planda değiştirilebilir; önce storyboard&apos;u yeniden açın.</p>}
      {canEdit && draft && (
        <form onSubmit={(e) => void submit(e)} className="mt-4 space-y-4 border-t border-slate-100 pt-4 text-sm">
          <Segmented
            value={source}
            onChange={setSource}
            options={[
              { value: "original", label: "Orijinal ses" },
              { value: "user", label: "Lisanslı kendi parçam" },
            ]}
          />
          <Field label="Ses yüksekliği hedefi (LUFS)" hint="Boş: render ayarındaki değer.">
            <Input type="number" step={0.5} value={lufs} onChange={(e) => setLufs(e.target.value)} className="w-32" />
          </Field>
          {source === "user" && (
            <>
              <Field label="Ses dosyası" hint=".mp3 .wav .m4a .aac .flac .ogg">
                <input type="file" accept=".mp3,.wav,.m4a,.aac,.flac,.ogg,audio/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="text-sm" />
              </Field>
              <Checkbox checked={rights} onChange={setRights} label="Bu parçanın reklamda kullanım haklarının temizlendiğini onaylıyorum; lisanssız müzik yok (R9)." />
            </>
          )}
          <ErrorBox message={error} />
          <Button type="submit" size="sm" loading={progress !== null}>
            {progress !== null ? `Kaydediliyor… %${Math.round(progress * 100)}` : "Ses planını kaydet"}
          </Button>
        </form>
      )}
    </Card>
  );
}

const FEEDBACK_LABEL: Record<string, string> = { accepted: "Kabul", replace_clip: "Klip değişimi", edit_treatment: "Kurgu efekti" };

function FeedbackTable({ rows, slotLabel }: { rows: FeedbackRow[]; slotLabel: (id: number) => string }) {
  if (rows.length === 0) return <p className="py-4 text-center text-sm text-slate-500">Henüz geri bildirim yok.</p>;
  const clip = (id: number | null) =>
    id === null ? (
      "–"
    ) : (
      <Link href={`/clips/${id}`} className="text-indigo-700 hover:underline">
        #{id}
      </Link>
    );
  return (
    <Table>
      <thead>
        <tr>
          <Th>ID</Th>
          <Th>Slot</Th>
          <Th>Tür</Th>
          <Th>Modelin önerdiği klip</Th>
          <Th>Seçilen klip</Th>
          <Th>Zaman</Th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {rows.map((f) => (
          <tr key={f.feedback_id}>
            <Td className="text-slate-500">{f.feedback_id}</Td>
            <Td className="text-xs">{slotLabel(f.slot_id)}</Td>
            <Td>
              <Badge tone={f.type === "accepted" ? "success" : f.type === "replace_clip" ? "warning" : "neutral"} title={f.type}>
                {FEEDBACK_LABEL[f.type] ?? humanize(f.type)}
              </Badge>
            </Td>
            <Td className="text-xs">{clip(f.suggested_clip_id)}</Td>
            <Td className="text-xs">
              {clip(f.selected_clip_id)}
              {f.suggested_clip_id !== null && f.selected_clip_id === f.suggested_clip_id && <span className="ml-1 text-slate-500">(= öneri)</span>}
            </Td>
            <Td className="text-xs text-slate-500">{formatDate(f.created_at)}</Td>
          </tr>
        ))}
      </tbody>
    </Table>
  );
}

function ModelPanel({ plan: p }: { plan: PlanDetail }) {
  const sel = p.selection ?? {};
  const notes = p.candidate_notes ?? [];
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card title="Model seçimi (R8)" description="Şablonu ve aday listelerini kod kurdu; model yalnızca bu adaylar arasından seçti ve gerekçe yazdı (T3.5). Cevap JSON şemasıyla doğrulandı.">
        <DescriptionList
          items={[
            { label: "Talimat", value: show(sel.instruction) },
            { label: "Sağlayıcı", value: show(sel.provider) },
            { label: "Model sürümü", value: show(sel.model_version) },
            { label: "Düzeltme turu", value: show(sel.correction_rounds) },
            { label: "Yedek model kullanıldı", value: show(sel.fallback_used) },
          ]}
        />
        {notes.length > 0 && (
          <div className="mt-4">
            <div className="text-xs font-medium text-slate-500">Aday notları</div>
            <ul className="mt-1 list-disc pl-5 text-xs text-slate-700">
              {notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </div>
        )}
        <div className="mt-4">
          <div className="text-xs font-medium text-slate-500">Doğrulama hataları (model cevapları)</div>
          {p.validation_errors.length === 0 ? (
            <p className="mt-1 text-xs text-slate-500">Yok</p>
          ) : (
            <ul className="mt-1 list-disc pl-5 text-xs text-slate-700">
              {p.validation_errors.map((v, i) => (
                <li key={i}>{show(v)}</li>
              ))}
            </ul>
          )}
        </div>
        {sel.llm_logs !== undefined && (
          <details className="mt-4 text-xs">
            <summary className="cursor-pointer text-slate-500">LLM kayıtları</summary>
            <pre className="mt-2 max-h-96 overflow-auto rounded-lg bg-slate-50 p-2 text-slate-700">{JSON.stringify(sel.llm_logs, null, 2)}</pre>
          </details>
        )}
      </Card>
      <Card title="Ayar sürümleri">
        {p.settings_versions && Object.keys(p.settings_versions).length > 0 ? (
          <table className="w-full text-sm">
            <tbody className="divide-y divide-slate-100">
              {Object.entries(p.settings_versions).map(([k, v]) => (
                <tr key={k}>
                  <td className="py-1.5 pr-2">
                    <Link href={`/settings/${k}`} className="text-indigo-700 hover:underline">
                      {k}
                    </Link>
                  </td>
                  <td className="py-1.5 text-right font-mono text-xs">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-sm text-slate-500">–</p>
        )}
        {p.template && (
          <details className="mt-4 text-xs">
            <summary className="cursor-pointer text-slate-500">Şablon ({p.template.source})</summary>
            <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-50 p-2 text-slate-700">{JSON.stringify(p.template, null, 2)}</pre>
          </details>
        )}
      </Card>
    </div>
  );
}

