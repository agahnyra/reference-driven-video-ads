"use client";

// Final video + edit report (UC13, R7, R8, R10) and visual creative (UC14). DFD 5.0 / 8.0, store D5.
// Every output segment is traced back to: slot → clip → source in/out → role score terms → feature score steps →
// the model's indicator rationales (with timestamps), each with its rule source. Layout: UI redesign §3.3.

import Link from "next/link";
import { useParams } from "next/navigation";
import { Fragment, useRef, useState } from "react";
import { AudioReportCard } from "@/components/audioPlan";
import { BriefStepper, useBriefProgress } from "@/components/flow";
import { Icon, type IconName } from "@/components/icons";
import { IssueMessage } from "@/components/issueText";
import { fmtNum, fmtSec, humanize, useMediaToken } from "@/components/media";
import { ChangeLogTable, TimingBlock, fmtDuration, roleColor } from "@/components/plans";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  DescriptionList,
  Disclosure,
  EmptyState,
  ErrorBox,
  Loading,
  PageHeader,
  StatusPill,
  Table,
  Tabs,
  Td,
  Th,
  cx,
} from "@/components/ui";
import { api, errorMessage, type Brief, type SettingsDocument } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CHANNEL_LABEL, CLIP_ROLE_LABEL, FEATURE_LABEL, GOAL_LABEL, label } from "@/lib/labels";
import {
  isVisualReport,
  planApi,
  type CreativeDetail,
  type EditReport,
  type ProductionTiming,
  type ReportSlot,
  type VisualFrame,
  type VisualReport,
} from "@/lib/planApi";
import { formatDate, useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";
import { QualityReviewCard } from "@/components/qualityReview";
import { EditingSummary } from "@/components/editingReport";

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "string") return v;
  if (typeof v === "number") return fmtNum(v, 3);
  if (typeof v === "boolean") return v ? "evet" : "hayır";
  return JSON.stringify(v);
}

/** CSS aspect-ratio value for "9:16" etc., so 4:5 and 16:9 renders are shown at their real shape. */
function cssRatio(r: string | null | undefined): string {
  const [w, h] = (r ?? "9:16").split(":").map(Number);
  return w && h ? `${w} / ${h}` : "9 / 16";
}

export default function CreativePage() {
  const params = useParams<{ id: string }>();
  const creativeId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();

  const state = useLoad<CreativeDetail>(() => planApi.creative(creativeId), [creativeId]);
  const c = state.data;
  const project = useProjectScope(c?.project_id);
  const brief = useLoad<Brief | null>(() => (c ? api.getBrief(c.brief_id) : Promise.resolve(null)), [c?.brief_id]);
  const progress = useBriefProgress(brief.data ?? null);
  const { token, error: tokenError } = useMediaToken(c?.project_id);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [production, setProduction] = useState<Partial<ProductionTiming> | null>(null);

  function seek(sec: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = sec;
    v.scrollIntoView({ behavior: "smooth", block: "nearest" });
    void v.play().catch(() => undefined);
  }

  async function setApproval(status: "approved" | "rejected") {
    setBusy(status);
    try {
      const r = await planApi.setApproval(creativeId, status);
      setProduction(r.production && Object.keys(r.production).length > 0 ? r.production : null);
      const visual = state.data?.type === "visual";
      if (status === "approved") toast.success(visual ? "Görsel onaylandı" : "Video onaylandı", "Yayın için hazır olarak işaretlendi.");
      else toast.info(visual ? "Görsel reddedildi" : "Video reddedildi");
      await Promise.all([state.reload(), progress.reload()]);
    } catch (e) {
      toast.error("Onay kaydedilemedi", errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  if (state.loading && !c) return <Loading />;
  if (state.error || !c) return <ErrorBox message={state.error ?? "Creative bulunamadı."} onRetry={() => void state.reload()} />;

  const visual = c.type === "visual";
  const crumbs = [
    { label: "Projeler", href: "/projects" },
    { label: project?.name ?? `Proje #${c.project_id}`, href: `/projects/${c.project_id}` },
    { label: brief.data?.product_name ?? `Brief #${c.brief_id}`, href: `/briefs/${c.brief_id}${visual ? "?tab=visuals" : ""}` },
    ...(c.plan_id ? [{ label: `Storyboard #${c.plan_id}`, href: `/plans/${c.plan_id}` }] : []),
    { label: visual ? `Görsel #${c.creative_id}` : `Video #${c.creative_id}` },
  ];

  const approvalBar = canEdit && c.has_file && (
    <ApprovalActions
      status={c.approval_status}
      busy={busy}
      noun={visual ? "görseli" : "videoyu"}
      onApprove={() => void setApproval("approved")}
      onReject={() => void setApproval("rejected")}
    />
  );

  if (visual) {
    const vrep = isVisualReport(c.edit_report) ? c.edit_report : null;
    return (
      <div>
        <PageHeader
          breadcrumbs={crumbs}
          title={`Görsel #${c.creative_id}`}
          meta={
            <>
              <StatusPill status={c.approval_status} />
              <Badge>{c.aspect_ratio ?? vrep?.aspect_ratio ?? "–"}</Badge>
              {vrep?.goal && <Badge tone="accent">{label(GOAL_LABEL, vrep.goal)}</Badge>}
              {vrep && <span className="text-xs text-slate-500">{[vrep.product, vrep.brand].filter(Boolean).join(" · ")}</span>}
            </>
          }
        />
        <ErrorBox message={tokenError} />
        <div className="grid gap-6 xl:grid-cols-[minmax(0,420px)_minmax(0,1fr)]">
          <div className="space-y-4">
            <div className="flex items-center justify-center rounded-xl bg-slate-900 p-4 shadow-sm">
              {!c.has_file ? (
                <span className="py-16 text-sm text-slate-400">Görsel yok.</span>
              ) : token ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={planApi.creativeFileUrl(c.creative_id, token)}
                  alt={`Görsel #${c.creative_id}`}
                  className="max-h-[70vh] w-auto max-w-full rounded object-contain"
                />
              ) : (
                <span className="py-16 text-sm text-slate-400">Yükleniyor…</span>
              )}
            </div>
            {approvalBar}
            {!canEdit && <p className="text-center text-xs text-slate-500">Salt okunur görünüm.</p>}
            {c.has_report && token && (
              <a
                href={planApi.reportHtmlUrl(c.creative_id, token)}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-center gap-1.5 text-sm font-medium text-indigo-700 hover:underline"
              >
                Görsel raporunu HTML olarak aç <Icon name="external" className="h-3.5 w-3.5" />
              </a>
            )}
          </div>
          <div className="min-w-0 space-y-6">
            {vrep ? <VisualSummary rep={vrep} aspectRatio={c.aspect_ratio} /> : <Callout tone="warning">Görsel raporu yüklenemedi.</Callout>}
          </div>
        </div>
        {vrep && <VisualCandidates rep={vrep} />}
      </div>
    );
  }

  const rep = isVisualReport(c.edit_report) ? null : c.edit_report;
  const out = rep?.output;
  const landscape = (c.aspect_ratio ?? "9:16") === "16:9";

  return (
    <div>
      <PageHeader
        breadcrumbs={crumbs}
        title={`Video #${c.creative_id}`}
        meta={
          <>
            <StatusPill status={c.approval_status} />
            <Badge>{c.aspect_ratio ?? "9:16"}</Badge>
            {rep && <Badge tone="accent">{label(GOAL_LABEL, rep.goal)}</Badge>}
            {(rep?.channel ?? c.channel) && <Badge>{label(CHANNEL_LABEL, rep?.channel ?? c.channel)}</Badge>}
            {rep && (
              <span className="text-xs text-slate-500">
                {rep.product} · {rep.brand}
              </span>
            )}
          </>
        }
      />

      {brief.data && <BriefStepper progress={progress} highlight="approve" />}
      <ErrorBox message={tokenError} />

      <div className={cx("grid gap-6", landscape ? "xl:grid-cols-[minmax(0,1fr)_380px]" : "lg:grid-cols-[minmax(0,380px)_minmax(0,1fr)]")}>
        {/* player + approval */}
        <div className="space-y-4">
          <div className="flex items-center justify-center rounded-xl bg-slate-900 p-3 shadow-sm">
            <div className="w-full overflow-hidden rounded-lg bg-black" style={{ aspectRatio: cssRatio(c.aspect_ratio), maxHeight: "72vh", maxWidth: landscape ? "100%" : "min(100%, calc(72vh * 9 / 16))" }}>
              {!c.has_file ? (
                <div className="flex h-full items-center justify-center text-sm text-slate-400">Render edilmedi.</div>
              ) : token ? (
                <video ref={videoRef} src={planApi.creativeFileUrl(c.creative_id, token)} controls playsInline preload="metadata" className="h-full w-full object-contain" />
              ) : (
                <div className="flex h-full items-center justify-center text-sm text-slate-400">Yükleniyor…</div>
              )}
            </div>
          </div>
          {approvalBar}
          {!canEdit && <p className="text-center text-xs text-slate-500">Salt okunur görünüm.</p>}
          {production && production.production_seconds !== undefined && (
            <Callout tone="success" title={`Üretim süresi: ${fmtDuration(production.production_seconds)}`}>
              İlk yükleme {formatDate(production.first_upload)}
              {production.storyboard_review_seconds !== undefined && production.storyboard_review_seconds !== null && (
                <> · storyboard incelemesi {fmtDuration(production.storyboard_review_seconds)}</>
              )}
            </Callout>
          )}
        </div>

        {/* readiness + output */}
        <div className="min-w-0 space-y-6">
          <ReadinessCard creative={c} rep={rep} />
          <Card title="Çıktı" icon="film">
            {out ? (
              <DescriptionList
                columns={4}
                items={[
                  { label: "Çözünürlük", value: out.width && out.height ? `${out.width}×${out.height}` : show(out.resolution) },
                  { label: "Süre", value: `${fmtSec(out.duration_sec, 1)} sn (hedef ${fmtNum(rep?.target_sec)})` },
                  { label: "Kare hızı", value: show(out.frame_rate) },
                  {
                    label: "Ses yüksekliği",
                    value: (
                      <>
                        {fmtNum(out.loudness?.integrated_lufs, 1)} LUFS
                        <div className="text-xs text-slate-500">
                          hedef {fmtNum(out.loudness_target, 1)} · tepe {fmtNum(out.loudness?.true_peak_dbfs, 1)} dBFS
                        </div>
                      </>
                    ),
                  },
                  { label: "Format", value: c.aspect_ratio ?? "–" },
                  { label: "Ses var", value: show(out.has_audio) },
                  { label: "Şablon", value: show(rep?.template?.source) },
                  { label: "Üretildi", value: formatDate(rep?.generated_at) },
                ]}
              />
            ) : (
              <p className="text-sm text-slate-500">Edit report yok.</p>
            )}
            {rep?.story && (
              <div className="mt-4 flex gap-2 rounded-lg bg-slate-50 px-3 py-2.5 text-sm text-slate-800">
                <Icon name="sparkles" className="mt-0.5 h-4 w-4 shrink-0 text-indigo-500" />
                <span>
                  <span className="text-xs font-medium text-slate-500">Hikâye (model) · </span>
                  {rep.story}
                </span>
              </div>
            )}
            {c.has_report && token && (
              <a
                href={planApi.reportHtmlUrl(c.creative_id, token)}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-4 inline-flex items-center gap-1.5 text-sm font-medium text-indigo-700 hover:underline"
              >
                Edit report&apos;u HTML olarak aç <Icon name="external" className="h-3.5 w-3.5" />
              </a>
            )}
          </Card>
          <QualityReviewCard creativeId={c.creative_id} canStart={canEdit && c.has_file} onSeek={seek} />
        </div>
      </div>

      {rep && <EditReportSection rep={rep} onSeek={seek} timing={c.timing} projectId={c.project_id} />}
      {!rep && c.has_file && (
        <Callout tone="warning" className="mt-6">
          Edit report yüklenemedi.
        </Callout>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------

function ApprovalActions({
  status,
  busy,
  noun,
  onApprove,
  onReject,
}: {
  status: string;
  busy: string | null;
  noun: string;
  onApprove: () => void;
  onReject: () => void;
}) {
  return (
    <div className="rounded-xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
      <div className="mb-3 flex items-center justify-between text-sm">
        <span className="font-medium text-slate-700">Karar</span>
        <StatusPill status={status} />
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Button variant="success" icon="check" loading={busy === "approved"} disabled={busy !== null || status === "approved"} onClick={onApprove}>
          Onayla
        </Button>
        <Button variant="secondary" icon="x" loading={busy === "rejected"} disabled={busy !== null || status === "rejected"} onClick={onReject}>
          Reddet
        </Button>
      </div>
      <p className="mt-2 text-xs text-slate-500">
        Onay {noun} yayına hazır olarak işaretler; yayın her zaman ayrıca ve elle yapılır.
      </p>
    </div>
  );
}

/** "Ready to publish?" summary built from the edit report; thresholds come from selection.json (no magic numbers). */
function ReadinessCard({ creative: c, rep }: { creative: CreativeDetail; rep: EditReport | null }) {
  const selection = useLoad<SettingsDocument>(() => api.getSettings("selection"), []);
  const tol = (selection.data?.items?.plan_checks?.value as { total_tolerance?: number } | undefined)?.total_tolerance;
  const out = rep?.output;
  const dur = out?.duration_sec;
  const durOk = dur !== undefined && rep && tol !== undefined ? Math.abs(dur - rep.target_sec) <= tol * rep.target_sec + 1e-6 : null;
  const warnings = rep?.warnings ?? [];
  const lufs = out?.loudness?.integrated_lufs;
  const items: { ok: boolean | null; icon: IconName; title: string; detail: string }[] = [
    { ok: c.has_file, icon: "film", title: "Video dosyası", detail: c.has_file ? `${c.aspect_ratio ?? "9:16"} render hazır` : "Render yok" },
    {
      ok: durOk,
      icon: "clock",
      title: "Süre",
      detail:
        dur !== undefined && rep
          ? `${fmtSec(dur, 1)} sn · hedef ${fmtNum(rep.target_sec)} sn${tol !== undefined ? ` (±%${Math.round(tol * 100)})` : ""}`
          : "–",
    },
    {
      ok: warnings.length === 0,
      icon: "alert",
      title: "Kural uyarıları",
      detail: warnings.length === 0 ? "Uyarı yok" : `${warnings.length} uyarı; aşağıdaki edit report'ta`,
    },
    {
      ok: null,
      icon: "music",
      title: "Ses yüksekliği",
      detail:
        lufs !== null && lufs !== undefined && out?.loudness_target !== null && out?.loudness_target !== undefined
          ? `${fmtNum(lufs, 1)} LUFS · hedef ${fmtNum(out.loudness_target, 1)} (Δ ${fmtNum(lufs - out.loudness_target, 1)} LU)`
          : "–",
    },
    { ok: true, icon: "shield", title: "Haklar", detail: "Yalnızca hakları onaylı proje medyası kullanıldı (R9)" },
  ];
  return (
    <Card title="Yayına hazır mı?" icon="check" description="Render çıktısından ve kural kontrollerinden özet. Son karar sizin.">
      <ul className="grid gap-3 sm:grid-cols-2">
        {items.map((it) => (
          <li key={it.title} className="flex items-start gap-3">
            <span
              className={cx(
                "mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full",
                it.ok === true ? "bg-emerald-100 text-emerald-700" : it.ok === false ? "bg-amber-100 text-amber-700" : "bg-slate-100 text-slate-500",
              )}
            >
              <Icon name={it.ok === true ? "check" : it.ok === false ? "alert" : it.icon} className="h-3.5 w-3.5" />
            </span>
            <span className="min-w-0 text-sm">
              <span className="block font-medium text-slate-900">{it.title}</span>
              <span className="block text-xs text-slate-500">{it.detail}</span>
            </span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function EditReportSection({
  rep,
  onSeek,
  timing,
  projectId,
}: {
  rep: EditReport;
  onSeek: (sec: number) => void;
  timing: CreativeDetail["timing"];
  projectId: number;
}) {
  const [open, setOpen] = useState<Record<number, boolean>>({});
  // The evidence behind the decision in four folders instead of one long page.
  const [tab, setTab] = useState<"edit" | "audio" | "warnings" | "log">("edit");
  const hasAudio = !!rep.audio && Object.keys(rep.audio).length > 0;
  return (
    <div className="mt-10">
      <h2 className="mb-3 text-lg font-semibold text-slate-900">Edit report</h2>
      <Tabs
        active={tab}
        onSelect={(k) => setTab(k as typeof tab)}
        items={[
          { key: "edit", label: "Kurgu raporu", icon: "layers", count: rep.slots.length },
          ...(hasAudio ? [{ key: "audio", label: "Ses ve lisanslar", icon: "music" as const }] : []),
          { key: "warnings", label: "Uyarılar", icon: "alert", count: rep.warnings.length },
          { key: "log", label: "Model ve kayıt", icon: "cpu" },
        ]}
      />
      {tab === "edit" && (
      <div className="space-y-6">
        <p className="max-w-4xl text-sm text-slate-500">
          Her çıktı parçası için bir satır (R8). Satıra tıklayınca video o ana gider; &quot;İz&quot; özellik puanı hesabını ve
          modelin gözlem gerekçelerini zaman damgalarıyla açar. Puanları kod hesaplar; model yalnızca gözlem sorularını
          cevapladı ve kodun adayları arasından seçti.
        </p>
      {rep.slots.length > 0 && <OutputBar slots={rep.slots} onSeek={onSeek} />}
      <EditingSummary
        edit={rep.editing?.edit}
        slotTreatments={rep.slots.map((s) => s.render?.treatments)}
        slotLabels={rep.slots.map((s, i) => `Slot ${i + 1} · ${label(CLIP_ROLE_LABEL, s.role)}`)}
      />
      <Table>
        <thead>
          <tr>
            <Th>#</Th>
            <Th>Çıktı (sn)</Th>
            <Th>Rol</Th>
            <Th>Klip / kaynak</Th>
            <Th>Kaynak giriş–çıkış</Th>
            <Th>Kadraj</Th>
            <Th>Gerekçe</Th>
            <Th>Ekran metni</Th>
            <Th>Rol puanı</Th>
            <Th />
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {rep.slots.map((s, i) => (
            <Fragment key={s.slot_id}>
              <tr className="cursor-pointer hover:bg-indigo-50/50" onClick={() => onSeek(s.output_in)}>
                <Td className="text-slate-500">{i + 1}</Td>
                <Td className="whitespace-nowrap tabular-nums">
                  {fmtSec(s.output_in, 2)}–{fmtSec(s.output_out, 2)}
                </Td>
                <Td>
                  <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                    <span className={`inline-block h-2.5 w-2.5 rounded-full ${roleColor(s.role)}`} />
                    {label(CLIP_ROLE_LABEL, s.role)}
                  </span>
                </Td>
                <Td className="text-xs">
                  <Link href={`/clips/${s.clip_id}`} onClick={(e) => e.stopPropagation()} className="font-medium text-indigo-700 hover:underline">
                    Klip #{s.clip_id}
                  </Link>
                  <div className="max-w-[10rem] truncate text-slate-500" title={s.source_file ?? ""}>
                    {s.source_file ?? `Medya #${s.media_id}`}
                  </div>
                </Td>
                <Td className="whitespace-nowrap text-xs tabular-nums">
                  {fmtSec(s.source_in)}–{fmtSec(s.source_out)}
                  <div className="text-slate-500">
                    klip {fmtSec(s.clip_bounds?.[0])}–{fmtSec(s.clip_bounds?.[1])}
                  </div>
                </Td>
                <Td className="text-xs">
                  {humanize(s.crop?.product_position ?? "–")}
                  <div className="text-slate-500">çapa {fmtNum(s.crop?.anchor)}</div>
                </Td>
                <Td className="min-w-[14rem] text-xs text-slate-700">{s.rationale || "–"}</Td>
                <Td className="text-xs">{s.on_screen_text || <span className="text-slate-400">–</span>}</Td>
                <Td className="min-w-[10rem] text-xs">
                  <div className="text-sm font-semibold tabular-nums">{fmtNum(s.role_score?.score)}</div>
                  <div className="text-slate-500">
                    {(s.role_score?.terms ?? [])
                      .slice(0, 3)
                      .map((t) => `${label(FEATURE_LABEL, String(t.feature))} ${fmtNum(t.weight)}×${fmtNum(t.value)}`)
                      .join(" + ")}
                    {(s.role_score?.terms ?? []).length > 3 && " …"}
                  </div>
                </Td>
                <Td>
                  <Button
                    size="xs"
                    variant="ghost"
                    icon={open[s.slot_id] ? "chevronDown" : "search"}
                    onClick={(e) => {
                      e.stopPropagation();
                      setOpen((o) => ({ ...o, [s.slot_id]: !o[s.slot_id] }));
                    }}
                  >
                    {open[s.slot_id] ? "Gizle" : "İz"}
                  </Button>
                </Td>
              </tr>
              {open[s.slot_id] && (
                <tr className="bg-slate-50">
                  <Td colSpan={10}>
                    <SlotTrace slot={s} />
                  </Td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </Table>
      </div>
      )}

      {tab === "audio" && hasAudio && rep.audio && <AudioReportCard audio={rep.audio} />}

      {tab === "warnings" && (
        <Card title="Kural uyarıları (T3.5)" className="max-w-4xl">
          {rep.warnings.length === 0 ? (
            <p className="flex items-center gap-2 text-sm text-emerald-700">
              <Icon name="check" className="h-4 w-4" /> Uyarı yok.
            </p>
          ) : (
            <ul className="space-y-2">
              {rep.warnings.map((w, i) => (
                <li key={i} className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900 ring-1 ring-inset ring-amber-200">
                  <IssueMessage rule={w.rule} message={w.message} projectId={projectId} />
                  <div className="mt-0.5 text-xs opacity-80">
                    <span className="font-mono">{w.rule}</span> · {w.source}
                    {w.ref ? ` · ${w.ref}` : ""}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      )}

      {tab === "log" && (
      <div className="space-y-6">
        <Card title="Model ve ayarlar (R8)">
          <DescriptionList
            items={[
              { label: "Talimat", value: show(rep.selection?.instruction) },
              { label: "Sağlayıcı", value: show(rep.selection?.provider) },
              { label: "Model sürümü", value: show(rep.selection?.model_version) },
              { label: "Düzeltme turu", value: show(rep.selection?.correction_rounds) },
              { label: "Yedek model", value: show(rep.selection?.fallback_used) },
            ]}
          />
          <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {Object.entries(rep.settings_versions ?? {}).map(([k, v]) => (
              <Link key={k} href={`/settings/${k}`} className="text-indigo-700 hover:underline">
                {k} <span className="font-mono text-slate-500">{v}</span>
              </Link>
            ))}
          </div>
        </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Disclosure title={`Değişiklik kaydı (R6) · ${(rep.change_log ?? []).length}`}>
          <ChangeLogTable
            entries={rep.change_log ?? []}
            slotLabel={(id) => {
              const i = rep.slots.findIndex((s) => s.slot_id === id);
              return i >= 0 ? `Slot ${i + 1}` : `#${id}`;
            }}
          />
        </Disclosure>
        <Disclosure title="Üretim süresi (R10)">
          <TimingBlock timing={timing} />
        </Disclosure>
      </div>
      <p className="text-xs text-slate-500">{rep.ethics}</p>
      </div>
      )}
    </div>
  );
}

function OutputBar({ slots, onSeek }: { slots: ReportSlot[]; onSeek: (sec: number) => void }) {
  const end = Math.max(1e-6, ...slots.map((s) => s.output_out));
  return (
    <div className="flex h-10 w-full overflow-hidden rounded-lg ring-1 ring-slate-200">
      {slots.map((s, i) => (
        <button
          key={s.slot_id}
          type="button"
          onClick={() => onSeek(s.output_in)}
          title={`${i + 1}. ${label(CLIP_ROLE_LABEL, s.role)} · ${fmtSec(s.output_in)}–${fmtSec(s.output_out)} sn`}
          className={`border-r border-white/70 text-xs font-semibold text-white last:border-r-0 hover:brightness-110 ${roleColor(s.role)}`}
          style={{ width: `${((s.output_out - s.output_in) / end) * 100}%` }}
        >
          {i + 1}
        </button>
      ))}
    </div>
  );
}

/** Expanded R8 trace of one segment: feature scores (steps + source) and the clip's indicator rationales. */
function SlotTrace({ slot: s }: { slot: ReportSlot }) {
  const feats = Object.entries(s.feature_scores ?? {});
  const rats = s.indicator_rationales ?? {};
  const other = Object.entries(rats).filter(([k]) => !(k in (s.feature_scores ?? {})));
  return (
    <div className="space-y-4 py-2">
      <div className="flex flex-wrap gap-4 text-xs text-slate-600">
        <span>Klip modeli: {s.clip_model_version ?? "–"}</span>
        <span>Talimat: {s.clip_instruction ?? "–"}</span>
        <span>
          Etiketler:{" "}
          {Object.entries(s.tags ?? {})
            .map(([k, v]) => `${humanize(k)}=${show(v)}`)
            .join(", ") || "–"}
        </span>
        <Link href={`/clips/${s.clip_id}`} className="font-medium text-indigo-700 hover:underline">
          Videolu tam klip izi →
        </Link>
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-slate-500">Rol puanı adımları (T3.4)</div>
        <ol className="list-decimal space-y-0.5 pl-5 font-mono text-xs text-slate-700">
          {(s.role_score?.steps ?? []).map((st, i) => (
            <li key={i}>{st}</li>
          ))}
        </ol>
        {(s.role_score?.sources ?? []).length > 0 && <div className="mt-1 text-xs text-slate-500">Kaynak: {(s.role_score?.sources ?? []).join("; ")}</div>}
      </div>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {feats.map(([f, t]) => {
          const r = rats[f];
          return (
            <div key={f} className="rounded-lg bg-white p-2.5 text-xs ring-1 ring-slate-200">
              <div className="mb-1 flex items-center justify-between">
                <span className="font-semibold text-slate-800">{label(FEATURE_LABEL, f)}</span>
                <span className="font-semibold tabular-nums">{fmtNum(t.score)}</span>
              </div>
              <ol className="list-decimal space-y-0.5 pl-4 font-mono text-[11px] text-slate-700">
                {(t.steps ?? []).map((st, i) => (
                  <li key={i}>{st}</li>
                ))}
              </ol>
              <div className="mt-1 text-slate-500">
                Kaynak: {t.source || "–"}
                {t.ref ? ` · ${t.ref}` : ""}
              </div>
              {r && (
                <p className="mt-1 border-t border-slate-100 pt-1 text-slate-700">
                  “{r.text}” <span className="whitespace-nowrap text-slate-500">· kaynakta {fmtSec(r.at_sec)} sn</span>
                </p>
              )}
            </div>
          );
        })}
      </div>
      {other.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-medium text-slate-500">Diğer gözlem gerekçeleri</div>
          <ul className="space-y-0.5 text-xs text-slate-700">
            {other.map(([k, r]) => (
              <li key={k}>
                <span className="text-slate-500">{humanize(k)}:</span> “{r.text}” · {fmtSec(r.at_sec)} sn
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Visual creative (UC14)

function timeBasis(f: VisualFrame): string {
  const b = f.time_basis ?? { basis: "–" };
  if (b.basis === "evidence") return `kanıt: ${humanize(String(b.feature ?? ""))}, ${fmtSec(b.at_sec)} sn`;
  return humanize(String(b.basis));
}

function frameTotal(f: VisualFrame): number | null {
  const s = f.frame_score as { total?: number } | undefined;
  return typeof s?.total === "number" ? s.total : null;
}

function ctaSource(src: string): string {
  if (src === "brief") return "brief CTA'sı (Ç-19: önce brief)";
  if (src === "model") return "model önerisi";
  return show(src);
}

function VisualSummary({ rep, aspectRatio }: { rep: VisualReport; aspectRatio: string | null }) {
  const ch = rep.chosen;
  const out = rep.output;
  const obs = Object.entries(ch?.answers ?? {}).filter(([k]) => k !== "rationale");
  return (
    <>
      <Card title="Metin" icon="edit">
        <DescriptionList
          items={[
            { label: "Başlık (model)", value: rep.headline || "–" },
            { label: "CTA", value: <>{rep.cta || "–"}<div className="text-xs text-slate-500">Kaynak: {ctaSource(rep.cta_source)}</div></> },
            { label: "Modelin CTA önerisi", value: show(rep.model_cta) },
            {
              label: "Başlık yerleşimi",
              value: (
                <>
                  {show(out?.layout?.headline_placed)}
                  <div className="text-xs text-slate-500">Gözlenen boş alan: {show(out?.layout?.headline_area_observed)}</div>
                </>
              ),
            },
          ]}
        />
      </Card>
      {ch && (
        <Card title="Seçilen kare" icon="image">
          <DescriptionList
            columns={4}
            items={[
              { label: "Kare", value: ch.label },
              {
                label: "Klip",
                value: (
                  <>
                    <Link href={`/clips/${ch.clip_id}`} className="font-medium text-indigo-700 hover:underline">
                      #{ch.clip_id}
                    </Link>
                    <div className="truncate text-xs text-slate-500" title={ch.source_file ?? ""}>
                      {ch.source_file ?? (ch.media_id ? `Medya #${ch.media_id}` : "")}
                    </div>
                  </>
                ),
              },
              { label: "Zaman", value: <>{fmtSec(ch.time_sec)} sn<div className="text-xs text-slate-500">{timeBasis(ch)}</div></> },
              {
                label: "Kare puanı (kod)",
                value: (
                  <>
                    {fmtNum(frameTotal(ch))}
                    <div className="text-xs text-slate-500">
                      {label(CLIP_ROLE_LABEL, ch.role)} rol puanı {fmtNum(ch.role_score)}
                    </div>
                  </>
                ),
              },
            ]}
          />
          {ch.clip_description && <p className="mt-4 text-sm text-slate-700">{ch.clip_description}</p>}
          {obs.length > 0 && (
            <p className="mt-3 text-xs text-slate-600">
              Model gözlemleri: {obs.map(([k, v]) => `${humanize(k)} = ${v}`).join(", ")}
              {ch.answers?.rationale && <span className="text-slate-500"> · “{ch.answers.rationale}”</span>}
            </p>
          )}
          {rep.selection_rule && <p className="mt-2 text-xs text-slate-500">Seçim kuralı: {rep.selection_rule}</p>}
        </Card>
      )}
      <Card title="Çıktı ve model (R8)" icon="cpu">
        <DescriptionList
          columns={4}
          items={[
            { label: "Çözünürlük", value: out?.width && out?.height ? `${out.width}×${out.height}` : show(out?.resolution) },
            { label: "Format", value: aspectRatio ?? rep.aspect_ratio },
            { label: "Üretildi", value: formatDate(rep.generated_at) },
            { label: "Talimat", value: show(rep.model?.instruction) },
            { label: "Sağlayıcı", value: show(rep.model?.provider) },
            { label: "Model sürümü", value: show(rep.model?.model_version) },
            { label: "Düzeltme turu", value: show(rep.model?.correction_rounds) },
            { label: "Yedek model", value: show(rep.model?.fallback_used) },
          ]}
        />
        {Object.keys(rep.settings_versions ?? {}).length > 0 && (
          <div className="mt-4 flex flex-wrap gap-3 text-xs">
            {Object.entries(rep.settings_versions ?? {}).map(([k, v]) => (
              <Link key={k} href={`/settings/${k}`} className="text-indigo-700 hover:underline">
                {k} <span className="font-mono text-slate-500">{v}</span>
              </Link>
            ))}
          </div>
        )}
      </Card>
    </>
  );
}

/** Candidate frames: the model's fixed-option observations next to the code's frame score. */
function VisualCandidates({ rep }: { rep: VisualReport }) {
  const cands = rep.candidates ?? [];
  const keys = Array.from(new Set(cands.flatMap((f) => Object.keys(f.answers ?? {}).filter((k) => k !== "rationale"))));
  return (
    <div className="mt-10 space-y-4">
      <div>
        <h2 className="text-lg font-semibold text-slate-900">Aday kareler</h2>
        <p className="mt-1 text-sm text-slate-500">
          Model her kare için yalnızca sabit soruları cevapladı; kare puanını kod hesaplar (visual.json → frame_score) ve en
          yüksek puanlı kare kullanılır.
        </p>
      </div>
      {cands.length === 0 ? (
        <Card>
          <EmptyState icon="image" title="Kayıtlı aday kare yok" />
        </Card>
      ) : (
        <Table>
          <thead>
            <tr>
              <Th>Kare</Th>
              <Th>Klip</Th>
              <Th>Zaman</Th>
              <Th>Rol puanı</Th>
              {keys.map((k) => (
                <Th key={k}>{humanize(k)}</Th>
              ))}
              <Th>Model gerekçesi</Th>
              <Th>Kare puanı (kod)</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {cands.map((f) => {
              const chosen = f.label === rep.chosen?.label;
              const terms = (f.frame_score as { terms?: Record<string, number> } | undefined)?.terms ?? {};
              return (
                <tr key={f.label} className={chosen ? "bg-indigo-50/60" : undefined}>
                  <Td className="font-medium">
                    {f.label}
                    {chosen && (
                      <div className="mt-1">
                        <Badge tone="accent">Seçildi</Badge>
                      </div>
                    )}
                  </Td>
                  <Td className="text-xs">
                    <Link href={`/clips/${f.clip_id}`} className="text-indigo-700 hover:underline">
                      #{f.clip_id}
                    </Link>
                  </Td>
                  <Td className="whitespace-nowrap text-xs tabular-nums">
                    {fmtSec(f.time_sec)} sn<div className="text-slate-500">{timeBasis(f)}</div>
                  </Td>
                  <Td className="text-xs">
                    {fmtNum(f.role_score)}
                    <div className="text-slate-500">{label(CLIP_ROLE_LABEL, f.role)}</div>
                  </Td>
                  {keys.map((k) => (
                    <Td key={k} className="text-xs">
                      {f.answers?.[k] ?? "–"}
                    </Td>
                  ))}
                  <Td className="min-w-[14rem] text-xs">{f.answers?.rationale || "–"}</Td>
                  <Td className="min-w-[10rem] text-xs">
                    <div className="text-sm font-semibold">{fmtNum(frameTotal(f))}</div>
                    <div className="text-slate-500">
                      {Object.entries(terms)
                        .map(([k, v]) => `${humanize(k)} ${fmtNum(v)}`)
                        .join(" + ")}
                    </div>
                  </Td>
                </tr>
              );
            })}
          </tbody>
        </Table>
      )}
      {(rep.candidate_notes ?? []).length > 0 && (
        <Card title="Aday notları">
          <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-700">
            {rep.candidate_notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </Card>
      )}
      <p className="text-xs text-slate-500">{rep.ethics}</p>
    </div>
  );
}

