"use client";

// Music after plan approval: Off / Library / AI. Levels: plan override > brief >
// project default > settings default (audio.json auto_music.default_choice, "off"). Contract: audio_routes.py
// music-choice + music/auto, p4_planning/audio/auto_music.py. Library = code-ranked licence-clean track (no cost);
// AI = Fal generation, cost estimate from fal.json pricing and the per-plan cap from audio.json (no numbers here).

import Link from "next/link";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useToast } from "@/components/toast";
import { Badge, Button, Card, Disclosure, ErrorBox, Loading, Spinner, cx } from "@/components/ui";
import { api, errorMessage, type SettingsDocument } from "@/lib/api";
import {
  audioApi,
  isAutoMusicBusy,
  musicChoiceApi,
  type AudioModels,
  type AutoMusicState,
  type MusicChoice,
  type MusicChoiceSource,
  type PlanDetail,
  type PlanMusicChoice,
} from "@/lib/planApi";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";

export const MUSIC_CHOICES: MusicChoice[] = ["off", "library", "ai"];

export const MUSIC_CHOICE_LABEL: Record<MusicChoice, string> = { off: "Kapalı", library: "Kütüphane", ai: "Yapay zekâ" };

const MUSIC_CHOICE_HINT: Record<MusicChoice, string> = {
  off: "Müzik eklenmez.",
  library: "Lisansı temiz bir kütüphane parçası kodla sıralanıp seçilir. Ücretsiz.",
  ai: "Plana özel müzik üretilir (Fal.AI).",
};

const SOURCE_LABEL: Record<MusicChoiceSource, string> = {
  plan: "bu plan",
  brief: "brief",
  project: "proje varsayılanı",
  default: "sistem varsayılanı",
};

// ------------------------------------------------------------------------------------------ cost

export interface MusicCost {
  /** Estimated cost of one AI generation for the given length (fal.json pricing × the music model in use). */
  estimate: number | null;
  /** audio.json auto_music.max_usd_per_plan */
  cap: number | null;
  model: string | null;
}

type PriceRow = { usd: number; unit: string; round_up?: boolean };

function priceFor(row: PriceRow | undefined, sec: number): number | null {
  if (!row || typeof row.usd !== "number") return null;
  if (row.unit === "request") return row.usd;
  if (row.unit === "minute" || row.unit === "minute_ms") {
    const min = sec / 60;
    return row.usd * (row.round_up ? Math.max(1, Math.ceil(min - 1e-9)) : min);
  }
  return null;
}

function settingValue(doc: SettingsDocument | null | undefined, key: string): unknown {
  return doc?.items?.[key]?.value;
}

/** AI music cost from settings only (no hard-coded prices). `sec` = video length (brief target or plan total). */
export function useMusicCost(sec: number | null | undefined): MusicCost {
  const audio = useLoad<SettingsDocument | null>(() => api.getSettings("audio").catch(() => null), []);
  const fal = useLoad<SettingsDocument | null>(() => api.getSettings("fal").catch(() => null), []);
  const models = useLoad<AudioModels | null>(() => audioApi.models().catch(() => null), []);
  const auto = settingValue(audio.data, "auto_music") as { max_usd_per_plan?: number; ai_model?: string | null } | undefined;
  const model = auto?.ai_model ?? models.data?.music.default ?? null;
  const pricing = settingValue(fal.data, "pricing") as Record<string, PriceRow> | undefined;
  const estimate = model && sec ? priceFor(pricing?.[model], sec) : null;
  return { estimate, cap: typeof auto?.max_usd_per_plan === "number" ? auto.max_usd_per_plan : null, model };
}

const usd = (v: number) => `$${v.toFixed(2)}`;

/** A 404 here means the running API predates the music-choice endpoints: say so instead of "Not Found". */
export function musicLoadError(e: string | null | undefined): string | null {
  if (!e) return null;
  return /not found/i.test(e) ? "Müzik seçimi bu API sürümünde henüz yok; api servisi yeniden başlatılınca görünür." : e;
}

function costText(cost: MusicCost | undefined, capOverride?: number | null): string | null {
  const cap = capOverride ?? cost?.cap ?? null;
  const parts: string[] = [];
  if (cost?.estimate != null) parts.push(`tahmini ${usd(cost.estimate)}`);
  if (cap != null) parts.push(`plan başına en fazla ${usd(cap)}`);
  return parts.length ? parts.join(" · ") : null;
}

// ------------------------------------------------------------------------------------------ picker

/**
 * Three-way music switch. `own` = this level's own choice (null: inherited, shown as the effective choice with the
 * level it comes from). `onClear` returns to the inherited value.
 */
export function MusicChoicePicker({
  own,
  effective,
  inheritedFrom,
  onChange,
  onClear,
  clearLabel,
  disabled,
  busy,
  cost,
  capUsd,
}: {
  own: MusicChoice | null;
  effective: MusicChoice;
  inheritedFrom?: MusicChoiceSource | null;
  onChange: (c: MusicChoice) => void;
  onClear?: () => void;
  clearLabel?: string;
  disabled?: boolean;
  busy?: MusicChoice | "clear" | null;
  cost?: MusicCost;
  capUsd?: number | null;
}) {
  const aiCost = costText(cost, capUsd);
  return (
    <div className="space-y-2">
      <div className="grid gap-2 sm:grid-cols-3" role="radiogroup" aria-label="Müzik">
        {MUSIC_CHOICES.map((c) => {
          const selected = effective === c;
          const inherited = selected && own === null;
          return (
            <button
              key={c}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={disabled}
              onClick={() => onChange(c)}
              className={cx(
                "rounded-lg px-3 py-2.5 text-left transition disabled:cursor-not-allowed disabled:opacity-70",
                selected
                  ? inherited
                    ? "bg-indigo-50/50 text-indigo-900 ring-2 ring-inset ring-indigo-300"
                    : "bg-indigo-50 text-indigo-900 ring-2 ring-inset ring-indigo-600"
                  : "bg-white text-slate-800 ring-1 ring-inset ring-slate-300 hover:bg-slate-50",
              )}
            >
              <span className="flex items-center gap-1.5 text-sm font-medium">
                {busy === c && <Spinner className="h-3.5 w-3.5" />}
                {MUSIC_CHOICE_LABEL[c]}
                {inherited && inheritedFrom && (
                  <span className="text-[11px] font-normal text-indigo-700">({SOURCE_LABEL[inheritedFrom]})</span>
                )}
              </span>
              <span className="mt-0.5 block text-xs text-slate-500">{MUSIC_CHOICE_HINT[c]}</span>
              {c === "ai" && aiCost && <span className="mt-1 block text-xs font-medium text-amber-700">{aiCost}</span>}
            </button>
          );
        })}
      </div>
      {own !== null && onClear && (
        <button
          type="button"
          disabled={disabled}
          onClick={onClear}
          className="text-xs font-medium text-indigo-700 hover:underline disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy === "clear" ? "Kaydediliyor…" : clearLabel ?? "Varsayılana dön"}
        </button>
      )}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ project default

/** Project default (project settings): applies to every brief without its own choice. */
export function ProjectMusicCard({ projectId, canEdit }: { projectId: number; canEdit: boolean }) {
  const toast = useToast();
  const state = useLoad(() => musicChoiceApi.project(projectId), [projectId]);
  const cost = useMusicCost(60);
  const [busy, setBusy] = useState<MusicChoice | "clear" | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function save(choice: MusicChoice | null) {
    if (choice !== null && choice === state.data?.own) return;
    setBusy(choice ?? "clear");
    setError(null);
    try {
      state.setData(await musicChoiceApi.setProject(projectId, choice));
      toast.success("Müzik varsayılanı kaydedildi", choice ? MUSIC_CHOICE_LABEL[choice] : "Sistem varsayılanı");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <Card
      title="Müzik (proje varsayılanı)"
      icon="music"
      description="Plan onaylandığında videoya müzik eklenip eklenmeyeceği. Kendi seçimi olmayan brief'ler bunu kullanır; brief ve plan kendi seçimiyle geçersiz kılabilir (F5b §11)."
    >
      {state.error ? (
        <ErrorBox message={musicLoadError(state.error)} onRetry={() => void state.reload()} />
      ) : !state.data ? (
        <Loading />
      ) : (
        <div className="space-y-3">
          <MusicChoicePicker
            own={state.data.own}
            effective={state.data.choice}
            inheritedFrom={state.data.source}
            onChange={(c) => void save(c)}
            onClear={() => void save(null)}
            clearLabel="Sistem varsayılanına dön"
            disabled={!canEdit || busy !== null}
            busy={busy}
            cost={cost}
          />
          {cost.estimate != null && <p className="text-[11px] text-slate-400">Tahmin 60 sn'lik video için; gerçek tahmin plan süresinden hesaplanır.</p>}
          <ErrorBox message={error} />
        </div>
      )}
    </Card>
  );
}

// ------------------------------------------------------------------------------------------ plan override + status

const REASON_TR: [RegExp, (m: RegExpExecArray) => string][] = [
  [/^music off$/, () => "Müzik kapalı."],
  [/^the user removed the music; not added again$/, () => "Müziği kullanıcı kaldırdı; yeniden eklenmedi. Eklemek için “Şimdi çalıştır”."],
  [/^a track placed by the user is kept$/, () => "Kullanıcının yerleştirdiği parça korundu."],
  [/^re-fitted the earlier track to the current timing$/, () => "Önceki parça yeni zamanlamaya yeniden oturtuldu (yeni harcama yok)."],
  [/^no licence-clean library track found$/, () => "Lisansı temiz bir kütüphane parçası bulunamadı."],
  [/^best library track \(score ([\d.]+)\)$/, (m) => `En iyi kütüphane parçası seçildi (puan ${m[1]}).`],
  [/^over the per-plan cap \$([\d.]+)/, (m) => `Plan başına harcama sınırı ($${m[1]}) aşılacağı için üretilmedi.`],
  [/^generated for this plan$/, () => "Bu plan için üretildi."],
];

export function autoMusicReason(reason: string | null | undefined): string | null {
  if (!reason) return null;
  for (const [re, fn] of REASON_TR) {
    const m = re.exec(reason);
    if (m) return fn(m);
  }
  return reason;
}

const STATUS_VIEW: Record<string, { label: string; tone: "neutral" | "info" | "success" | "warning" | "danger" | "accent" }> = {
  none: { label: "Henüz çalışmadı", tone: "neutral" },
  off: { label: "Müzik yok", tone: "neutral" },
  queued: { label: "Sırada", tone: "neutral" },
  running: { label: "Hazırlanıyor", tone: "info" },
  done: { label: "Yerleştirildi", tone: "success" },
  skipped: { label: "Atlandı", tone: "warning" },
  failed: { label: "Başarısız", tone: "danger" },
};

function statusView(st: AutoMusicState | null): { label: string; tone: (typeof STATUS_VIEW)[string]["tone"] } {
  if (!st) return STATUS_VIEW.none;
  if (st.status === "running") return { label: st.route === "ai" ? "Üretiliyor ve analiz ediliyor" : "Seçiliyor ve analiz ediliyor", tone: "info" };
  return STATUS_VIEW[st.status] ?? { label: st.status, tone: "neutral" };
}

/**
 * Plan-level override and the after-approval music job (status, reason, cost, library ranking). Polls while the job
 * is queued or running and refreshes the audio plan when it settles (the placed track then shows below).
 */
export function PlanMusicCard({
  plan,
  canEdit,
  onSettled,
}: {
  plan: PlanDetail;
  canEdit: boolean;
  onSettled: () => Promise<void> | void;
}) {
  const toast = useToast();
  const state = usePoll<PlanMusicChoice>(() => musicChoiceApi.plan(plan.plan_id), [plan.plan_id], (d) => isAutoMusicBusy(d.auto_music));
  const cost = useMusicCost(plan.total_sec ?? plan.target_sec);
  const [busy, setBusy] = useState<MusicChoice | "clear" | "run" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const d = state.data;
  const st = d?.auto_music ?? null;
  const running = isAutoMusicBusy(st);

  // Refresh the audio plan once the job settles (queued/running → done/skipped/failed).
  const wasBusy = useRef(false);
  useEffect(() => {
    if (running) wasBusy.current = true;
    else if (wasBusy.current) {
      wasBusy.current = false;
      void onSettled();
    }
  }, [running, onSettled]);

  async function act(key: MusicChoice | "clear" | "run", fn: () => Promise<unknown>, ok: string) {
    setBusy(key);
    setError(null);
    try {
      await fn();
      await state.reload();
      toast.success(ok);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  const approved = plan.status === "approved";
  const ready = plan.planning_status === "ready";

  return (
    <Card
      title="Müzik seçimi"
      icon="music"
      description="Plan onaylanınca seçime göre müzik otomatik eklenir: kütüphane parçasını kod sıralar, yapay zekâ seçiminde plana özel parça üretilir. Storyboard'u değiştirmez; onaylı planda yeni seçim hemen uygulanır."
      actions={
        d && <StatusBadge st={st} />
      }
    >
      {state.error && !d ? (
        <ErrorBox message={musicLoadError(state.error)} onRetry={() => void state.reload()} />
      ) : !d ? (
        <Loading />
      ) : (
        <div className="space-y-4">
          <MusicChoicePicker
            own={d.own}
            effective={d.choice}
            inheritedFrom={d.source}
            onChange={(c) =>
              c !== d.own &&
              void act(c, () => musicChoiceApi.setPlan(plan.plan_id, c), approved ? `Müzik: ${MUSIC_CHOICE_LABEL[c]} · uygulanıyor` : `Müzik: ${MUSIC_CHOICE_LABEL[c]}`)
            }
            onClear={() => void act("clear", () => musicChoiceApi.setPlan(plan.plan_id, null), "Plan seçimi kaldırıldı; brief/proje seçimi geçerli")}
            clearLabel="Brief'in seçimine dön"
            disabled={!canEdit || busy !== null || running}
            busy={busy === "run" ? null : busy}
            cost={cost}
            capUsd={d.max_usd_per_plan}
          />

          <AutoMusicDetails st={st} removed={d.music_removed_by_user} approved={approved} />

          {state.error && <ErrorBox message={state.error} />}
          <ErrorBox message={error} />

          {canEdit && (
            <div className="flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3">
              <Button
                size="sm"
                variant="secondary"
                icon="refresh"
                loading={busy === "run"}
                disabled={busy !== null || running || !ready || d.choice === "off"}
                title={d.choice === "off" ? "Müzik kapalı" : "Seçimi şimdi uygula (kaldırılan müziği de yeniden ekler)"}
                onClick={() => void act("run", () => musicChoiceApi.runNow(plan.plan_id), "Müzik işi sıraya alındı")}
              >
                Şimdi çalıştır
              </Button>
              <span className="text-xs text-slate-500">
                {approved
                  ? "Onaylı plan: seçim değişince iş kendiliğinden çalışır."
                  : "Plan onaylanınca kendiliğinden çalışır; render başlarsa müzik işini bekler."}
              </span>
            </div>
          )}
        </div>
      )}
    </Card>
  );
}

function StatusBadge({ st }: { st: AutoMusicState | null }) {
  const v = statusView(st);
  return (
    <Badge tone={v.tone} title={st?.status ?? "none"}>
      {isAutoMusicBusy(st) ? <Spinner className="h-3 w-3" /> : null}
      {v.label}
    </Badge>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="mt-0.5 text-sm text-slate-800">{children}</dd>
    </div>
  );
}

function AutoMusicDetails({ st, removed, approved }: { st: AutoMusicState | null; removed: boolean; approved: boolean }) {
  if (!st) {
    return (
      <p className="text-sm text-slate-500">
        {approved ? "Bu plan için müzik işi henüz çalışmadı." : "Müzik işi plan onaylanınca çalışır."}
        {removed && " Müziği daha önce kaldırdınız; onayla yeniden eklenmez."}
      </p>
    );
  }
  const reason = autoMusicReason(st.reason);
  const ranking = st.ranking ?? [];
  return (
    <div className="space-y-3">
      {st.status === "failed" ? (
        <ErrorBox message={`Müzik işi başarısız: ${st.error ?? "bilinmeyen hata"}`} />
      ) : (
        reason && (
          <p className={cx("text-sm", st.status === "skipped" ? "text-amber-800" : "text-slate-700")} title={st.reason ?? undefined}>
            {reason}
          </p>
        )
      )}
      <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Fact label="Yol">{st.route ? MUSIC_CHOICE_LABEL[st.route] : "–"}</Fact>
        <Fact label="Parça">
          {st.audio_file_id ? <span className="tabular-nums">Ses dosyası #{st.audio_file_id}</span> : "–"}
        </Fact>
        {st.route === "ai" ? (
          <Fact label="Harcama / tahmin">
            <span className="tabular-nums">
              {st.spent_usd != null ? usd(st.spent_usd) : "–"} / {st.estimate_usd != null ? usd(st.estimate_usd) : "–"}
            </span>
            {st.model && <span className="block truncate text-[11px] text-slate-400" title={st.model}>{st.model}</span>}
          </Fact>
        ) : (
          <Fact label="Kütüphane sorgusu">
            {st.query?.text ? (
              <span title={(st.query.moods ?? []).join(", ")}>
                {st.query.text}
                {st.query.target_bpm ? <span className="text-slate-400"> · {Math.round(st.query.target_bpm)} BPM</span> : null}
              </span>
            ) : (
              "–"
            )}
          </Fact>
        )}
        <Fact label="Son çalışma">{st.at ? formatDate(st.at) : "–"}</Fact>
      </dl>
      {ranking.length > 0 && (
        <Disclosure title={`Kütüphane sıralaması (kod) · ilk ${ranking.length}`}>
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs">
              <thead>
                <tr className="text-left text-slate-500">
                  <th className="py-1 pr-3 font-medium">Parça</th>
                  <th className="py-1 pr-3 font-medium">Puan</th>
                  <th className="py-1 pr-3 font-medium">Tempo · uzunluk · şekil · ruh hali · kaynak</th>
                  <th className="py-1 pr-3 font-medium">BPM</th>
                  <th className="py-1 pr-3 font-medium">Süre</th>
                  <th className="py-1 font-medium">Köken</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {ranking.map((r) => (
                  <tr key={r.audio_file_id} className={cx(r.audio_file_id === st.audio_file_id && "bg-emerald-50/60")}>
                    <td className="py-1 pr-3 tabular-nums">#{r.audio_file_id}</td>
                    <td className="py-1 pr-3 font-medium tabular-nums">{r.score.toFixed(3)}</td>
                    <td className="py-1 pr-3 tabular-nums text-slate-600">
                      {["tempo", "length", "shape", "mood", "source"].map((k) => (r.parts?.[k] != null ? r.parts[k].toFixed(2) : "–")).join(" · ")}
                    </td>
                    <td className="py-1 pr-3 tabular-nums">{r.bpm != null ? Math.round(r.bpm) : "–"}</td>
                    <td className="py-1 pr-3 tabular-nums">{r.duration != null ? `${r.duration.toFixed(1)} sn` : "–"}</td>
                    <td className="py-1">{r.origin ?? "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-[11px] text-slate-400">
            Puan ağırlıklı toplamdır (audio.json auto_music); model puan vermez. Ayrıntı: <Link href="/settings" className="text-indigo-700 hover:underline">Ayarlar</Link>.
          </p>
        </Disclosure>
      )}
    </div>
  );
}
