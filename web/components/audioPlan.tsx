"use client";

// Audio plan UI: AI audio plan (UC07 full, UC09), licensed music / sound effects and custom uploads (UC08),
// voiceover script edits (UC12), subtitles (C1). Only audio with a license record is used (R9).

import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { fmtNum, fmtSec } from "@/components/media";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  Checkbox,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  ProgressBar,
  Segmented,
  Select,
  Spinner,
  StatusPill,
  Table,
  Td,
  Textarea,
  Th,
  cx,
} from "@/components/ui";
import { errorMessage, type SettingsDocument } from "@/lib/api";
import {
  AUDIO_LICENSE_LABEL,
  AUDIO_MODE_LABEL,
  AUDIO_TYPE_LABEL,
  CLIP_ROLE_LABEL,
  SUBTITLE_SOURCE_LABEL,
  label,
  statusMeta,
  type Tone,
} from "@/lib/labels";
import {
  AUDIO_LICENSES,
  audioApi,
  isAudioBuilding,
  type AudioFileOut,
  type AudioItemRow,
  type AudioLicense,
  type BeatNote,
  type PlanAudio,
  type PlanDetail,
  type ReportAudio,
  type SubtitleSource,
  type TrackCandidate,
  type TrackSearchResult,
} from "@/lib/planApi";
import { VoiceoverDisclosureNote, VoiceoverStatus, voiceoverStatusMeta } from "./voiceover";

// ---------------------------------------------------------------------------------------------- helpers

export function LicenseBadge({ license }: { license: string | null | undefined }) {
  if (!license) {
    return (
      <Badge tone="danger" title="Lisans kaydı yok (R9)">
        lisans yok
      </Badge>
    );
  }
  const tone = license === "by" ? "warning" : license === "cc0" || license === "pdm" ? "success" : "neutral";
  return (
    <Badge tone={tone} title={AUDIO_LICENSE_LABEL[license] ?? license}>
      <Icon name="shield" className="h-3 w-3" />
      {license === "owned" ? "hak sahibi" : license.toUpperCase()}
    </Badge>
  );
}

const TYPE_COLORS: Record<string, string> = {
  music: "bg-teal-500",
  voiceover: "bg-fuchsia-500",
  sfx: "bg-orange-500",
};

function typeColor(t: string): string {
  return TYPE_COLORS[t] ?? "bg-slate-400";
}

function TypeDot({ type }: { type: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span className={cx("inline-block h-2.5 w-2.5 rounded-full", typeColor(type))} />
      {label(AUDIO_TYPE_LABEL, type)}
    </span>
  );
}

/** Items lane drawn under the slot timeline (same 0 → total scale). */
export function AudioLane({ items, total }: { items: AudioItemRow[]; total: number }) {
  if (items.length === 0) return null;
  const types = Array.from(new Set(items.map((i) => i.file.type)));
  const scale = Math.max(total, ...items.map((i) => i.end_time), 1e-6);
  return (
    <div className="mt-3 space-y-1.5 border-t border-slate-100 pt-3">
      {types.map((t) => (
        <div key={t} className="flex items-center gap-3">
          <span className="w-24 shrink-0 text-right text-xs font-medium text-slate-500">{label(AUDIO_TYPE_LABEL, t)}</span>
          <div className="relative h-4 flex-1 overflow-hidden rounded-md bg-slate-100 ring-1 ring-inset ring-slate-200">
            {items
              .filter((i) => i.file.type === t)
              .map((i) => (
                <div
                  key={i.audio_item_id}
                  title={`${label(AUDIO_TYPE_LABEL, t)} · ${fmtSec(i.start_time)}–${fmtSec(i.end_time)} sn · ${fmtNum(
                    i.level_db,
                    1,
                  )} dB · ${i.file.source ?? ""}`}
                  className={cx("absolute top-0 h-4 rounded-md opacity-80", typeColor(t))}
                  style={{
                    left: `${(i.start_time / scale) * 100}%`,
                    width: `${Math.max(0.5, ((i.end_time - i.start_time) / scale) * 100)}%`,
                  }}
                />
              ))}
          </div>
        </div>
      ))}
    </div>
  );
}

interface VoiceoverCfg {
  words_per_second_max: number;
  lead_in_sec: number;
}

function settingValue<T>(doc: SettingsDocument | null | undefined, key: string): T | null {
  const it = doc?.items?.[key];
  return it ? (it.value as T) : null;
}

function words(t: string): number {
  return (t.match(/\S+/g) ?? []).length;
}

/** Voiceover status is free text from the backend; the mapping lives in components/voiceover.tsx. */
function voiceoverMeta(status: string | null | undefined): { label: string; tone: Tone } {
  return voiceoverStatusMeta(status);
}

function VoiceoverBadge({ status }: { status: string | null | undefined }) {
  if (!status) return <span className="text-slate-400">–</span>;
  const m = voiceoverMeta(status);
  return (
    <Badge tone={m.tone} title={status}>
      {m.label}
    </Badge>
  );
}

function Facts({
  items,
  className,
}: {
  items: { label: ReactNode; value: ReactNode; title?: string }[];
  className?: string;
}) {
  return (
    <dl className={cx("grid gap-x-6 gap-y-4 text-sm", className)}>
      {items.map((it, i) => (
        <div key={i} title={it.title} className="min-w-0">
          <dt className="text-xs font-medium text-slate-500">{it.label}</dt>
          <dd className="mt-1 break-words text-slate-900">{it.value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Muted({ children, className }: { children: ReactNode; className?: string }) {
  return <p className={cx("text-sm text-slate-500", className)}>{children}</p>;
}

// ---------------------------------------------------------------------------------------------- panel

export function AudioPlanPanel({
  plan,
  audio,
  audioError,
  settings,
  token,
  canEdit,
  onChanged,
}: {
  plan: PlanDetail;
  audio: PlanAudio | null;
  audioError: string | null;
  settings: SettingsDocument | null;
  token: string | null;
  canEdit: boolean;
  onChanged: () => Promise<void>;
}) {
  const toast = useToast();
  const draft = plan.status === "draft";
  const building = isAudioBuilding(audio?.status);
  const editable = canEdit && draft && plan.planning_status === "ready" && !building;
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [beatNotes, setBeatNotes] = useState<BeatNote[] | null>(null);
  const [subSel, setSubSel] = useState<"auto" | SubtitleSource>("auto");

  async function act(key: string, fn: () => Promise<string | void>) {
    setBusy(key);
    setError(null);
    try {
      const m = await fn();
      if (m) toast.success(m);
      await onChanged();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  async function placeTrack(key: string, body: Parameters<typeof audioApi.useTrack>[1]) {
    await act(`track-${key}`, async () => {
      const r = await audioApi.useTrack(plan.plan_id, body);
      setBeatNotes(body.kind === "music" ? r.beat_align : null);
      return `Parça yerleştirildi (ses dosyası #${r.audio_file_id}).`;
    });
  }

  const slots = plan.sequences.flatMap((q) => q.slots.map((s) => ({ ...s, role: q.role })));
  const slotNumber = (slotId: number) => {
    const s = slots.find((x) => x.slot_id === slotId);
    return s ? `Slot ${s.index + 1}` : `Slot #${slotId}`;
  };
  const providers = audio?.providers ?? {};
  // providers.tts names the TTS provider in use (fal, else elevenlabs); usable only when its key is set.
  const ttsProvider = typeof providers.tts === "string" ? providers.tts : null;
  const ttsUsable = ttsProvider !== null && providers[ttsProvider] === true;

  if (!audio) {
    return (
      <Card title="Ses planı" icon="music">
        {audioError ? <ErrorBox message={audioError} /> : <Loading />}
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      {/* ---------------------------------------------------------------- status */}
      <Card
        title="Ses planı"
        icon="music"
        description="Müzik, ses efektleri, seslendirme ve altyazılar (UC07–UC09, UC12, C1). Yalnızca lisans kaydı olan ses kullanılır (R9)."
      >
        <div className="space-y-4">
          <ErrorBox message={audioError} />
          <Facts
            className="sm:grid-cols-2 lg:grid-cols-5"
            items={[
              { label: "Mod", value: label(AUDIO_MODE_LABEL, audio.mode), title: audio.mode },
              {
                label: "Ses kaynağı",
                value:
                  audio.source_audio === "original" || !audio.source_audio
                    ? "Orijinal ses"
                    : `Kullanıcı parçası (${audio.source_audio.split("/").pop()})`,
                title: audio.source_audio ?? undefined,
              },
              {
                label: "Ses yüksekliği hedefi",
                value: audio.lufs_target !== null ? <span className="tabular-nums">{fmtNum(audio.lufs_target)} LUFS</span> : "–",
              },
              {
                label: "AI ses planı",
                value: audio.status ? <StatusPill status={audio.status} /> : <span className="text-slate-400">Oluşturulmadı</span>,
              },
              { label: "Seslendirme", value: <VoiceoverBadge status={audio.voiceover?.status} /> },
            ]}
          />

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="mr-1 text-slate-500">Sağlayıcılar</span>
            {Object.entries(providers).map(([k, v]) => (
              <Badge key={k} tone={v ? "success" : "neutral"} title={v ? "API anahtarı tanımlı" : "API anahtarı tanımlı değil"}>
                <span className={cx("h-1.5 w-1.5 rounded-full", v ? "bg-emerald-500" : "bg-slate-400")} />
                {k} · {v ? "açık" : "kapalı"}
              </Badge>
            ))}
          </div>

          {audio.voiceover && (
            <VoiceoverStatus vo={audio.voiceover} slotNumber={slotNumber} />
          )}
          {!ttsUsable && (
            <Callout tone="warning" title={`Seslendirme sağlayıcısı kullanılamıyor (${ttsProvider ?? "tanımsız"}, E-4)`}>
              API anahtarı tanımlı değil: yalnızca seslendirme metni hazırlanır; ses üretilmez ve altyazılar orijinal sese döner.
            </Callout>
          )}
          {building && (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner className="h-4 w-4 text-indigo-600" />
              AI ses planı: {statusMeta(audio.status).label.toLocaleLowerCase("tr")}; her 3 sn'de bir yenileniyor…
            </div>
          )}
          {audio.status === "failed" && (
            <ErrorBox message={`AI ses planı oluşturulamadı: ${audio.error ?? "bilinmeyen hata"}`} />
          )}
          {canEdit && !draft && (
            <Callout tone="neutral">
              Ses düzenlemeleri yalnızca taslak planlarda yapılabilir; önce storyboard&apos;u yeniden açın (C4).
            </Callout>
          )}

          {canEdit && (
            <div className="flex flex-wrap items-end gap-3 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200">
              <Field label="Altyazı kaynağı" className="w-52">
                <Select value={subSel} onChange={(e) => setSubSel(e.target.value as typeof subSel)} disabled={!editable}>
                  <option value="auto">{SUBTITLE_SOURCE_LABEL.auto}</option>
                  <option value="voiceover">{SUBTITLE_SOURCE_LABEL.voiceover}</option>
                  <option value="original">{SUBTITLE_SOURCE_LABEL.original}</option>
                  <option value="none">{SUBTITLE_SOURCE_LABEL.none}</option>
                </Select>
              </Field>
              <Button
                icon={audio.status ? "refresh" : "sparkles"}
                loading={busy === "ai"}
                disabled={!editable || busy !== null}
                title="UC07 / UC09"
                onClick={() =>
                  void act("ai", async () => {
                    await audioApi.createAi(plan.plan_id, subSel);
                    return "AI ses planı sıraya alındı.";
                  })
                }
              >
                {busy === "ai" ? "Sıraya alınıyor…" : audio.status ? "AI ses planını yeniden oluştur" : "AI ses planı oluştur"}
              </Button>
              <p className="basis-full text-xs text-slate-500">
                Model müzik sorgusunu, ses efekti önerilerini ve seslendirme metnini hazırlar (UC07, UC09).
              </p>
            </div>
          )}

          <ErrorBox message={error} />
          {beatNotes && (
            <Callout tone="info" title="Vuruş hizalaması">
              {beatNotes.length === 0
                ? "Hiçbir kesim kaydırılmadı (zaten vuruşta ya da tolerans/şablon aralığı dışında)."
                : beatNotes.map((n) => `Kesim ${n.cut}: ${fmtSec(n.from)} → ${fmtSec(n.to)} sn`).join(" · ")}
            </Callout>
          )}
        </div>
      </Card>

      <ScriptEditor
        plan={plan}
        audio={audio}
        settings={settings}
        slots={slots}
        editable={editable && !!audio.script?.lines}
        onSaved={onChanged}
      />

      {/* ---------------------------------------------------------------- music */}
      <Card title="Müzik" icon="music" description="Telifsiz kütüphanelerden lisanslı parçalar (UC08).">
        {audio.music_search ? (
          <SearchBlock
            result={audio.music_search}
            label="Modelin müzik sorgusuna göre öneriler"
            renderAction={(c) => (
              <Button
                size="sm"
                variant="secondary"
                icon="plus"
                loading={busy === `track-${c.provider}-${c.external_id}`}
                disabled={!editable || busy !== null}
                onClick={() =>
                  void placeTrack(`${c.provider}-${c.external_id}`, {
                    provider: c.provider,
                    external_id: c.external_id,
                    kind: "music",
                    beat_align: true,
                  })
                }
              >
                {busy === `track-${c.provider}-${c.external_id}` ? "Yerleştiriliyor…" : "Bu parçayı kullan"}
              </Button>
            )}
          />
        ) : (
          <Muted>Henüz müzik araması yok; AI ses planını oluşturun ya da aşağıdan arayın.</Muted>
        )}
        <CustomSearch
          planId={plan.plan_id}
          result={audio.custom_search}
          editable={editable}
          busy={busy}
          slotCount={slots.length}
          onSearched={onChanged}
          onUse={(c, kind, slot) =>
            void placeTrack(`${c.provider}-${c.external_id}`, {
              provider: c.provider,
              external_id: c.external_id,
              kind,
              slot_number: kind === "sfx" ? slot : undefined,
              beat_align: true,
            })
          }
        />
      </Card>

      {/* ---------------------------------------------------------------- sfx */}
      <Card title="Ses efektleri" icon="sparkles" description="Modelin slot bazında önerdiği efekt sorguları (UC08).">
        {audio.sfx_search && audio.sfx_search.length > 0 ? (
          <div className="space-y-6">
            {audio.sfx_search.map((sx, i) => (
              <SearchBlock
                key={i}
                result={sx}
                label={`Slot ${sx.slot}`}
                renderAction={(c) => (
                  <Button
                    size="sm"
                    variant="secondary"
                    icon="plus"
                    loading={busy === `track-${c.provider}-${c.external_id}`}
                    disabled={!editable || busy !== null}
                    onClick={() =>
                      void placeTrack(`${c.provider}-${c.external_id}`, {
                        provider: c.provider,
                        external_id: c.external_id,
                        kind: "sfx",
                        slot_number: sx.slot,
                      })
                    }
                  >
                    Slot {sx.slot} için kullan
                  </Button>
                )}
              />
            ))}
          </div>
        ) : (
          <Muted>Ses efekti önerisi yok.</Muted>
        )}
      </Card>

      {/* ---------------------------------------------------------------- uploads / library */}
      <Card
        title="Kendi müzik ve efektleriniz"
        icon="upload"
        description="Yüklenen her dosya bir lisans kaydı taşır; kayıt olmadan ses kullanılmaz (UC08, R9)."
      >
        <AudioLibrary
          editable={editable}
          canUpload={canEdit}
          busy={busy}
          slotCount={slots.length}
          onUse={(f, slot) =>
            void placeTrack(`file-${f.audio_file_id}`, {
              audio_file_id: f.audio_file_id,
              kind: f.type === "sfx" ? "sfx" : "music",
              slot_number: f.type === "sfx" ? slot : undefined,
              beat_align: true,
            })
          }
        />
      </Card>

      {/* ---------------------------------------------------------------- items */}
      <Card
        title="Ses öğeleri"
        icon="layers"
        description="Render'a girecek müzik, efekt ve seslendirme parçaları; kaynak, lisans ve atıf ile."
        bodyClassName={audio.items.length > 0 ? "p-0" : undefined}
      >
        <ItemsTable
          items={audio.items}
          editable={editable}
          busy={busy}
          onRemove={(id) =>
            void act(`rm-${id}`, async () => {
              await audioApi.removeItem(plan.plan_id, id);
              return `Öğe #${id} kaldırıldı.`;
            })
          }
        />
      </Card>

      {/* ---------------------------------------------------------------- subtitles */}
      <Card title="Altyazılar" icon="file" description="Videoya gömülecek altyazının kaynağı (C1).">
        <Subtitles plan={plan} audio={audio} token={token} editable={editable} onSaved={onChanged} />
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- UC12 script

type SlotWithRole = PlanDetail["sequences"][number]["slots"][number] & { role: string };

function ScriptEditor({
  plan,
  audio,
  settings,
  slots,
  editable,
  onSaved,
}: {
  plan: PlanDetail;
  audio: PlanAudio;
  settings: SettingsDocument | null;
  slots: SlotWithRole[];
  editable: boolean;
  onSaved: () => Promise<void>;
}) {
  const toast = useToast();
  const sc = audio.script ?? {};
  const vo = settingValue<VoiceoverCfg>(settings, "voiceover");
  const voicedRoles = settingValue<string[]>(settings, "voiceover_roles") ?? [];
  const current: Record<number, string> = {};
  for (const ln of sc.lines ?? []) current[ln.slot_id] = ln.text;
  const [draft, setDraft] = useState<Record<number, string>>(current);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const key = JSON.stringify(sc.lines ?? []);
  useEffect(() => {
    const m: Record<number, string> = {};
    for (const ln of (JSON.parse(key) as { slot_id: number; text: string }[])) m[ln.slot_id] = ln.text;
    setDraft(m);
  }, [key]);

  const voiced = slots.filter((s) => voicedRoles.includes(s.role) || s.slot_id in current);
  const limit = (length: number) => (vo ? Math.max(0, Math.floor((length - vo.lead_in_sec) * vo.words_per_second_max)) : null);
  const changed = Object.fromEntries(
    Object.entries(draft).filter(([sid, t]) => (current[Number(sid)] ?? "") !== t.trim()),
  ) as Record<number, string>;
  const changedCount = Object.keys(changed).length;

  async function save() {
    setBusy(true);
    setError(null);
    try {
      const r = await audioApi.editScript(plan.plan_id, changed);
      toast.success(
        "Seslendirme metni kaydedildi",
        `UC12 · Seslendirme: ${voiceoverMeta(r.voiceover?.status).label}${r.voiceover?.status ? ` (${r.voiceover.status})` : ""}`,
      );
      await onSaved();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card
      title="Seslendirme metni"
      icon="mic"
      description="Slot başına seslendirme satırları (UC09, UC12). Kelime sınırı ayarlardan hesaplanır."
      actions={
        editable && sc.lines ? (
          <Button size="sm" icon="check" loading={busy} disabled={busy || changedCount === 0} onClick={() => void save()}>
            {busy ? "Kaydediliyor…" : changedCount > 0 ? `Metni kaydet (${changedCount} değişiklik)` : "Metni kaydet"}
          </Button>
        ) : undefined
      }
    >
      {!sc.lines ? (
        <EmptyState
          icon="mic"
          title="Henüz seslendirme metni yok"
          description="Önce AI ses planını oluşturun."
          className="py-8"
        />
      ) : (
        <div className="space-y-4">
          <Facts
            className="rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200 sm:grid-cols-2 lg:grid-cols-4"
            items={[
              { label: "Model sürümü", value: <span className="font-mono text-xs">{sc.model_version ?? "–"}</span> },
              { label: "Talimat", value: <span className="font-mono text-xs">{sc.instruction ?? "–"}</span> },
              {
                label: "Düzeltme turu",
                value: (
                  <span className="inline-flex flex-wrap items-center gap-1.5">
                    <span className="tabular-nums">{sc.correction_rounds ?? "–"}</span>
                    {sc.fallback_used && <Badge tone="warning">yedek model</Badge>}
                  </span>
                ),
              },
              {
                label: "Müzik sorgusu / tempo",
                value: (
                  <>
                    {sc.music_query ?? "–"}
                    {sc.tempo_bpm && sc.tempo_bpm.length > 0 ? (
                      <span className="text-slate-500"> · {sc.tempo_bpm.join("–")} BPM</span>
                    ) : null}
                  </>
                ),
              },
            ]}
          />
          {(sc.remaining_errors ?? []).length > 0 && (
            <Callout tone="warning" title="Düzeltme sonrası kalan hatalar">
              <ul className="list-disc space-y-0.5 pl-5">
                {(sc.remaining_errors ?? []).map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            </Callout>
          )}
          {vo && (
            <p className="flex items-start gap-2 text-xs leading-relaxed text-slate-500">
              <Icon name="info" className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>
                Slot başına kelime sınırı = taban((uzunluk − {fmtNum(vo.lead_in_sec)} sn giriş payı) ×{" "}
                {fmtNum(vo.words_per_second_max)} kelime/sn) · kaynak: {settings?.items?.voiceover?.source ?? "–"}.
                Seslendirilen roller: {voicedRoles.map((r) => label(CLIP_ROLE_LABEL, r)).join(", ") || "–"}.
              </span>
            </p>
          )}
          {voiced.length === 0 ? (
            <Muted className="py-4 text-center">Seslendirilecek slot yok.</Muted>
          ) : (
            <ul className="divide-y divide-slate-100 rounded-lg ring-1 ring-slate-200">
              {voiced.map((s) => {
                const text = draft[s.slot_id] ?? "";
                const lim = limit(s.length);
                const over = lim !== null && words(text) > lim;
                return (
                  <li key={s.slot_id} className="grid gap-3 px-4 py-3 sm:grid-cols-12">
                    <div className="text-sm sm:col-span-3 lg:col-span-2">
                      <div className="font-medium text-slate-900">Slot {s.index + 1}</div>
                      <div className="text-xs text-slate-500">
                        {label(CLIP_ROLE_LABEL, s.role)} · <span className="tabular-nums">{fmtSec(s.length)} sn</span>
                      </div>
                    </div>
                    <div className="sm:col-span-9 lg:col-span-10">
                      {editable ? (
                        <Textarea
                          rows={2}
                          value={text}
                          onChange={(e) => setDraft((d) => ({ ...d, [s.slot_id]: e.target.value }))}
                          className={cx(over && "ring-rose-400 focus:ring-rose-500")}
                        />
                      ) : (
                        <p className="text-sm text-slate-800">{text || <span className="text-slate-400">(satır yok)</span>}</p>
                      )}
                      <div className={cx("mt-1 text-xs tabular-nums", over ? "font-medium text-rose-700" : "text-slate-500")}>
                        {words(text)} / {lim ?? "?"} kelime{over ? " · sınır aşıldı" : ""}
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
          <ErrorBox message={error} />
        </div>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------------------------------------- UC08 search

function providerText(name: string, status: string): string {
  if (status.startsWith("ok")) {
    const rest = status.slice(2).trim();
    return rest ? `${name} ${rest}` : name;
  }
  if (status.startsWith("error")) return `${name}: hata`;
  if (status === "disabled") return `${name}: kapalı`;
  return `${name}: ${status}`;
}

function ProviderStatus({ status }: { status: Record<string, string> }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      {Object.entries(status).map(([k, v]) => (
        <Badge key={k} tone={v.startsWith("ok") ? "success" : v.startsWith("error") ? "danger" : "neutral"} title={v}>
          {providerText(k, v)}
        </Badge>
      ))}
    </span>
  );
}

function CandidateRow({ c, action }: { c: TrackCandidate; action: ReactNode }) {
  return (
    <li className="flex flex-wrap items-start justify-between gap-3 py-3">
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-slate-900">{c.title}</span>
          <LicenseBadge license={c.license} />
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
          <span>{c.provider}</span>
          <span className="inline-flex items-center gap-1 tabular-nums">
            <Icon name="clock" className="h-3 w-3" />
            {c.duration_sec !== null ? `${fmtSec(c.duration_sec, 1)} sn` : "–"}
          </span>
          {c.landing_url && (
            <a
              href={c.landing_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-indigo-700 hover:underline"
            >
              Sayfa <Icon name="external" className="h-3 w-3" />
            </a>
          )}
          {c.license_url && (
            <a
              href={c.license_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-indigo-700 hover:underline"
            >
              Lisans <Icon name="external" className="h-3 w-3" />
            </a>
          )}
        </div>
        <div className="mt-1 text-xs text-slate-600">{c.attribution_text}</div>
      </div>
      <div className="shrink-0">{action}</div>
    </li>
  );
}

function SearchBlock({
  result,
  label: blockLabel,
  renderAction,
}: {
  result: TrackSearchResult;
  label: string;
  renderAction: (c: TrackCandidate) => ReactNode;
}) {
  return (
    <div>
      <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
        <span className="text-sm font-semibold text-slate-800">{blockLabel}</span>
        <span className="text-slate-500">Sorgu: “{result.query}”</span>
        <ProviderStatus status={result.status ?? {}} />
      </div>
      {result.candidates.length === 0 ? (
        <Muted className="py-2">Aday bulunamadı.</Muted>
      ) : (
        <ul className="divide-y divide-slate-100">
          {result.candidates.map((c) => (
            <CandidateRow key={`${c.provider}-${c.external_id}`} c={c} action={renderAction(c)} />
          ))}
        </ul>
      )}
    </div>
  );
}

function SlotSelect({ value, onChange, count, disabled }: { value: number; onChange: (n: number) => void; count: number; disabled?: boolean }) {
  return (
    <Select value={value} onChange={(e) => onChange(Number(e.target.value))} disabled={disabled} className="w-28 py-1 text-xs">
      {Array.from({ length: count }, (_, i) => (
        <option key={i} value={i + 1}>
          Slot {i + 1}
        </option>
      ))}
    </Select>
  );
}

function CustomSearch({
  planId,
  result,
  editable,
  busy,
  slotCount,
  onSearched,
  onUse,
}: {
  planId: number;
  result: TrackSearchResult | null;
  editable: boolean;
  busy: string | null;
  slotCount: number;
  onSearched: () => Promise<void>;
  onUse: (c: TrackCandidate, kind: "music" | "sfx", slot: number) => void;
}) {
  const [q, setQ] = useState("");
  const [category, setCategory] = useState<"music" | "sound_effect">("music");
  const [slot, setSlot] = useState(1);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    setSearching(true);
    setError(null);
    try {
      await audioApi.search(planId, q.trim(), category);
      await onSearched();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSearching(false);
    }
  }

  const resultCategory = result?.candidates?.[0]?.category;
  const kind: "music" | "sfx" =
    resultCategory === "sound_effect" || resultCategory === "sfx" || (!resultCategory && category === "sound_effect") ? "sfx" : "music";
  return (
    <div className="mt-5 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200">
      <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-800">
        <Icon name="search" className="h-4 w-4 text-slate-400" />
        Kütüphanelerde ara
      </div>
      <form onSubmit={(e) => void submit(e)} className="flex flex-wrap items-end gap-3">
        <Field label="Telifsiz kütüphanelerde ara" className="min-w-[14rem] flex-1">
          <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="ör. enerjik elektronik" disabled={!editable} />
        </Field>
        <div className="pb-0.5">
          <Segmented
            value={category}
            onChange={setCategory}
            disabled={!editable}
            options={[
              { value: "music", label: "Müzik" },
              { value: "sound_effect", label: "Ses efekti" },
            ]}
          />
        </div>
        <Button type="submit" icon="search" loading={searching} disabled={!editable || searching || !q.trim()}>
          {searching ? "Aranıyor…" : "Ara"}
        </Button>
      </form>
      <p className="mt-2 text-xs text-slate-500">
        Yalnızca ticari kullanıma izin veren lisanslar (cc0, by, pdm) listelenir (R9).
      </p>
      {error && (
        <div className="mt-3">
          <ErrorBox message={error} />
        </div>
      )}
      {result && (
        <div className="mt-4 border-t border-slate-200 pt-4">
          {kind === "sfx" && (
            <div className="mb-2 flex items-center gap-2 text-xs text-slate-600">
              Ses efektini yerleştir: <SlotSelect value={slot} onChange={setSlot} count={slotCount} disabled={!editable} />
            </div>
          )}
          <SearchBlock
            result={result}
            label="Özel arama"
            renderAction={(c) => (
              <Button size="sm" variant="secondary" icon="plus" disabled={!editable || busy !== null} onClick={() => onUse(c, kind, slot)}>
                {kind === "sfx" ? `Slot ${slot} için kullan` : "Bu parçayı kullan"}
              </Button>
            )}
          />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- uploads

function AudioLibrary({
  editable,
  canUpload,
  busy,
  slotCount,
  onUse,
}: {
  editable: boolean;
  canUpload: boolean;
  busy: string | null;
  slotCount: number;
  onUse: (f: AudioFileOut, slot: number) => void;
}) {
  const toast = useToast();
  const [files, setFiles] = useState<AudioFileOut[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [kind, setKind] = useState<"music" | "sfx">("music");
  const [license, setLicense] = useState<AudioLicense>("cc0");
  const [attribution, setAttribution] = useState("");
  const [source, setSource] = useState("");
  const [rights, setRights] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [slot, setSlot] = useState(1);
  const [formKey, setFormKey] = useState(0);

  async function load() {
    try {
      setFiles(await audioApi.files());
      setListError(null);
    } catch (e) {
      setListError(errorMessage(e));
    }
  }
  useEffect(() => {
    void load();
  }, []);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!file) return setError("Bir ses dosyası seçin.");
    if (license === "owned" && !rights) return setError("Bu sesin haklarının size ait olduğunu onaylayın (R9).");
    if (license === "by" && !attribution.trim()) return setError("CC BY lisansı için atıf metni gerekli.");
    setProgress(0);
    try {
      const af = await audioApi.upload(
        { kind, license, attribution_text: attribution.trim() || undefined, rights_confirmed: rights, source: source.trim() || undefined, file },
        setProgress,
      );
      toast.success("Ses dosyası yüklendi", `Ses dosyası #${af.audio_file_id} kütüphaneye eklendi.`);
      setFile(null);
      setRights(false);
      setAttribution("");
      setSource("");
      setFormKey((k) => k + 1);
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  const usable = (files ?? []).filter((f) => f.type === "music" || f.type === "sfx");
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      {canUpload ? (
        <form
          key={formKey}
          onSubmit={(e) => void submit(e)}
          className="space-y-4 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200"
        >
          <div className="text-sm font-semibold text-slate-800">Ses dosyası yükle</div>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Tür">
              <Select value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
                <option value="music">{AUDIO_TYPE_LABEL.music}</option>
                <option value="sfx">{AUDIO_TYPE_LABEL.sfx}</option>
              </Select>
            </Field>
            <Field label="Lisans">
              <Select value={license} onChange={(e) => setLicense(e.target.value as AudioLicense)}>
                {AUDIO_LICENSES.map((l) => (
                  <option key={l} value={l}>
                    {AUDIO_LICENSE_LABEL[l] ?? l}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Field label="Atıf metni" required={license === "by"} hint={license === "by" ? "CC BY için zorunlu." : "İsteğe bağlı."}>
            <Input value={attribution} onChange={(e) => setAttribution(e.target.value)} />
          </Field>
          <Field label="Kaynak" hint="İsteğe bağlı. Dosyanın geldiği yer, ör. bir URL ya da sağlayıcı.">
            <Input value={source} onChange={(e) => setSource(e.target.value)} />
          </Field>
          <Field label="Ses dosyası" hint=".mp3 .wav .m4a .aac .flac .ogg">
            <input
              type="file"
              accept=".mp3,.wav,.m4a,.aac,.flac,.ogg,audio/*"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="block w-full text-sm text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-white file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-slate-700 file:shadow-sm file:ring-1 file:ring-inset file:ring-slate-300 hover:file:bg-slate-50"
            />
          </Field>
          <Checkbox
            checked={rights}
            onChange={setRights}
            label="Lisans kaydının doğru olduğunu ve sesin reklamlarda kullanılabileceğini onaylıyorum"
            hint="“Haklar bize ait” lisansı için zorunlu (R9)."
          />
          {progress !== null && <ProgressBar value={progress} />}
          <Button type="submit" icon="upload" loading={progress !== null}>
            {progress !== null ? `Yükleniyor… %${Math.round(progress * 100)}` : "Ses kütüphanesine yükle"}
          </Button>
          <ErrorBox message={error} />
        </form>
      ) : (
        <div className="flex items-center gap-2 rounded-lg bg-slate-50 p-4 text-sm text-slate-500 ring-1 ring-inset ring-slate-200">
          <Icon name="lock" className="h-4 w-4" />
          Salt okunur.
        </div>
      )}
      <div>
        <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-slate-600">
          <span className="text-sm font-semibold text-slate-800">Ses kütüphanesi</span>
          {files !== null && <Badge>{usable.length}</Badge>}
          {usable.some((f) => f.type === "sfx") && (
            <span className="ml-auto inline-flex items-center gap-2">
              Ses efektleri için: <SlotSelect value={slot} onChange={setSlot} count={slotCount} disabled={!editable} />
            </span>
          )}
        </div>
        <ErrorBox message={listError} />
        {files === null ? (
          listError ? null : <Loading />
        ) : usable.length === 0 ? (
          <EmptyState icon="music" title="Kütüphanede henüz müzik ya da ses efekti yok" className="py-8" />
        ) : (
          <ul className="max-h-96 divide-y divide-slate-100 overflow-y-auto rounded-lg ring-1 ring-slate-200">
            {usable.map((f) => (
              <li key={f.audio_file_id} className="flex items-start justify-between gap-3 px-3 py-2.5">
                <div className="min-w-0 text-xs">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-sm font-medium text-slate-900">#{f.audio_file_id}</span>
                    <Badge>
                      <TypeDot type={f.type} />
                    </Badge>
                    <LicenseBadge license={f.license} />
                    {f.bpm ? <span className="tabular-nums text-slate-500">{fmtNum(f.bpm, 1)} BPM</span> : null}
                  </div>
                  <div className="mt-0.5 truncate text-slate-600" title={f.source ?? ""}>
                    {f.source ?? "–"}
                  </div>
                  {f.attribution_text && <div className="text-slate-500">{f.attribution_text}</div>}
                </div>
                <Button size="xs" variant="secondary" disabled={!editable || busy !== null} onClick={() => onUse(f, slot)}>
                  {f.type === "sfx" ? `Slot ${slot} için kullan` : "Kullan"}
                </Button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- items

function ItemsTable({
  items,
  editable,
  busy,
  onRemove,
}: {
  items: AudioItemRow[];
  editable: boolean;
  busy: string | null;
  onRemove: (id: number) => void;
}) {
  if (items.length === 0) return <Muted>Henüz ses öğesi yok (orijinal ses kullanılır).</Muted>;
  return (
    <Table className="rounded-none shadow-none ring-0">
      <thead>
        <tr>
          <Th>Tür</Th>
          <Th>Başlangıç–bitiş (sn)</Th>
          <Th>Seviye (dB)</Th>
          <Th>Kaynak</Th>
          <Th>Lisans</Th>
          <Th>Atıf</Th>
          <Th />
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {items.map((i) => (
          <tr key={i.audio_item_id} className="hover:bg-slate-50/60">
            <Td>
              <TypeDot type={i.file.type} />
            </Td>
            <Td className="whitespace-nowrap tabular-nums">
              {fmtSec(i.start_time)}–{fmtSec(i.end_time)}
            </Td>
            <Td className="tabular-nums">{fmtNum(i.level_db, 1)}</Td>
            <Td className="max-w-[14rem] truncate text-xs">
              <span title={i.file.source ?? ""}>{i.file.source ?? "–"}</span>
            </Td>
            <Td>
              <LicenseBadge license={i.file.license} />
            </Td>
            <Td className="text-xs text-slate-600">{i.file.attribution_text ?? "–"}</Td>
            <Td className="text-right">
              {editable && (
                <Button size="xs" variant="ghost" icon="trash" disabled={busy !== null} onClick={() => onRemove(i.audio_item_id)}>
                  Kaldır
                </Button>
              )}
            </Td>
          </tr>
        ))}
      </tbody>
    </Table>
  );
}

// ---------------------------------------------------------------------------------------------- C1 subtitles

function Subtitles({
  plan,
  audio,
  token,
  editable,
  onSaved,
}: {
  plan: PlanDetail;
  audio: PlanAudio;
  token: string | null;
  editable: boolean;
  onSaved: () => Promise<void>;
}) {
  const toast = useToast();
  const [src, setSrc] = useState<SubtitleSource>(audio.subtitle_source ?? "none");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setSrc(audio.subtitle_source ?? "none"), [audio.subtitle_source]);
  const cues = audio.subtitles?.cues ?? [];

  async function save() {
    setBusy(true);
    setError(null);
    try {
      await audioApi.setSubtitleSource(plan.plan_id, src);
      toast.success("Altyazı kaynağı kaydedildi", label(SUBTITLE_SOURCE_LABEL, src));
      await onSaved();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <Field label="Altyazı kaynağı" className="w-52">
          <Select value={src} onChange={(e) => setSrc(e.target.value as SubtitleSource)} disabled={!editable}>
            <option value="voiceover">{SUBTITLE_SOURCE_LABEL.voiceover}</option>
            <option value="original">{SUBTITLE_SOURCE_LABEL.original}</option>
            <option value="none">{SUBTITLE_SOURCE_LABEL.none}</option>
          </Select>
        </Field>
        {editable && (
          <Button
            icon="check"
            loading={busy}
            disabled={busy || src === (audio.subtitle_source ?? "none")}
            onClick={() => void save()}
          >
            {busy ? "Kaydediliyor…" : "Kaydet"}
          </Button>
        )}
        <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
          <span>
            Şu an: <span className="font-medium text-slate-700">{label(SUBTITLE_SOURCE_LABEL, audio.subtitle_source)}</span>
            {audio.subtitles
              ? ` · ${label(SUBTITLE_SOURCE_LABEL, audio.subtitles.source)} kaynaklı ${cues.length} satır`
              : ""}
          </span>
          {audio.subtitles && token && (
            <a
              href={audioApi.srtUrl(plan.plan_id, token)}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-indigo-700 hover:underline"
            >
              subtitles.srt <Icon name="external" className="h-3 w-3" />
            </a>
          )}
        </div>
      </div>
      <p className="flex items-start gap-2 text-xs leading-relaxed text-slate-500">
        <Icon name="info" className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        “Orijinal ses” altyazıları render edilen videodan yazıya dökülür ve render sırasında videoya gömülür (UC13).
      </p>
      <ErrorBox message={error} />
      {cues.length > 0 && (
        <div className="max-h-72 overflow-y-auto rounded-xl">
          <Table>
            <thead>
              <tr>
                <Th>Başlangıç</Th>
                <Th>Bitiş</Th>
                <Th>Metin</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {cues.map((c, i) => (
                <tr key={i}>
                  <Td className="tabular-nums">{fmtSec(c.start)}</Td>
                  <Td className="tabular-nums">{fmtSec(c.end)}</Td>
                  <Td className="whitespace-pre-line">{c.text}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- creative page

/** Audio section of the edit report (R8, R9): sources with license and attribution. */
export function AudioReportCard({ audio }: { audio: ReportAudio }) {
  const items = audio.items ?? [];
  const lines = audio.voiceover_script ?? [];
  return (
    <Card
      title="Ses ve lisanslar"
      icon="music"
      description="Render'da kullanılan her ses parçası kaynağı, lisansı ve atfıyla (R8, R9)."
      className="mb-6"
      bodyClassName="p-0"
    >
      <div className="px-5 py-4">
        <Facts
          className="sm:grid-cols-2 lg:grid-cols-4"
          items={[
            { label: "Mod", value: audio.mode ? label(AUDIO_MODE_LABEL, audio.mode) : "–", title: audio.mode ?? undefined },
            {
              label: "Ses kaynağı",
              value: audio.source_audio === "original" ? "Orijinal ses" : audio.source_audio ?? "–",
              title: audio.source_audio ?? undefined,
            },
            {
              label: "Ses yüksekliği hedefi",
              value:
                audio.lufs_target !== null && audio.lufs_target !== undefined ? (
                  <span className="tabular-nums">{fmtNum(audio.lufs_target)} LUFS</span>
                ) : (
                  "–"
                ),
            },
            {
              label: "Altyazılar",
              value: audio.subtitles
                ? `${label(SUBTITLE_SOURCE_LABEL, audio.subtitles.source)} · ${audio.subtitles.cues} satır`
                : "Yok",
            },
          ]}
        />
      </div>
      {audio.mix?.voiceover && (
        <div className="border-t border-slate-100 px-5 py-4">
          <VoiceoverDisclosureNote d={audio.mix.voiceover} />
        </div>
      )}
      {lines.length > 0 && (
        <div className="border-t border-slate-100 px-5 py-4">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-slate-500">
            <Icon name="mic" className="h-3.5 w-3.5" />
            Seslendirme metni
          </div>
          <ul className="space-y-1 text-sm">
            {lines.map((l) => (
              <li key={l.slot_id} className="flex gap-2">
                <span className="w-14 shrink-0 text-xs leading-5 text-slate-500">Slot {l.slot}</span>
                <span className="text-slate-800">{l.text || <span className="text-slate-400">–</span>}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="border-t border-slate-100">
        {items.length === 0 ? (
          <Muted className="px-5 py-4">Ses öğesi yok (yalnızca orijinal ses).</Muted>
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Tür</Th>
                <Th>Başlangıç–bitiş (sn)</Th>
                <Th>Seviye (dB)</Th>
                <Th>Kaynak</Th>
                <Th>Lisans</Th>
                <Th>Atıf</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {items.map((i, k) => (
                <tr key={k}>
                  <Td>
                    <TypeDot type={i.type} />
                  </Td>
                  <Td className="whitespace-nowrap tabular-nums">
                    {fmtSec(i.start)}–{fmtSec(i.end)}
                  </Td>
                  <Td className="tabular-nums">{fmtNum(i.level_db, 1)}</Td>
                  <Td className="text-xs">{i.source ?? "–"}</Td>
                  <Td>
                    <LicenseBadge license={i.license} />
                  </Td>
                  <Td className="text-xs text-slate-600">{i.attribution ?? "–"}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </div>
    </Card>
  );
}
