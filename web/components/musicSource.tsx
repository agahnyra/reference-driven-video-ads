"use client";

// Music source (library / upload / Fal.AI generation), the code's music edit decision and voiceover details.
// Contract: backend/app/api/audio_routes.py, p4_planning/audio/service.py.
// Licence and attribution are shown next to every track (R9); competitor media never appears here.
// The music edit (cut, loop, fades, where the peak lands) is a code decision and is read-only.

import { useEffect, useState } from "react";
import { LicenseBadge } from "@/components/audioPlan";
import { useToast } from "@/components/toast";
import { Badge, Button, Callout, Card, Disclosure, ErrorBox, Segmented, Select, Spinner, Table, Td, Th, cx } from "@/components/ui";
import { errorMessage } from "@/lib/api";
import { audioApi, type AudioModels, type MusicLibraryRow, type PlanAudio, type PlanDetail } from "@/lib/planApi";
import { useLoad, usePoll } from "@/lib/useLoad";

type Source = "library" | "upload" | "generate";
const SOURCE_LABEL: Record<string, string> = { library: "Kütüphane", upload: "Yükle", generate: "AI ile üret" };
const ORIGIN_META: Record<string, { label: string; tone: "neutral" | "info" | "accent" }> = {
  library: { label: "Kütüphane", tone: "neutral" },
  upload: { label: "Yüklendi", tone: "info" },
  generated: { label: "AI ile üretildi (fal.ai)", tone: "accent" },
};
const GEN_STATUS: Record<string, string> = { queued: "Kuyrukta", generating: "Üretiliyor", done: "Tamamlandı", failed: "Başarısız" };

const sec = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "–" : `${v.toFixed(d)} sn`);

export function MusicSourcePanel({
  plan,
  audio,
  token,
  canEdit,
  onChanged,
}: {
  plan: PlanDetail;
  audio: PlanAudio | null;
  token: string | null;
  canEdit: boolean;
  onChanged: () => void | Promise<void>;
}) {
  const models = useLoad<AudioModels>(() => audioApi.models(), []);
  const sources = (models.data?.music_sources ?? ["library", "upload", "generate"]) as Source[];
  const [source, setSource] = useState<Source>("library");
  const editable = canEdit && plan.status === "draft";

  return (
    <div className="space-y-6">
      <Card
        title="Müzik kaynağı"
        icon="music"
        description="Kütüphaneden bir parça seçin, kendi parçanızı yükleyin ya da storyboard'a göre AI ile üretin. Kesim ve yerleşimi kod yapar."
        actions={<Segmented size="sm" value={source} onChange={setSource} options={sources.map((s) => ({ value: s, label: SOURCE_LABEL[s] ?? s }))} />}
      >
        <ErrorBox message={models.error} />
        {source === "library" && <LibraryTab plan={plan} token={token} editable={editable} onChanged={onChanged} />}
        {source === "upload" && (
          <Callout tone="info" title="Kendi parçanız">
            Yükleme yukarıdaki &quot;Kendi müzik ve efektleriniz&quot; kartından yapılır (lisans: CC0, CC BY, PDM ya da haklar bize ait). CC BY için
            atıf metni zorunludur, &quot;haklar bize ait&quot; için hak onayı istenir. Yüklenen parça analiz edilip Kütüphane sekmesinde görünür.
          </Callout>
        )}
        {source === "generate" && <GenerateTab plan={plan} models={models.data} editable={editable} onChanged={onChanged} />}
      </Card>

      {audio?.music_edit && <MusicEditCard audio={audio} plan={plan} token={token} />}
      {audio?.voiceover && (audio.voiceover.provider || (audio.voiceover.slot_fit?.length ?? 0) > 0 || (audio.voiceover.overruns?.length ?? 0) > 0) && (
        <VoiceoverCard audio={audio} />
      )}
    </div>
  );
}

function LibraryTab({ plan, token, editable, onChanged }: { plan: PlanDetail; token: string | null; editable: boolean; onChanged: () => void | Promise<void> }) {
  const toast = useToast();
  const lib = useLoad<MusicLibraryRow[]>(() => audioApi.musicLibrary(), []);
  const [busy, setBusy] = useState<number | null>(null);
  const [playing, setPlaying] = useState<number | null>(null);

  async function use(row: MusicLibraryRow) {
    setBusy(row.audio_file_id);
    try {
      await audioApi.useTrack(plan.plan_id, { audio_file_id: row.audio_file_id, kind: "music" });
      toast.success("Müzik yerleştirildi", `Parça #${row.audio_file_id}; kesim ve zirve hizalaması kodla yapılır.`);
      await onChanged();
    } catch (e) {
      toast.error("Parça kullanılamadı", errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  async function analyze(row: MusicLibraryRow) {
    try {
      await audioApi.analyze(row.audio_file_id, plan.plan_id);
      toast.info("Analiz kuyruğa alındı", `Parça #${row.audio_file_id}`);
    } catch (e) {
      toast.error("Analiz başlatılamadı", errorMessage(e));
    }
  }

  if (lib.error) return <ErrorBox message={lib.error} onRetry={() => void lib.reload()} />;
  if (!lib.data) return <Spinner />;
  if (lib.data.length === 0) return <p className="text-sm text-slate-500">Kütüphanede henüz müzik yok. Arama sonuçlarından ya da yükleyerek ekleyin.</p>;

  return (
    <Table>
      <thead>
        <tr>
          <Th>Parça</Th>
          <Th>Lisans ve atıf</Th>
          <Th>Analiz</Th>
          <Th className="text-right">İşlem</Th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {lib.data.map((r) => {
          const origin = ORIGIN_META[r.origin] ?? { label: r.origin, tone: "neutral" as const };
          const a = r.analysis;
          return (
            <tr key={r.audio_file_id}>
              <Td>
                <div className="flex items-center gap-2">
                  <span className="font-medium">#{r.audio_file_id}</span>
                  <Badge tone={origin.tone}>{origin.label}</Badge>
                </div>
                <div className="mt-0.5 max-w-[220px] truncate text-xs text-slate-500" title={r.source ?? ""}>
                  {r.source ?? "–"}
                </div>
                {token && (
                  <div className="mt-1.5">
                    {playing === r.audio_file_id ? (
                      <audio controls autoPlay className="h-8 w-56" src={audioApi.streamUrl(plan.plan_id, r.audio_file_id, token)} />
                    ) : (
                      <Button size="xs" variant="ghost" icon="play" onClick={() => setPlaying(r.audio_file_id)}>
                        Dinle
                      </Button>
                    )}
                  </div>
                )}
              </Td>
              <Td>
                <LicenseBadge license={r.license} />
                {r.attribution_text && <div className="mt-1 max-w-[240px] text-xs text-slate-500">{r.attribution_text}</div>}
              </Td>
              <Td className="text-xs text-slate-600">
                {a ? (
                  <>
                    <div>
                      {a.tempo ? `${Math.round(a.tempo)} BPM` : r.bpm ? `${Math.round(r.bpm)} BPM` : "BPM –"} · {sec(a.duration ?? r.duration)}
                    </div>
                    {a.decision && (
                      <div className="text-slate-500">
                        {[a.decision.mood, a.decision.energy_shape].filter(Boolean).join(" · ") || "–"}
                      </div>
                    )}
                    {a.observation_status && <div className="text-slate-400">model gözlemi: {a.observation_status}</div>}
                  </>
                ) : (
                  <span className="text-slate-400">Analiz yok</span>
                )}
              </Td>
              <Td className="text-right">
                {editable && (
                  <div className="flex justify-end gap-1">
                    <Button size="xs" variant="ghost" icon="refresh" title="Yeniden analiz et" onClick={() => void analyze(r)}>
                      <span className="sr-only">Yeniden analiz et</span>
                    </Button>
                    <Button size="xs" variant="secondary" loading={busy === r.audio_file_id} disabled={busy !== null} onClick={() => void use(r)}>
                      Kullan
                    </Button>
                  </div>
                )}
              </Td>
            </tr>
          );
        })}
      </tbody>
    </Table>
  );
}

function GenerateTab({ plan, models, editable, onChanged }: { plan: PlanDetail; models: AudioModels | null; editable: boolean; onChanged: () => void | Promise<void> }) {
  const toast = useToast();
  const state = usePoll<PlanAudio>(
    () => audioApi.get(plan.plan_id),
    [plan.plan_id],
    (a) => a.music_generation?.status === "queued" || a.music_generation?.status === "generating",
  );
  const gen = state.data?.music_generation ?? null;
  const [model, setModel] = useState<string>("");
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wasRunning, setWasRunning] = useState(false);
  const running = gen?.status === "queued" || gen?.status === "generating";

  useEffect(() => {
    if (running) setWasRunning(true);
    else if (wasRunning) {
      setWasRunning(false);
      void onChanged();
    }
  }, [running, wasRunning, onChanged]);

  async function start() {
    setStarting(true);
    setError(null);
    try {
      await audioApi.generateMusic(plan.plan_id, model || null);
      toast.info("Müzik üretimi kuyruğa alındı", "Claude müziği tarif eder; süre, BPM ve bölümleri kod sabitler; fal.ai üretir.");
      await state.reload();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setStarting(false);
    }
  }

  const modelIds = Object.keys(models?.music.models ?? {});
  return (
    <div className="space-y-4">
      {models && !models.fal_enabled && (
        <Callout tone="warning">FAL_KEY tanımlı değil: AI müzik üretilemez. Kütüphane müziği çalışmaya devam eder.</Callout>
      )}
      {editable ? (
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-sm">
            <span className="mb-1 block font-medium text-slate-700">Model</span>
            <Select className="w-80" value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="">Ayarlardaki model{models?.music.default ? ` (${models.music.default})` : ""}</option>
              {modelIds.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </Select>
          </label>
          <Button icon="sparkles" loading={starting || running} disabled={starting || running || (models ? !models.fal_enabled : false)} onClick={() => void start()}>
            {gen ? "Yeniden üret" : "Müzik üret"}
          </Button>
          <span className="text-xs text-slate-500">Yalnızca taslak planlarda. Varsayılan model &quot;AI modelleri&quot; ayarından gelir.</span>
        </div>
      ) : (
        <p className="text-sm text-slate-500">Müzik üretmek için plan taslak olmalı ve düzenleme yetkiniz olmalı.</p>
      )}
      <ErrorBox message={error ?? state.error} />
      {state.pollError && <p className="text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor…</p>}

      {gen && (
        <div className="rounded-lg bg-slate-50 p-4 ring-1 ring-slate-200">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={gen.status === "done" ? "success" : gen.status === "failed" ? "danger" : "info"}>{GEN_STATUS[gen.status] ?? gen.status}</Badge>
            {running && <Spinner />}
            {gen.model && <span className="font-mono text-xs text-slate-500">{gen.model}</span>}
            {gen.cost_estimate_usd !== null && gen.cost_estimate_usd !== undefined && (
              <span className="text-xs text-slate-500">tahmini maliyet ${gen.cost_estimate_usd.toFixed(3)}</span>
            )}
            {gen.status === "done" && <Badge tone="accent">AI ile üretildi (fal.ai)</Badge>}
          </div>
          {gen.error && <p className="mt-2 text-sm text-rose-700">{gen.error}</p>}
          {gen.description?.summary && (
            <p className="mt-3 text-sm text-slate-800">
              <span className="text-xs font-medium text-slate-500">Tarif (model): </span>
              {gen.description.summary}
            </p>
          )}
          {(gen.description?.global_styles?.length ?? 0) > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {gen.description!.global_styles!.map((t) => (
                <Badge key={t}>{t}</Badge>
              ))}
              {(gen.description?.negative_styles ?? []).map((t) => (
                <Badge key={`n-${t}`} tone="danger">
                  − {t}
                </Badge>
              ))}
            </div>
          )}
          {gen.targets && (
            <p className="mt-2 text-xs text-slate-600">
              Kod hedefleri: süre {sec(gen.targets.duration ?? gen.targets.total)} · {gen.targets.bpm ? `${Math.round(gen.targets.bpm)} BPM` : "BPM –"}
              {gen.targets.bpm_source && ` (kaynak: ${gen.targets.bpm_source})`}
            </p>
          )}
          {(gen.sections?.length ?? 0) > 0 && (
            <div className="mt-3 flex h-7 overflow-hidden rounded-md ring-1 ring-slate-200">
              {gen.sections!.map((s, i) => (
                <div
                  key={i}
                  title={`${s.name}: ${s.start.toFixed(1)}–${s.end.toFixed(1)} sn${s.roles?.length ? ` · ${s.roles.join(", ")}` : ""}`}
                  className={cx("flex items-center justify-center truncate border-r border-white px-1 text-[10px] text-white last:border-r-0", i % 2 ? "bg-indigo-400" : "bg-indigo-600")}
                  style={{ width: `${(s.length / Math.max(gen.sections!.reduce((t, x) => t + x.length, 0), 1e-6)) * 100}%` }}
                >
                  {s.name}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function MusicEditCard({ audio, plan, token }: { audio: PlanAudio; plan: PlanDetail; token: string | null }) {
  const me = audio.music_edit!;
  const a = me.analysis;
  return (
    <Card title="Müzik kurgusu" icon="sliders" description="Parçanın videoya nasıl kesildiği; kod kararıdır, düzenlenmez (R8).">
      {me.peak_lands_at !== null && (
        <Callout tone="info" className="mb-4">
          Parçanın zirvesi videoda {me.peak_lands_at.toFixed(1)} sn&apos;de (climax {me.peak_target !== null ? `${me.peak_target.toFixed(1)} sn` : "–"}).
        </Callout>
      )}
      <dl className="grid gap-4 text-sm sm:grid-cols-3 lg:grid-cols-6">
        <Fact label="Parça" value={`#${me.audio_file_id}`} />
        <Fact label="Toplam" value={sec(me.total)} />
        <Fact label="Giriş noktası" value={sec(me.in_point, 2)} />
        <Fact label="Döngü" value={String(me.loops)} />
        <Fact label="Fade in / out" value={`${me.fade_in.toFixed(1)} / ${me.fade_out.toFixed(1)} sn`} />
        <Fact label="Tempo" value={a?.tempo ? `${Math.round(a.tempo)} BPM` : "–"} />
      </dl>
      {token && (
        <audio controls className="mt-4 h-9 w-full max-w-md" src={audioApi.streamUrl(plan.plan_id, me.audio_file_id, token)} />
      )}
      {me.segments.length > 0 && (
        <Table className="mt-4">
          <thead>
            <tr>
              <Th>Kaynak (parça)</Th>
              <Th>Videoda</Th>
              <Th>Uzunluk</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {me.segments.map((s, i) => (
              <tr key={i}>
                <Td className="tabular-nums">
                  {s.src_in.toFixed(2)} → {s.src_out.toFixed(2)} sn
                </Td>
                <Td className="tabular-nums">{s.dst_start.toFixed(2)} sn</Td>
                <Td className="tabular-nums">{s.length.toFixed(2)} sn</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
      {me.notes.length > 0 && (
        <ul className="mt-3 list-disc space-y-0.5 pl-5 text-xs text-slate-600">
          {me.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
      {a && (
        <Disclosure title="Parça analizi">
          <div className="space-y-1 text-xs text-slate-600">
            {a.decision && (
              <div>
                Model gözlemi: {Object.entries(a.decision).map(([k, v]) => `${k}: ${String(v)}`).join(" · ")}
              </div>
            )}
            <div>
              Durum: {a.observation_status ?? "–"} · model <span className="font-mono">{a.model_version ?? "–"}</span>
              {a.instruction && <> · talimat {a.instruction}</>}
            </div>
          </div>
        </Disclosure>
      )}
    </Card>
  );
}

function VoiceoverCard({ audio }: { audio: PlanAudio }) {
  const vo = audio.voiceover!;
  return (
    <Card title="Seslendirme ayrıntıları" icon="mic" description="Ses, model ve zamanlama; satırların slotlara sığması kodla kontrol edilir.">
      <dl className="grid gap-4 text-sm sm:grid-cols-3 lg:grid-cols-6">
        <Fact label="Sağlayıcı" value={vo.provider ?? "–"} />
        <Fact label="Model" value={vo.model ?? "–"} mono />
        <Fact label="Ses" value={vo.voice ?? "–"} />
        <Fact label="Dil" value={vo.language ?? "–"} />
        <Fact label="Zamanlama" value={[vo.timing_source ?? []].flat().join(", ") || "–"} />
        <Fact label="Maliyet" value={vo.cost_usd !== null && vo.cost_usd !== undefined ? `$${vo.cost_usd.toFixed(3)}` : "–"} />
      </dl>
      {(vo.overruns?.length ?? 0) > 0 && (
        <Callout tone="warning" className="mt-4" title="Slota sığmayan satırlar">
          {vo.overruns!.map((o) => `Slot #${o.slot_id}: ${o.need.toFixed(1)} sn gerekiyor, slot ${o.length.toFixed(1)} sn`).join(" · ")}
        </Callout>
      )}
      {(vo.slot_fit?.length ?? 0) > 0 && (
        <Table className="mt-4">
          <thead>
            <tr>
              <Th>Kesme</Th>
              <Th>Önce</Th>
              <Th>Sonra</Th>
              <Th>Neden (kod)</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {vo.slot_fit!.map((f, i) => (
              <tr key={i}>
                <Td>{f.cut ?? (f.slot_id !== undefined ? `Slot #${f.slot_id}` : "–")}</Td>
                <Td className="tabular-nums">{f.from !== undefined ? `${f.from.toFixed(2)} sn` : "–"}</Td>
                <Td className="tabular-nums">
                  {f.to !== undefined ? `${f.to.toFixed(2)} sn` : f.kept !== undefined ? `${f.kept.toFixed(2)} sn (korundu)` : "–"}
                </Td>
                <Td className="text-xs text-slate-600">{f.reason}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </Card>
  );
}

function Fact({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className={cx("mt-0.5 truncate font-medium text-slate-900", mono && "font-mono text-xs")} title={value}>
        {value}
      </dd>
    </div>
  );
}
