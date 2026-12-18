"use client";

// Reference detail: internal preview, metrics (UC20), success score (T3.5), winner rule (UC19), structure analysis
// (UC17). Competitor media is internal analysis only and never enters any output (R9).

import Link from "next/link";
import { useParams } from "next/navigation";
import { useRef, useState, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { fmtNum, fmtSec, useMediaToken } from "@/components/media";
import {
  AnalysisBadge,
  InternalUseNote,
  Item,
  RoleSequence,
  SlotBars,
  SourceBadge,
  SubLabel,
  SuccessCell,
  humanize,
  isAnalysisActive,
  platformLabel,
  roleColor,
  roleLabel,
  show,
  yesNo,
} from "@/components/references";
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
  Field,
  Input,
  Loading,
  PageHeader,
  ProgressBar,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { SEPARATE_LABELS, SUCCESS_SIGNALS, errorMessage, refApi, type ReferenceDetail } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

export default function ReferenceDetailPage() {
  const params = useParams<{ id: string }>();
  const refId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();

  // Background refresh while the analysis is queued or processing.
  const state = usePoll<ReferenceDetail>(
    () => refApi.get(refId),
    [refId],
    (d) => isAnalysisActive(d.analysis_status),
  );
  const r = state.data;
  const project = useProjectScope(r?.project_id ?? null);
  const { token, error: tokenError } = useMediaToken(r?.project_id ?? null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videoKey, setVideoKey] = useState(0);
  const [busy, setBusy] = useState(false);

  function seek(sec: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = sec;
    v.scrollIntoView({ behavior: "smooth", block: "nearest" });
    void v.play().catch(() => undefined);
  }

  async function analyze() {
    setBusy(true);
    try {
      await refApi.analyze(refId);
      await state.reload();
      toast.info("Analiz sırasına alındı");
    } catch (err) {
      toast.error("Analiz başlatılamadı", errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  if (state.loading && !r) return <Loading />;
  if (state.error || !r)
    return <ErrorBox message={state.error ?? "Referans bulunamadı."} onRetry={() => void state.reload()} />;

  const ps = r.perceptual_summary ?? {};
  const meta = r.analysis_meta ?? {};
  const shots = ps.shots ?? [];
  const duration = ps.duration_sec ?? (shots.length ? shots[shots.length - 1].end : 0);
  const dominantHook = ps.dominant_hook_type ?? null;
  const rationales = Object.entries(ps.rationales ?? {});
  const signals = [...(SUCCESS_SIGNALS[r.platform] ?? []), ...(SEPARATE_LABELS[r.platform] ?? [])];
  const analyzed = r.analysis_status === "ready" || (r.role_sequence?.length ?? 0) > 0;
  const polling = state.polling;
  const isWinner = r.source_type === "winner";

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${r.project_id}`, href: `/projects/${r.project_id}` },
          { label: "Referanslar", href: `/projects/${r.project_id}/references` },
          { label: `Referans #${r.reference_id}` },
        ]}
        title={`Referans #${r.reference_id}`}
        subtitle={`${platformLabel(r.platform)} · ${isWinner ? "Kendi kazanan içeriğimiz" : (r.competitor_brand ?? "Rakip")}${
          r.content_type ? ` · ${r.content_type}` : ""
        }`}
        meta={
          <>
            <SourceBadge source={r.source_type} />
            <AnalysisBadge status={r.analysis_status} />
          </>
        }
        actions={
          canEdit &&
          r.has_media &&
          !polling && (
            <Button icon="refresh" loading={busy} onClick={() => void analyze()}>
              {r.analysis_status ? "Yeniden analiz et" : "Analiz et"}
            </Button>
          )
        }
      />
      {!isWinner && <InternalUseNote />}

      {(polling || state.pollError || r.analysis_error) && (
        <div className="mb-6 space-y-2">
          {polling && (
            <p className="text-xs text-slate-500">Analiz sürüyor; sayfa otomatik yenileniyor…</p>
          )}
          {state.pollError && <p className="text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor…</p>}
          {r.analysis_error && (
            <Callout tone="danger" title="Analiz başarısız">
              {r.analysis_error}
            </Callout>
          )}
        </div>
      )}

      <div className="mb-6 grid gap-6 lg:grid-cols-5">
        <Card
          title="İç önizleme"
          icon="eye"
          description={!isWinner ? "Yalnızca iç inceleme içindir; bu medya hiçbir çıktıya girmez." : undefined}
          className="lg:col-span-3"
        >
          <ErrorBox message={tokenError} />
          {!r.has_media ? (
            <EmptyState
              icon="film"
              title="Henüz video yok"
              description="Videoyu aşağıdan yükleyin (elle indirilmiş olmalı; sistem veri kazımaz)."
              className="py-8"
            />
          ) : token ? (
            <video
              key={videoKey}
              ref={videoRef}
              src={refApi.fileUrl(r.reference_id, token)}
              controls
              preload="metadata"
              controlsList="nodownload"
              className="w-full rounded-lg bg-black"
            />
          ) : (
            <Loading label="Video yükleniyor…" />
          )}
          {canEdit && (
            <UploadVideo
              referenceId={r.reference_id}
              hasMedia={r.has_media}
              onDone={async () => {
                await state.reload();
                setVideoKey((k) => k + 1);
                toast.success("Video kaydedildi", "Yapıyı çıkarmak için analizi başlatın.");
              }}
            />
          )}
        </Card>

        <Card title="Bilgiler" icon="info" className="lg:col-span-2">
          <DescriptionList
            items={[
              { label: "Platform", value: platformLabel(r.platform) },
              { label: "Kaynak", value: <SourceBadge source={r.source_type} /> },
              { label: "Rakip", value: r.competitor_brand ?? "–" },
              { label: "İçerik türü", value: r.content_type ?? "–" },
              { label: "Yayın tarihi", value: formatDate(r.posted_at) },
              { label: "Eklendi", value: formatDate(r.created_at) },
              { label: "Harici kimlik", value: <span className="break-all">{r.external_id ?? "–"}</span> },
              {
                label: "Profil",
                value: r.profile_id ? (
                  <Link href={`/profiles/${r.profile_id}`} className="text-indigo-700 hover:underline">
                    Profil #{r.profile_id}
                  </Link>
                ) : (
                  "–"
                ),
              },
              {
                label: "Başarı puanı",
                title: "T3.5",
                value: isWinner ? "–" : <SuccessCell score={r.success_score} successful={r.is_successful} />,
              },
            ]}
          />
          <div className="mt-4 border-t border-slate-100 pt-4 text-sm">
            <div className="text-xs font-medium text-slate-500">Kaynak bağlantısı</div>
            <div className="mt-1">
              {r.source_url ? (
                <a
                  href={r.source_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-start gap-1 break-all text-indigo-700 hover:underline"
                >
                  {r.source_url}
                  <Icon name="external" className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                </a>
              ) : (
                "–"
              )}
            </div>
          </div>
        </Card>
      </div>

      {/* ---------------- analysis (UC17) */}
      <div className="mb-3" title="UC17">
        <h2 className="text-base font-semibold text-slate-900">Yapı analizi</h2>
        <p className="mt-1 max-w-3xl text-sm text-slate-500">
          Model yalnızca her sahneyi bir rolle etiketler, hook türü sorularını (evet/hayır) yanıtlar ve duyguyu adlandırır;
          her cevap kısa bir gerekçe ve zaman damgası taşır. 10 saniyedeki kesme sayısı ve BPM kodla ölçülür.
        </p>
      </div>
      {!analyzed ? (
        <Card className="mb-6">
          <EmptyState
            icon="sparkles"
            title="Henüz analiz edilmedi"
            description={r.has_media ? "Analizi başlatarak yapıyı çıkarın." : "Önce videoyu ekleyin, ardından analizi başlatın."}
            className="py-8"
          />
        </Card>
      ) : (
        <div className="mb-6 grid gap-6 lg:grid-cols-2">
          <Card title="Özet ve roller" icon="layers">
            {ps.summary && <p className="mb-4 text-sm text-slate-800">{ps.summary}</p>}
            <SubLabel>Rol dizisi</SubLabel>
            <div className="mb-4">
              <RoleSequence roles={r.role_sequence} />
            </div>
            {shots.length > 0 && duration > 0 && (
              <>
                <SubLabel>Sahne bazında roller (oynatmak için tıklayın)</SubLabel>
                <div className="mb-1 flex h-7 w-full overflow-hidden rounded-md ring-1 ring-slate-200">
                  {shots.map((s) => (
                    <button
                      key={s.shot}
                      type="button"
                      title={`Sahne ${s.shot}: ${roleLabel(s.role)} (${fmtSec(s.start)}–${fmtSec(s.end)} sn)`}
                      onClick={() => seek(s.start)}
                      className={`${roleColor(s.role)} border-r border-white/60 text-[10px] text-white hover:opacity-80`}
                      style={{ width: `${(Math.max(0, s.end - s.start) / duration) * 100}%` }}
                    >
                      {s.end - s.start > duration * 0.08 ? roleLabel(s.role) : ""}
                    </button>
                  ))}
                </div>
                <div className="mb-4 flex justify-between text-[10px] text-slate-400">
                  <span>0 sn</span>
                  <span>{fmtSec(duration, 1)} sn</span>
                </div>
              </>
            )}
            {(ps.slot_durations?.length ?? 0) > 0 && (r.role_sequence?.length ?? 0) > 0 && (
              <>
                <SubLabel>Slot süreleri</SubLabel>
                <SlotBars roles={r.role_sequence ?? []} durations={ps.slot_durations ?? []} />
              </>
            )}
          </Card>

          <Card title="Hook, duygu, ritim" icon="target">
            <dl className="space-y-4 text-sm">
              <Item label="Hook türleri (model cevapları)">
                <div className="flex flex-wrap gap-1">
                  {Object.entries(r.hook_types ?? {}).map(([k, v]) => (
                    <span
                      key={k}
                      className={k === dominantHook ? "rounded-md ring-2 ring-indigo-500 ring-offset-1" : undefined}
                    >
                      <Badge tone={k === dominantHook ? "accent" : v === "yes" ? "warning" : "neutral"} title={v}>
                        {humanize(k)}: {yesNo(v)}
                      </Badge>
                    </span>
                  ))}
                  {Object.keys(r.hook_types ?? {}).length === 0 && "–"}
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  Baskın hook türü: {dominantHook ? humanize(dominantHook) : "–"}
                </div>
              </Item>
              <div className="grid gap-4 sm:grid-cols-3">
                <Item label="Baskın duygu">{r.dominant_emotion ?? "–"}</Item>
                <Item label="Kesme / 10 sn">{fmtNum(r.cuts_per_10s, 2)}</Item>
                <Item label="Müzik BPM">{fmtNum(r.music_bpm, 1)}</Item>
              </div>
              <Item label="Model gerekçeleri">
                {rationales.length === 0 ? (
                  "–"
                ) : (
                  <ul className="space-y-2">
                    {rationales.map(([k, rat]) => (
                      <li key={k}>
                        <span className="text-xs font-medium text-slate-500">{humanize(k)}:</span> “{rat.text}”{" "}
                        <button
                          type="button"
                          onClick={() => seek(rat.at_sec)}
                          disabled={!r.has_media}
                          className="ml-1 inline-flex items-center gap-1 whitespace-nowrap rounded-md bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-indigo-700 hover:bg-indigo-50 disabled:text-slate-400"
                        >
                          <Icon name="play" className="h-3 w-3" />
                          {fmtSec(rat.at_sec)} sn
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </Item>
              <div className="grid gap-4 sm:grid-cols-2">
                <Item label="Model sürümü">{show(r.model_version)}</Item>
                <Item label="Talimat">{show(meta.instruction)}</Item>
              </div>
            </dl>
            <Disclosure title="Ham analiz verisi (analysis_meta)" className="mt-4 shadow-none">
              <pre className="overflow-x-auto rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
                {JSON.stringify(meta, null, 2)}
              </pre>
            </Disclosure>
          </Card>
        </div>
      )}

      {/* ---------------- success score / winner */}
      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        {!isWinner && <SuccessCard r={r} />}
        {r.winner && <WinnerCard r={r} />}
        <MetricsCard
          r={r}
          signals={signals}
          canEdit={canEdit}
          onSaved={(d) => {
            state.setData(d);
            toast.success("Metrik kaydedildi", "Uygulamak için referanslar sayfasında başarı puanlarını yeniden hesaplayın.");
          }}
        />
      </div>
    </div>
  );
}

function UploadVideo({
  referenceId,
  hasMedia,
  onDone,
}: {
  referenceId: number;
  hasMedia: boolean;
  onDone: () => Promise<void>;
}) {
  const toast = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [key, setKey] = useState(0);
  const [progress, setProgress] = useState<number | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    setProgress(0);
    try {
      await refApi.uploadMedia(referenceId, file, setProgress);
      setFile(null);
      setKey((k) => k + 1);
      await onDone();
    } catch (err) {
      toast.error("Video yüklenemedi", errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  return (
    <form onSubmit={submit} className="mt-4 space-y-3 border-t border-slate-100 pt-4">
      <Field label={hasMedia ? "Videoyu değiştir" : "Video yükle"} hint="MP4, MOV, M4V, WEBM ya da MKV.">
        <Input
          key={key}
          type="file"
          accept="video/*,.mkv"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="py-1.5"
        />
      </Field>
      {progress !== null && (
        <div className="space-y-1">
          <ProgressBar value={progress} />
          <div className="text-xs text-slate-500">%{Math.round(progress * 100)} yüklendi</div>
        </div>
      )}
      <Button type="submit" size="sm" variant="secondary" icon="upload" loading={progress !== null} disabled={!file}>
        {progress !== null ? "Yükleniyor…" : hasMedia ? "Videoyu değiştir" : "Video yükle"}
      </Button>
    </form>
  );
}

function SuccessCard({ r }: { r: ReferenceDetail }) {
  const s = r.success;
  return (
    <Card
      title={<span title="T3.5">Başarı puanı açıklaması</span>}
      icon="chart"
      description="Yüzdelik tabanlı puan; deterministik kodla hesaplanır."
    >
      {!s ? (
        <EmptyState
          icon="chart"
          title="Henüz puanlanmadı"
          description="Bu referans için metrik ekleyin, ardından referanslar sayfasında “Başarı puanlarını yeniden hesapla”yı kullanın."
          className="py-8"
        />
      ) : (
        <div className="space-y-4 text-sm">
          <div className="flex items-center gap-2">
            <span className="text-slate-600">Puan</span>
            <SuccessCell score={s.score} successful={s.is_successful} />
            {!s.is_successful && <Badge>Eşiğin altında</Badge>}
          </div>
          <Table className="shadow-none">
            <thead>
              <tr>
                <Th>Sinyal</Th>
                <Th className="text-right">Ağırlık</Th>
                <Th className="text-right">Değer</Th>
                <Th className="text-right">Yüzdelik</Th>
                <Th>Grup</Th>
                <Th className="text-right">Grup büyüklüğü</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {s.terms.map((t, i) => (
                <tr key={i} className={t.missing ? "text-slate-400" : undefined}>
                  <Td className="text-xs">
                    {humanize(t.signal)}
                    {t.missing && (
                      <span className="ml-1">
                        <Badge tone="warning">Eksik</Badge>
                      </span>
                    )}
                  </Td>
                  <Td className="text-right tabular-nums">{fmtNum(t.weight, 2)}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(t.value ?? null, 3)}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(t.percentile ?? null, 3)}</Td>
                  <Td className="text-xs">{show(t.group)}</Td>
                  <Td className="text-right tabular-nums">{t.group_size ?? "–"}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
          {s.steps.length > 0 && (
            <div>
              <SubLabel>Hesaplama adımları (kod)</SubLabel>
              <ol className="list-decimal space-y-0.5 rounded-lg bg-slate-50 py-2 pl-8 pr-3 font-mono text-xs text-slate-700">
                {s.steps.map((st, i) => (
                  <li key={i}>{st}</li>
                ))}
              </ol>
            </div>
          )}
          {s.labels && Object.keys(s.labels).length > 0 && (
            <div>
              <SubLabel>Ayrı etiketler (puana dahil değil)</SubLabel>
              <div className="flex flex-wrap gap-1">
                {Object.entries(s.labels).map(([k, v]) => (
                  <Badge key={k}>
                    {humanize(k)}: {show(v)}
                  </Badge>
                ))}
              </div>
            </div>
          )}
          <div className="text-xs text-slate-500">
            Kaynak: <span className="text-slate-700">{show(s.source)}</span>
            {s.rules !== undefined && s.rules !== null && (
              <>
                {" "}
                · kurallar: <span className="text-slate-700">{show(s.rules)}</span>
              </>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}

const POST_TYPE_LABEL: Record<string, string> = { organic: "Organik", ad: "Reklam" };

function WinnerCard({ r }: { r: ReferenceDetail }) {
  const w = r.winner!;
  return (
    <Card title={<span title="UC19">Kazanan içerik açıklaması</span>} icon="check">
      <DescriptionList
        items={[
          { label: "Gönderi kimliği", value: <span className="break-all font-mono text-xs">{w.post_id}</span> },
          { label: "Tür", value: POST_TYPE_LABEL[w.type] ?? w.type },
          { label: "Metrik", value: humanize(w.metric) },
          { label: "Değer", value: fmtNum(w.value, 4) },
          { label: "Grup", value: show(w.group) },
          { label: "Uygun", value: yesNo(w.eligible) },
          { label: "Kazanan", value: w.is_winner ? <Badge tone="success">Kazanan</Badge> : "hayır" },
          { label: "Gerekçe", value: w.reason },
        ]}
      />
      <p className="mt-4 text-xs text-slate-500">
        Organik: etkileşim oranı, aynı hesap ve formatta son 30 gündeki en iyi %10 içinde. Reklam: en az 5.000
        gösterimden sonra hesabın en iyi %10&apos;u; hook oranı (bilinirlik) ya da dönüşüm oranı (dönüşüm).
      </p>
      <div className="mt-2 text-xs text-slate-500">
        Kaynak: <span className="text-slate-700">{show(w.source)}</span>
        {w.import !== undefined && w.import !== null && (
          <>
            {" "}
            · içe aktarma: <span className="text-slate-700">{show(w.import)}</span>
          </>
        )}
      </div>
    </Card>
  );
}

function MetricsCard({
  r,
  signals,
  canEdit,
  onSaved,
}: {
  r: ReferenceDetail;
  signals: string[];
  canEdit: boolean;
  onSaved: (d: ReferenceDetail) => void;
}) {
  const toast = useToast();
  const [signal, setSignal] = useState(signals[0] ?? "");
  const [value, setValue] = useState("");
  const [ts, setTs] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const v = Number(value);
    if (!signal.trim() || value.trim() === "" || Number.isNaN(v)) {
      setError("Bir sinyal ve sayısal bir değer girin.");
      return;
    }
    let timestamp: string | undefined;
    if (ts) {
      const d = new Date(ts);
      if (Number.isNaN(d.getTime())) {
        setError("Zaman damgası geçerli bir tarih değil.");
        return;
      }
      timestamp = d.toISOString();
    }
    setError(null);
    setBusy(true);
    try {
      onSaved(await refApi.addMetrics(r.reference_id, [{ signal: signal.trim(), value: v, timestamp }]));
      setValue("");
      setTs("");
    } catch (err) {
      toast.error("Metrik kaydedilemedi", errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const listId = `signals-${r.reference_id}`;
  return (
    <Card title={<span title="UC20">Metrikler</span>} icon="list">
      {r.metrics.length === 0 ? (
        <EmptyState icon="chart" title="Henüz metrik yok" className="py-6" />
      ) : (
        <div className="mb-4">
          <Table className="shadow-none">
            <thead>
              <tr>
                <Th>Zaman damgası</Th>
                <Th>Sinyal</Th>
                <Th className="text-right">Değer</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {r.metrics.map((m) => (
                <tr key={m.metric_id}>
                  <Td className="whitespace-nowrap text-xs text-slate-500">{formatDate(m.timestamp)}</Td>
                  <Td className="text-xs">{humanize(m.signal)}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(m.value, 4)}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      )}
      {canEdit && (
        <form onSubmit={submit} className="space-y-3 border-t border-slate-100 pt-4">
          <div className="grid gap-4 sm:grid-cols-3">
            <Field
              label="Sinyal"
              required
              hint={signals.length ? `Puanda kullanılanlar: ${signals.join(", ")}` : undefined}
            >
              <Input list={listId} value={signal} onChange={(e) => setSignal(e.target.value)} />
              <datalist id={listId}>
                {signals.map((s) => (
                  <option key={s} value={s} />
                ))}
              </datalist>
            </Field>
            <Field label="Değer" required>
              <Input type="number" step="any" value={value} onChange={(e) => setValue(e.target.value)} />
            </Field>
            <Field label="Zaman damgası" hint="Boş = şimdi.">
              <Input type="datetime-local" value={ts} onChange={(e) => setTs(e.target.value)} />
            </Field>
          </div>
          {error && <p className="text-sm text-rose-700">{error}</p>}
          <Button type="submit" size="sm" icon="plus" loading={busy}>
            Metrik ekle
          </Button>
        </form>
      )}
    </Card>
  );
}
