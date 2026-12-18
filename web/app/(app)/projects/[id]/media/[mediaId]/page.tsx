"use client";

// One media file: analysis stages, cost, and the quality report (R8): every rejected window with
// its reason, measurement, threshold, source and timestamp, playable on the proxy. Technical pre-filter rows come
// from GET /media/{id}/quality-report; clips the model-answer quality gate excluded come from the library.

import Link from "next/link";
import { useParams } from "next/navigation";
import { useMemo, useState } from "react";
import { Icon } from "@/components/icons";
import { fmtNum, fmtSec, useMediaToken } from "@/components/media";
import { ExclusionPanel } from "@/components/mediaExclusions";
import { useToast } from "@/components/toast";
import {
  CostPanel,
  StageList,
  Timeline,
  checksOf,
  fmtClock,
  measureLabel,
  progressFraction,
  ScreenCheckLine,
  canResume,
  isExclusionRow,
  isHeld,
  progressOf,
  segmentsOf,
  usd,
  reasonLabel,
  useRangePlayer,
} from "@/components/mediaQuality";
import {
  Badge,
  Button,
  Callout,
  Card,
  Disclosure,
  DescriptionList,
  ErrorBox,
  LinkButton,
  Loading,
  PageHeader,
  ProgressBar,
  StatusPill,
  Table,
  Td,
  Th,
  cx,
} from "@/components/ui";
import { ApiError, errorMessage, mediaApi, type MediaExclusion, type ClipSummary, type MediaDetail, type QualityReport } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { MEDIA_TYPE_LABEL, label } from "@/lib/labels";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

type Range = { start: number; end: number };

export default function MediaQualityPage() {
  const params = useParams<{ id: string; mediaId: string }>();
  const projectId = Number(params.id);
  const mediaId = Number(params.mediaId);
  const project = useProjectScope(projectId);
  const { token } = useMediaToken(projectId);
  const player = useRangePlayer();

  const media = usePoll<MediaDetail>(
    () => mediaApi.get(mediaId),
    [mediaId],
    (m) =>
      m.processing_status === "processing" || (m.processing_status === "uploaded" && m.rights_cleared && !isHeld(m)),
  );
  const status = media.data?.processing_status;
  const report = useLoad<QualityReport | null>(
    () =>
      mediaApi.qualityReport(mediaId).catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) return null; // no quality report stored for this media (yet)
        throw e;
      }),
    [mediaId, status],
  );
  const library = useLoad(() => mediaApi.library(projectId, { status: "excluded" }), [projectId, status]);
  const ownExcluded = useMemo<ClipSummary[]>(
    () => (library.data?.clips ?? []).filter((c) => c.media_id === mediaId),
    [library.data, mediaId],
  );
  // Clips replaced by a re-analysis are kept only for the trace of older plans; they are not quality rejects.
  const gateClips = ownExcluded.filter((c) => !isSuperseded(c));
  const supersededN = ownExcluded.length - gateClips.length;

  const [reason, setReason] = useState<string | null>(null);
  const [resuming, setResuming] = useState(false);
  const { canEdit } = useAuth();
  const toast = useToast();
  const m = media.data;

  async function resume() {
    if (!m) return;
    setResuming(true);
    try {
      const r = await mediaApi.resume(m.media_id);
      media.setData({ ...m, ...r });
      toast.info("Analiz kaldığı yerden sürüyor", "Biten parçalar tekrarlanmaz.");
    } catch (err) {
      toast.error("Sürdürülemedi", errorMessage(err));
    } finally {
      setResuming(false);
    }
  }

  if (!m) {
    return (
      <div>
        <PageHeader
          breadcrumbs={[
            { label: "Projeler", href: "/projects" },
            { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
            { label: "Medya", href: `/projects/${projectId}/media` },
            { label: `#${mediaId}` },
          ]}
          title="Medya"
        />
        <ErrorBox message={media.error} onRetry={() => void media.reload()} />
        {media.loading && <Loading />}
      </div>
    );
  }

  const rejected = report.data?.rejected ?? [];
  const shownRejected = reason ? rejected.filter((r) => r.reason === reason) : rejected;
  const duration = m.duration_sec ?? report.data?.duration_sec ?? 0;
  const manualSpans: MediaExclusion[] = m.exclusions ?? [];
  const marks = [
    ...manualSpans.map((x) => ({
      start: x.start,
      end: x.end,
      tone: "manual" as const,
      title: `${x.source === "model" ? "Ekran içeriği kontrolü" : "Elle dışlandı"} · ${reasonLabel(x.reason)} · ${fmtClock(x.start)}–${fmtClock(x.end)}`,
    })),
    ...rejected.filter((r) => !isExclusionRow(r)).map((r) => ({ start: r.start, end: r.end, tone: "danger" as const, title: `${reasonLabel(r.reason)} · ${fmtClock(r.start)}–${fmtClock(r.end)}` })),
    ...gateClips.map((c) => ({
      start: c.start_time,
      end: c.end_time,
      tone: "warning" as const,
      title: `Klip #${c.clip_id} · ${c.exclusion_reason ?? "elendi"}`,
    })),
  ];
  const progress = progressOf(m);
  const frac = progressFraction(progress);
  const runSegments = segmentsOf(m);
  const reasonCounts = countBy(rejected.map((r) => r.reason));
  const sm = report.data?.summary;
  const secByReason = (sm?.by_reason ?? (sm?.rejected_by_reason as Record<string, number> | undefined) ?? {}) as Record<
    string,
    number
  >;
  // The settings source is one long paragraph shared by every row: shown once under the table, rows point to it.
  const commonSource = mostCommon(rejected.map((r) => r.source ?? "").filter(Boolean));
  const dropped = m.analysis_summary?.dropped ?? [];

  const play = (r: Range) => player.play(r.start, r.end);

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Medya", href: `/projects/${projectId}/media` },
          { label: m.original_filename ?? `#${mediaId}` },
        ]}
        title={m.original_filename ?? `Medya #${mediaId}`}
        subtitle="Analiz aşamaları, maliyet ve kalite raporu: hangi bölümler neden kullanılmadı, hangi ölçüm hangi eşiğin altında kaldı."
        actions={
          m.clip_count > 0 && (
            <LinkButton href={`/projects/${projectId}/library`} variant="secondary" iconRight="arrowRight">
              Klip kütüphanesi
            </LinkButton>
          )
        }
      />

      <Card className="mb-6">
        <DescriptionList
          columns={4}
          items={[
            { label: "Tür", value: label(MEDIA_TYPE_LABEL, m.type) },
            {
              label: "Süre",
              value: !m.duration_sec
                ? "–"
                : m.duration_sec >= 60
                  ? `${fmtClock(m.duration_sec, 0)} (${fmtSec(m.duration_sec, 1)} sn)`
                  : `${fmtSec(m.duration_sec, 1)} sn`,
            },
            { label: "Çözünürlük", value: `${m.resolution ?? "–"}${m.frame_rate ? ` · ${fmtSec(m.frame_rate, 0)} fps` : ""}` },
            {
              label: "Durum",
              value: (
                <span className="flex flex-wrap items-center gap-2">
                  <StatusPill status={m.processing_status} />
                  {m.rights_cleared ? <Badge tone="success">Hak onaylı</Badge> : <Badge tone="warning">Hak onayı bekliyor</Badge>}
                </span>
              ),
            },
            { label: "Sahne / klip", value: `${m.shot_count} / ${m.clip_count}` },
            { label: "Eklendi", value: formatDate(m.created_at) },
          ]}
        />
        {m.processing_error &&
          (isHeld(m) ? (
            <Callout tone="warning" className="mt-4" title="Analiz bekletiliyor">
              {m.processing_error}
            </Callout>
          ) : (
            <Callout tone="danger" className="mt-4" title="Analiz hatası">
              {m.processing_error}
            </Callout>
          ))}
      </Card>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 space-y-6">
          <Card
            title="Kalite raporu"
            icon="shield"
            description="Kırmızı: teknik ön elemede ya da modelin gözlemiyle reddedilen pencereler. Mor: dışlanan aralıklar (elle ya da ekran içeriği kontrolüyle). Sarı: kalite kapısında elenen klipler. Bir satıra ya da çizelgedeki işarete tıklayınca o aralık oynatılır ve sonunda durur."
          >
            {m.has_proxy && token ? (
              <video
                ref={player.ref}
                src={mediaApi.fileUrl(m.media_id, token, "proxy")}
                controls
                preload="metadata"
                className="mb-3 max-h-[420px] w-full rounded-lg bg-black"
              />
            ) : (
              <p className="mb-3 text-sm text-slate-500">Önizleme videosu henüz hazır değil.</p>
            )}
            {duration > 0 && (
              <div className="mb-1">
                <Timeline duration={duration} marks={marks} active={player.range} onPick={play} />
                <div className="mt-1 flex justify-between text-[11px] tabular-nums text-slate-400">
                  <span>0:00</span>
                  {player.range && (
                    <span className="text-indigo-700">
                      Oynatılan: {fmtClock(player.range.start)}–{fmtClock(player.range.end)}
                    </span>
                  )}
                  <span>{fmtClock(duration, 0)}</span>
                </div>
              </div>
            )}
          </Card>

          <Card
            title="Dışlanan aralıklar"
            description="Hiçbir videoda görünmemesi gereken bölümler, örneğin ekranda başka birine ait içerik (R9, KVKK). Bu aralıktaki klipler kütüphaneye girmez, planlama bu aralıktan klip seçmez."
          >
            <ExclusionPanel
              mediaId={mediaId}
              duration={duration}
              items={manualSpans}
              supported={"exclusions" in m}
              canEdit={canEdit}
              now={player.now}
              playedRange={player.range}
              onPlay={play}
              onSaved={(r) => {
                media.setData({ ...m, ...r });
                void report.reload();
                void library.reload();
              }}
            />
          </Card>

          <Card
            title="Reddedilen bölümler"
            description="Modele gönderilmeden önce kodla ölçülüp reddedilen pencereler (siyah, donmuş, bulanık, titrek, karanlık…), modelin üçüncü kişi içeriği gözlemi ve elle dışlananlar."
            bodyClassName="p-0"
            actions={report.data?.settings && <span className="text-xs text-slate-500">{report.data.settings}</span>}
          >
            <div className="px-5 pt-4">
              <ErrorBox message={report.error} onRetry={() => void report.reload()} />
            </div>
            {report.loading && !report.data ? (
              <div className="px-5 pb-4">
                <Loading />
              </div>
            ) : !report.data ? (
              <div className="px-5 pb-5">
                <Callout tone="neutral">
                  Bu dosya için ön eleme raporu yok. Teknik ölçümlerle ön eleme açıldığında her reddedilen pencere
                  burada neden, ölçüm, eşik ve zaman damgasıyla listelenir.
                </Callout>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2 px-5 pb-3 text-xs">
                  <QualitySummary report={report.data} />
                  {Object.entries(reasonCounts).map(([k, n]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setReason(reason === k ? null : k)}
                      className={cx(
                        "rounded-full px-2 py-0.5 ring-1 ring-inset",
                        reason === k ? "bg-rose-600 text-white ring-rose-600" : "bg-rose-50 text-rose-700 ring-rose-200 hover:bg-rose-100",
                      )}
                    >
                      {reasonLabel(k)} · {n}
                      {typeof secByReason[k] === "number" && ` · ${fmtSec(secByReason[k], 1)} sn`}
                    </button>
                  ))}
                </div>
                {shownRejected.length === 0 ? (
                  <p className="px-5 pb-5 text-sm text-slate-500">Reddedilen pencere yok.</p>
                ) : (
                  <Table className="rounded-none shadow-none ring-0">
                    <thead>
                      <tr>
                        <Th>Zaman</Th>
                        <Th>Neden</Th>
                        <Th>Ölçüm → değer (eşik) · kural · kaynak</Th>
                        <Th className="text-right">Oynat</Th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {shownRejected.map((r, i) => (
                        <tr key={`${r.start}-${i}`} className={cx("align-top", isActive(player.range, r) && "bg-indigo-50/60")}>
                          <Td className="whitespace-nowrap tabular-nums">
                            {fmtClock(r.start)}–{fmtClock(r.end)}
                            {r.shot_index != null && <div className="text-[11px] text-slate-400">sahne {r.shot_index + 1}</div>}
                          </Td>
                          <Td>
                            <Badge tone={isExclusionRow(r) ? "accent" : "danger"}>{reasonLabel(r.reason)}</Badge>
                            {isExclusionRow(r) && <div className="mt-1 text-[11px] text-violet-700">dışlanan aralık</div>}
                            {r.stage === "model" && <div className="mt-1 text-[11px] text-slate-500">model gözlemi</div>}
                            {r.note && <div className="mt-1 text-[11px] text-slate-500">{r.note}</div>}
                            {(r.also ?? []).filter((a) => a !== r.reason).map((a) => (
                              <div key={a} className="mt-1">
                                <Badge tone="neutral">+ {reasonLabel(a)}</Badge>
                              </div>
                            ))}
                          </Td>
                          <Td className="text-xs">
                            {isExclusionRow(r) ? (
                              <div className="text-slate-700">
                                <span className="text-slate-600">Dışlanan aralık</span>
                                {exclusionNote(r.rule) && <div className="mt-0.5 text-slate-600">Not: {exclusionNote(r.rule)}</div>}
                              </div>
                            ) : checksOf(r).length === 0 && !r.rule
                              ? "–"
                              : checksOf(r).map((c) => (
                                  <div key={c.measure}>
                                    <span className="text-slate-600">{isShortTail(r) ? "Kalan parça süresi (sn)" : measureLabel(c.measure)}: </span>
                                    <span className="tabular-nums font-medium text-slate-900">
                                      {fmtNum(c.value, 3)}
                                      {c.threshold != null && <span className="font-normal text-slate-500"> (eşik {fmtNum(c.threshold, 3)})</span>}
                                    </span>
                                  </div>
                                ))}
                            {r.worst != null && r.worst !== r.value && !isShortTail(r) && (
                              <div className="text-slate-500">en uç değer {fmtNum(r.worst, 3)}</div>
                            )}
                            {r.sharp != null && <div className="text-slate-500">mutlak keskinlik {fmtNum(r.sharp, 3)}</div>}
                            {r.rule && !isExclusionRow(r) && <div className="mt-0.5 font-mono text-[11px] text-slate-500">{r.rule}</div>}
                            <div className="mt-0.5 text-[11px] text-slate-400">
                              {r.source && r.source === commonSource ? (
                                "kaynak: tablonun altında"
                              ) : (
                                <span className="line-clamp-2" title={r.source ?? undefined}>
                                  kaynak:{" "}
                                  {r.source ??
                                    (Array.from(new Set(checksOf(r).map((c) => c.source).filter(Boolean))).join("; ") || "–")}
                                </span>
                              )}
                              {(r.settings ?? report.data?.settings) && ` · ${r.settings ?? report.data?.settings}`}
                            </div>
                          </Td>
                          <Td className="text-right">
                            <PlayButton disabled={!token || !m.has_proxy} onClick={() => play(r)} />
                          </Td>
                        </tr>
                      ))}
                    </tbody>
                  </Table>
                )}
                {commonSource && (
                  <div className="border-t border-slate-100 px-5 py-3">
                    <Disclosure title={`Eşiklerin kaynağı (${report.data.settings ?? "ayarlar"})`} className="shadow-none">
                      <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-600">{commonSource}</p>
                    </Disclosure>
                  </div>
                )}
              </>
            )}
          </Card>

          <Card
            title="Model sonrası kalite kapısı"
            description="Model gözlemlerinden kodla hesaplanan puanlar eşiğin altında kaldığı için kütüphaneye alınmayan klipler (T3.3)."
            bodyClassName="p-0"
          >
            <div className="px-5 pt-4">
              <ErrorBox message={library.error} onRetry={() => void library.reload()} />
            </div>
            {library.loading && !library.data ? (
              <div className="px-5 pb-4">
                <Loading />
              </div>
            ) : gateClips.length === 0 ? (
              <p className="px-5 pb-5 text-sm text-slate-500">
                Bu dosyadan kalite kapısında elenen klip yok.
                {supersededN > 0 && ` (${supersededN} klip yeniden analizle yenilendiği için listelenmiyor.)`}
              </p>
            ) : (
              <Table className="rounded-none shadow-none ring-0">
                <thead>
                  <tr>
                    <Th>Zaman</Th>
                    <Th>Klip</Th>
                    <Th>Neden</Th>
                    <Th className="text-right">Oynat</Th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {gateClips.map((c) => {
                    const r = { start: c.start_time, end: c.end_time };
                    return (
                      <tr key={c.clip_id} className={cx("align-top", isActive(player.range, r) && "bg-indigo-50/60")}>
                        <Td className="whitespace-nowrap tabular-nums">
                          {fmtClock(c.start_time)}–{fmtClock(c.end_time)}
                        </Td>
                        <Td className="min-w-[180px] max-w-sm">
                          <Link href={`/clips/${c.clip_id}`} className="font-medium text-slate-900 hover:text-indigo-700 hover:underline">
                            Klip #{c.clip_id}
                          </Link>
                          {c.description && <div className="line-clamp-2 text-xs text-slate-500">{c.description}</div>}
                        </Td>
                        <Td className="min-w-[200px] text-xs">
                          <span className="inline-block rounded-md bg-amber-50 px-1.5 py-0.5 font-medium text-amber-800 ring-1 ring-inset ring-amber-200">
                            {c.exclusion_reason ?? "elendi"}
                          </span>
                          <div className="mt-1 text-[11px] text-slate-500">Puan izi ve kaynak klip sayfasında</div>
                        </Td>
                        <Td className="text-right">
                          <PlayButton disabled={!token || !m.has_proxy} onClick={() => play(r)} />
                        </Td>
                      </tr>
                    );
                  })}
                </tbody>
              </Table>
            )}
            {gateClips.length > 0 && supersededN > 0 && (
              <p className="border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
                {supersededN} klip yeniden analizle yenilendiği için listelenmiyor (eski planların izi için saklanır).
              </p>
            )}
            {dropped.length > 0 && (
              <div className="border-t border-slate-100 px-5 py-4">
                <div className="mb-2 text-sm font-medium text-slate-900">Kurallarla düşen aday klipler ({dropped.length})</div>
                <ul className="space-y-1 text-xs text-slate-600">
                  {dropped.map((d, i) => {
                    const s = typeof d.start === "number" ? d.start : null;
                    const e = typeof d.end === "number" ? d.end : null;
                    return (
                      <li key={i} className="flex items-start gap-2">
                        {s !== null && e !== null ? (
                          <button
                            type="button"
                            className="shrink-0 tabular-nums text-indigo-700 hover:underline disabled:text-slate-400"
                            disabled={!token || !m.has_proxy}
                            onClick={() => play({ start: s, end: e })}
                          >
                            {fmtClock(s)}–{fmtClock(e)}
                          </button>
                        ) : (
                          <span className="shrink-0 text-slate-400">parça {String(d.segment ?? "–")}</span>
                        )}
                        <span>
                          {typeof d.clip === "string" && <span className="text-slate-800">{d.clip} · </span>}
                          {d.reason}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
          </Card>
        </div>

        <div className="space-y-6">
          <Card
            title="Analiz aşamaları"
            icon="layers"
            actions={
              canEdit && canResume(m) ? (
                <Button size="xs" icon="play" loading={resuming} onClick={() => void resume()}>
                  Kaldığı yerden sürdür
                </Button>
              ) : (
                media.polling && <span className="text-xs text-indigo-700">canlı</span>
              )
            }
          >
            {frac !== null && (
              <div className="mb-3">
                <ProgressBar value={frac} />
                <div className="mt-1 text-xs tabular-nums text-slate-500">%{Math.round(frac * 100)}</div>
              </div>
            )}
            <StageList progress={progress} />
            <ScreenCheckLine check={m.processing_progress?.screen_check} />
            {m.processing_progress?.message && m.processing_progress.stage !== "failed" && (
              <p className="mt-3 text-xs text-slate-500">{m.processing_progress.message}</p>
            )}
          </Card>

          <Card title="Model maliyeti" icon="sliders">
            <CostPanel cost={m.cost} durationKnown={!!m.duration_sec} byPass={m.processing_progress?.cost_by_pass} />
          </Card>

          {runSegments.length > 0 && (
            <Card
              title="Analiz istekleri"
              description="Bu çalışmanın parçaları. Yarıda kalan çalışma, biten parçaları tekrarlamadan kaldığı yerden sürer."
            >
              <ul className="space-y-2 text-xs">
                {runSegments.map((sg) => (
                  <li key={sg.index}>
                    <div className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        className="tabular-nums text-slate-700 hover:text-indigo-700 hover:underline disabled:hover:no-underline"
                        disabled={!token || !m.has_proxy}
                        onClick={() => play({ start: sg.start, end: sg.end })}
                      >
                        #{sg.index + 1} · {fmtClock(sg.start, 0)}–{fmtClock(sg.end, 0)}
                      </button>
                      <span className="flex items-center gap-1.5 text-slate-500">
                        {sg.clips != null && sg.status === "done" && <span>{sg.clips} klip</span>}
                        {sg.cost_usd != null && <span className="tabular-nums">{usd(sg.cost_usd)}</span>}
                        {(sg.attempts ?? 0) > 1 && <span>{sg.attempts}. deneme</span>}
                        <Badge
                          tone={
                            sg.status === "done" ? "success" : sg.status === "failed" || sg.status === "error" ? "danger" : sg.status === "running" ? "accent" : "neutral"
                          }
                        >
                          {SEGMENT_STATUS[sg.status] ?? sg.status}
                        </Badge>
                      </span>
                    </div>
                    {sg.error && <div className="mt-0.5 text-rose-700">{sg.error}</div>}
                  </li>
                ))}
              </ul>
            </Card>
          )}

          {runSegments.length === 0 && (m.analysis_summary?.segments.length ?? 0) > 0 && (
            <Card title="Analiz parçaları" description="Ardışık sahne grupları ayrı model isteğiyle analiz edilir.">
              <ul className="space-y-2 text-xs">
                {m.analysis_summary!.segments.map((s) => (
                  <li key={s.index} className="flex items-start justify-between gap-2">
                    <span className="tabular-nums text-slate-700">
                      #{s.index + 1} · {fmtClock(s.start, 0)}–{fmtClock(s.end, 0)} · {s.shots} sahne
                    </span>
                    <span className="text-right text-slate-500">
                      {s.model ?? "–"}
                      {s.correction_rounds ? ` · ${s.correction_rounds} düzeltme` : ""}
                      {s.errors ? <Icon name="alert" className="ml-1 inline h-3 w-3 text-rose-600" /> : null}
                    </span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

const SEGMENT_STATUS: Record<string, string> = {
  done: "bitti",
  running: "sürüyor",
  failed: "hata",
  error: "hata, yeniden denenecek",
  pending: "sırada",
};

function QualitySummary({ report }: { report: QualityReport }) {
  const sm = report.summary ?? {};
  const dur = (typeof sm.duration === "number" ? sm.duration : null) ?? report.duration_sec ?? null;
  if (typeof sm.usable_sec !== "number" && typeof sm.rejected_sec !== "number") {
    return <span className="text-slate-600">{report.rejected.length} pencere reddedildi</span>;
  }
  return (
    <span className="text-slate-600">
      {typeof sm.usable_sec === "number" && (
        <>
          <span className="font-medium text-emerald-700">{fmtSec(sm.usable_sec, 1)} sn kullanılabilir</span>
          {dur ? ` / ${fmtSec(dur, 1)} sn` : ""}
        </>
      )}
      {typeof sm.rejected_sec === "number" && (
        <>
          {" · "}
          <span className="font-medium text-rose-700">
            {fmtSec(sm.rejected_sec, 1)} sn reddedildi ({report.rejected.length} pencere)
          </span>
        </>
      )}
      {typeof (sm.leftover_sec ?? sm.leftovers_sec) === "number" && (
        <span title="Kullanılabilir ama klip olamayacak kadar kısa parçalar">
          {" · "}
          {fmtSec((sm.leftover_sec ?? sm.leftovers_sec) as number, 1)} sn kısa artık
        </span>
      )}
      {report.sharp_media_median != null && (
        <span className="text-slate-400"> · keskinlik medyanı {fmtNum(report.sharp_media_median, 1)}</span>
      )}
    </span>
  );
}

function PlayButton({ onClick, disabled }: { onClick: () => void; disabled?: boolean }) {
  return (
    <Button size="xs" variant="ghost" icon="play" disabled={disabled} onClick={onClick} aria-label="Bu aralığı oynat">
      Oynat
    </Button>
  );
}

function isSuperseded(c: ClipSummary): boolean {
  return (c.exclusion_reason ?? "").startsWith("superseded");
}

function isActive(a: Range | null, b: Range): boolean {
  return !!a && a.start === b.start && a.end === b.end;
}

/** A short leftover next to a rejected stretch: value/threshold are seconds, not the neighbour's measure. */
function isShortTail(r: { rule?: string | null }): boolean {
  return /^rest of the shot shorter/i.test(r.rule ?? "");
}

/** "span excluded by user: <note>" -> "<note>" */
function exclusionNote(rule: string | null | undefined): string | null {
  if (!rule) return null;
  const i = rule.indexOf(":");
  const note = (i >= 0 ? rule.slice(i + 1) : rule).trim();
  return note || null;
}

function mostCommon(xs: string[]): string | null {
  const c = countBy(xs);
  let best: string | null = null;
  for (const [k, n] of Object.entries(c)) if (best === null || n > c[best]) best = k;
  return best;
}

function countBy(keys: string[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (const k of keys) out[k] = (out[k] ?? 0) + 1;
  return out;
}
