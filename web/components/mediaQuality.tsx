"use client";

// Upload limits, analysis stage progress, per-media cost and the rejection (quality) report (R8).
// Limits come from config/settings/upload.json via GET /api/media-limits. Progress, cost and the rejection report
// are written by the analysis pipeline; every field is optional here, so a missing
// one reads "henüz ölçülmedi" instead of breaking the page.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { fmtNum } from "@/components/media";
import { Badge, Callout, ProgressBar, cx } from "@/components/ui";
import { EXCLUSION_REASON_LABEL } from "@/lib/labels";
import {
  mediaApi,
  type Media,
  type MediaCost,
  type MediaProgress,
  type MediaStage,
  type ProcessingProgress,
  type ProgressSegment,
  type QualityCheck,
  type RejectedWindow,
  type UploadLimits,
} from "@/lib/api";

// ---------------------------------------------------------------- formatting

/** 75.4 -> "1:15.4", 3725 -> "1:02:05". */
export function fmtClock(sec: number | null | undefined, digits = 1): string {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "–";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  const ss = s.toFixed(h ? 0 : digits).padStart(h ? 2 : digits ? 3 + digits : 2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function fmtDuration(sec: number): string {
  if (sec < 60) return `${Math.round(sec)} sn`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return s ? `${m} dk ${s} sn` : `${m} dk`;
}

export function fmtSize(bytes: number): string {
  const mb = bytes / 1024 / 1024;
  const trim = (v: number, d: number) => v.toFixed(d).replace(/\.?0+$/, "");
  return mb >= 1024 ? `${trim(mb / 1024, 2)} GB` : `${trim(mb, 1)} MB`;
}

export function usd(v: number | null | undefined): string {
  if (v === null || v === undefined) return "–";
  return `$${v < 1 ? v.toFixed(3).replace(/0$/, "") : v.toFixed(2)}`;
}

// ---------------------------------------------------------------- upload limits

export function useUploadLimits(): UploadLimits | null {
  const [limits, setLimits] = useState<UploadLimits | null>(null);
  useEffect(() => {
    let cancelled = false;
    mediaApi
      .limits()
      .then((l) => !cancelled && setLimits(l))
      .catch(() => undefined); // older API without the route: the server still checks
    return () => {
      cancelled = true;
    };
  }, []);
  return limits;
}

/** Reads the duration in the browser (no upload needed); null when the browser cannot decode the container. */
function readDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const v = document.createElement("video");
    const done = (d: number | null) => {
      URL.revokeObjectURL(url);
      v.removeAttribute("src");
      resolve(d);
    };
    const timer = window.setTimeout(() => done(null), 8000);
    v.preload = "metadata";
    v.onloadedmetadata = () => {
      window.clearTimeout(timer);
      done(Number.isFinite(v.duration) ? v.duration : null);
    };
    v.onerror = () => {
      window.clearTimeout(timer);
      done(null);
    };
    v.src = url;
  });
}

export interface FileCheck {
  size: number;
  duration: number | null;
  /** Blocks the upload (the server would refuse it). */
  blockers: string[];
  /** Upload allowed, but the user should know. */
  warnings: string[];
  checking: boolean;
}

/** Checks a picked file against the upload limits before any byte is sent. */
export function useFileCheck(file: File | null, isVideo: boolean, limits: UploadLimits | null): FileCheck | null {
  const [duration, setDuration] = useState<{ file: File; d: number | null } | null>(null);

  useEffect(() => {
    if (!file || !isVideo) return;
    let cancelled = false;
    void readDuration(file).then((d) => !cancelled && setDuration({ file, d }));
    return () => {
      cancelled = true;
    };
  }, [file, isVideo]);

  if (!file) return null;
  const checking = isVideo && duration?.file !== file;
  const d = isVideo && duration?.file === file ? duration.d : null;
  const blockers: string[] = [];
  const warnings: string[] = [];
  if (limits) {
    const capMb = isVideo ? limits.video_max_size_mb : limits.image_max_size_mb;
    if (file.size > capMb * 1024 * 1024) {
      blockers.push(
        `Dosya ${fmtSize(file.size)}; tarayıcıdan yükleme sınırı ${fmtSize(capMb * 1024 * 1024)}.` +
          (isVideo ? " Dosyayı data/inbox klasörüne kopyalayıp aşağıdan içe aktarın." : ""),
      );
    }
    if (isVideo && d !== null) {
      if (d > limits.video_max_duration_sec) {
        blockers.push(
          `Video ${fmtDuration(d)}; en fazla ${fmtDuration(limits.video_max_duration_sec)} kabul edilir. Videoyu kırpın ya da parçalara bölün.`,
        );
      } else if (d > limits.video_long_warning_sec) {
        warnings.push(
          `Uzun video (${fmtDuration(d)}). Analiz parçalar halinde yapılır ve birkaç dakikadan uzun sürebilir; ` +
            "aşamaları medya tablosunda ve dosyanın kalite raporunda izleyebilirsiniz.",
        );
      }
    }
  }
  if (isVideo && !checking && d === null) {
    warnings.push("Süre tarayıcıda okunamadı (ör. MKV/AVI); süre sınırını sunucu yükleme sonunda kontrol eder.");
  }
  return { size: file.size, duration: d, blockers, warnings, checking };
}

export function LimitsHint({ limits, isVideo }: { limits: UploadLimits | null; isVideo: boolean }) {
  if (!limits) return null;
  return isVideo ? (
    <>
      Video en fazla {fmtSize(limits.video_max_size_mb * 1024 * 1024)} ve {fmtDuration(limits.video_max_duration_sec)}
    </>
  ) : (
    <>Görsel en fazla {fmtSize(limits.image_max_size_mb * 1024 * 1024)}</>
  );
}

export function FileCheckNotes({ check }: { check: FileCheck | null }) {
  if (!check) return null;
  return (
    <div className="space-y-2">
      {check.blockers.map((b) => (
        <Callout key={b} tone="danger" title="Bu dosya yüklenemez">
          {b}
        </Callout>
      ))}
      {check.warnings.map((w) => (
        <Callout key={w} tone="warning">
          {w}
        </Callout>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------- stage progress

export const STAGE_LABEL: Record<string, string> = {
  upload: "Yükleme",
  preprocess: "Ön işleme (önizleme, sahneler, döküm)",
  finish: "Klip ölçümleri ve kayıt",
  probe: "Dosya bilgisi",
  proxy: "Önizleme kopyası",
  shots: "Sahne tespiti",
  prefilter: "Teknik ön eleme",
  measures_tech: "Teknik ölçümler",
  keyframes: "Anahtar kareler",
  transcript: "Konuşma dökümü",
  beats: "Ritim",
  analysis: "Model analizi",
  scoring: "Puanlama",
  measures: "Klip ölçümleri",
  overlay: "Arayüz katmanı kontrolü",
  thumbnails: "Küçük resimler",
  done: "Tamamlandı",
};

const UNIT_LABEL: Record<string, string> = { segment: "parça", shot: "sahne", window: "pencere", clip: "klip" };

function stageLabel(key: string) {
  return STAGE_LABEL[key] ?? key.replace(/_/g, " ");
}

const STAGE_TONE: Record<string, "success" | "warning" | "danger" | "neutral" | "accent"> = {
  done: "success",
  running: "accent",
  failed: "danger",
  skipped: "neutral",
  pending: "neutral",
  paused: "warning",
  held: "warning",
};

const STAGE_STATUS_LABEL: Record<string, string> = {
  done: "bitti",
  running: "sürüyor",
  failed: "hata",
  skipped: "atlandı",
  pending: "sırada",
  paused: "duraklatıldı",
  held: "bekletiliyor",
};

const RUN_STAGES = ["preprocess", "analysis", "finish"] as const;

function iso(t: number | string | null | undefined): string | null {
  if (t === null || t === undefined) return null;
  return typeof t === "number" ? new Date(t * 1000).toISOString() : t;
}

/**
 * One progress shape for the panel. The analysis pipeline stores MEDIA.processing_progress as
 * {stage: preprocess|analysis|finish|done|failed|paused, segments[], done, total, …}; it is turned into the stage list
 * here (stages before the current one are done, the analysis stage counts segments). A `progress.stages` list, if the
 * backend ever sends one, is used as is.
 */
export function progressOf(m: Pick<Media, "progress" | "processing_progress" | "processing_error">): MediaProgress | null {
  if (m.progress?.stages?.length) return m.progress;
  const p: ProcessingProgress | null | undefined = m.processing_progress;
  if (!p || !p.stage) return null;
  const cur = p.stage;
  const at = RUN_STAGES.indexOf(cur as (typeof RUN_STAGES)[number]);
  // failed/paused: the stage that stopped is the first one not finished (segments tell if analysis started)
  const segs = p.segments ?? [];
  const failedAt = RUN_STAGES.indexOf((p.failed_stage ?? "") as (typeof RUN_STAGES)[number]);
  const stoppedAt =
    at >= 0
      ? at
      : cur === "done"
        ? RUN_STAGES.length
        : failedAt >= 0
          ? failedAt
          : segs.length
            ? segs.every((s) => s.status === "done")
              ? 2
              : 1
            : 0;
  const stages: MediaStage[] = RUN_STAGES.map((key, i) => {
    let status: string = i < stoppedAt ? "done" : i === stoppedAt ? "running" : "pending";
    if (i === stoppedAt && cur === "failed") status = "failed";
    if (i === stoppedAt && cur === "paused") status = "paused";
    if (i === stoppedAt && (cur === "held" || ((cur === "failed" || cur === "paused") && isHeld(m)))) status = "held";
    const st: MediaStage = { key, status };
    if (key === "analysis" && (p.total ?? segs.length)) {
      st.done = p.done ?? segs.filter((s) => s.status === "done").length;
      st.total = p.total ?? segs.length;
      st.unit = "segment";
    }
    if (i === stoppedAt && p.message) st.error = cur === "failed" || cur === "paused" || cur === "held" ? p.message : null;
    return st;
  });
  if (at === 0) stages[0].started_at = iso(p.started_at);
  return { stage: cur, updated_at: iso(p.updated_at), stages };
}

export function segmentsOf(m: Pick<Media, "processing_progress">): ProgressSegment[] {
  return m.processing_progress?.segments ?? [];
}

/**
 * A run deliberately held by an operator: the stop message starts with "held". It is not a failure and
 * must not be resumed from the panel.
 */
export function isHeld(m: Pick<Media, "processing_progress" | "processing_error">): boolean {
  if (m.processing_progress?.stage === "held") return true; // explicit marker
  const msg = m.processing_progress?.message ?? m.processing_error ?? "";
  return /^held\b/i.test(msg.trim());
}

/** A run that stopped and can continue where it left off (POST /media/{id}/resume). Never for a held run. */
export function canResume(
  m: Pick<Media, "processing_progress" | "processing_status" | "processing_error" | "rights_cleared" | "type">,
): boolean {
  const st = m.processing_progress?.stage;
  return (
    m.type === "video" &&
    m.rights_cleared &&
    m.processing_status !== "processing" &&
    (st === "paused" || st === "failed") &&
    !isHeld(m)
  );
}

/** The rows of a rejected window: a `checks` list, or the single measurement the analysis writes. */
export function checksOf(r: RejectedWindow): QualityCheck[] {
  if (r.checks?.length) return r.checks;
  if (!r.measure) return [];
  return [{ measure: r.measure, value: r.value ?? null, threshold: r.threshold ?? null, source: r.source ?? null }];
}

function elapsed(st: MediaStage): string | null {
  if (!st.started_at) return null;
  const end = st.finished_at ? Date.parse(st.finished_at) : Date.now();
  const sec = (end - Date.parse(st.started_at)) / 1000;
  return Number.isFinite(sec) && sec >= 0 ? fmtDuration(sec) : null;
}

/** Overall fraction: finished stages count 1, the running one its done/total. */
export function progressFraction(p: MediaProgress | null | undefined): number | null {
  const st = p?.stages ?? [];
  if (!st.length) return null;
  let sum = 0;
  for (const s of st) {
    if (s.status === "done" || s.status === "skipped") sum += 1;
    else if (s.status === "running" && s.total) sum += Math.min(1, (s.done ?? 0) / s.total);
  }
  return sum / st.length;
}

/** One line for tables: "Model analizi · 3/9 parça" plus a thin bar. */
export function StageProgressInline({ progress }: { progress: MediaProgress | null | undefined }) {
  const st = progress?.stages ?? [];
  if (!st.length) return null;
  const running =
    st.find((s) => s.status === "running") ??
    st.find((s) => s.status === "failed" || s.status === "paused" || s.status === "held");
  const doneN = st.filter((s) => s.status === "done" || s.status === "skipped").length;
  const frac = progressFraction(progress) ?? 0;
  return (
    <div className="mt-1 w-44">
      <div className="truncate text-[11px] text-slate-600">
        {running ? stageLabel(running.key) : progress?.stage ? stageLabel(progress.stage) : "Aşamalar"}
        {running?.total ? ` · ${running.done ?? 0}/${running.total} ${UNIT_LABEL[running.unit ?? ""] ?? ""}` : ""}
        <span className="text-slate-400">
          {" "}
          ({doneN}/{st.length})
        </span>
      </div>
      <ProgressBar value={frac} tone={running?.status === "failed" ? "danger" : "accent"} />
    </div>
  );
}

/** Full list of stages for the media page. */
export function StageList({ progress }: { progress: MediaProgress | null | undefined }) {
  const st = progress?.stages ?? [];
  if (!st.length) {
    return (
      <p className="text-sm text-slate-500">
        Aşama bilgisi henüz yok. Analiz servisi aşamaları kaydetmeye başladığında burada adım adım görünür.
      </p>
    );
  }
  return (
    <ol className="space-y-2">
      {st.map((s, i) => {
        const tone = STAGE_TONE[s.status] ?? "neutral";
        const frac = s.total ? Math.min(1, (s.done ?? 0) / s.total) : s.status === "done" ? 1 : 0;
        const time = elapsed(s);
        return (
          <li key={s.key} className="flex items-start gap-3">
            <span
              className={cx(
                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold ring-1 ring-inset",
                s.status === "done"
                  ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
                  : s.status === "running"
                    ? "bg-indigo-50 text-indigo-700 ring-indigo-200"
                    : s.status === "failed"
                      ? "bg-rose-50 text-rose-700 ring-rose-200"
                      : "bg-slate-50 text-slate-400 ring-slate-200",
              )}
            >
              {s.status === "done" ? <Icon name="check" className="h-3 w-3" /> : i + 1}
            </span>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-x-2 text-sm">
                <span className={cx("font-medium", s.status === "pending" ? "text-slate-500" : "text-slate-900")}>
                  {stageLabel(s.key)}
                </span>
                <Badge tone={tone}>{STAGE_STATUS_LABEL[s.status] ?? s.status}</Badge>
                {s.total ? (
                  <span className="text-xs tabular-nums text-slate-500">
                    {s.done ?? 0}/{s.total} {UNIT_LABEL[s.unit ?? ""] ?? s.unit ?? ""}
                  </span>
                ) : null}
                {time && <span className="text-xs text-slate-400">{time}</span>}
              </div>
              {s.status === "running" && s.total ? (
                <div className="mt-1 max-w-sm">
                  <ProgressBar value={frac} />
                </div>
              ) : null}
              {s.error && (
                <div className={cx("mt-1 text-xs", s.status === "held" ? "text-amber-700" : "text-rose-700")}>{s.error}</div>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

/** Third-party screen-content check of the run. */
export function ScreenCheckLine({ check }: { check: ProcessingProgress["screen_check"] }) {
  if (!check || !check.segments) return null;
  // checked counts clips, segments counts requests (one request covers several clips); only failures are open.
  const open = check.failed ?? 0;
  return (
    <div className="mt-3 space-y-2 border-t border-slate-100 pt-3 text-xs">
      <div className="flex justify-between gap-2 text-slate-600">
        <span>Ekran içeriği kontrolü</span>
        <span className="tabular-nums">
          {check.checked ?? 0} klip · {check.segments} istek · {check.yes ? `${check.yes} bulgu` : "bulgu yok"}
        </span>
      </div>
      {open > 0 && (
        <Callout tone="warning">
          Kontrol tamamlanmadı ({open} istek başarısız). Bu isteklerin klipleri, sürdürme başarılı olana kadar dışlı kalır.
        </Callout>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- cost

export function CostLine({ cost }: { cost: MediaCost | null | undefined }) {
  if (!cost || (cost.spent_usd == null && cost.estimate_usd == null)) return null;
  const over = cost.cap_usd != null && cost.spent_usd != null && cost.spent_usd > cost.cap_usd;
  return (
    <span className={cx("text-[11px] tabular-nums", over ? "text-rose-700" : "text-slate-500")}>
      {cost.spent_usd != null ? usd(cost.spent_usd) : `~${usd(cost.estimate_usd)}`}
      {cost.cap_usd != null ? ` / ${usd(cost.cap_usd)}` : ""}
    </span>
  );
}

const PASS_LABEL: Record<string, string> = {
  analysis: "Klip analizi",
  overlay: "Arayüz katmanı",
  screen_content: "Ekran içeriği kontrolü",
};

/** "screen_content_rerun_1_1" -> "Ekran içeriği kontrolü (yeniden, 1.1)" */
export function passLabel(key: string): string {
  if (PASS_LABEL[key]) return PASS_LABEL[key];
  const base = Object.keys(PASS_LABEL).find((b) => key.startsWith(`${b}_`));
  if (!base) return key.replace(/_/g, " ");
  let rest = key.slice(base.length + 1);
  const notes: string[] = [];
  if (rest.startsWith("rerun")) {
    notes.push("yeniden");
    rest = rest.slice("rerun".length).replace(/^_/, "");
  }
  if (/^\d+(_\d+)*$/.test(rest)) notes.push(rest.replace(/_/g, "."));
  else if (rest) notes.push(rest.replace(/_/g, " "));
  return notes.length ? `${PASS_LABEL[base]} (${notes.join(", ")})` : PASS_LABEL[base];
}

export function CostPanel({
  cost,
  durationKnown = true,
  byPass,
}: {
  cost: MediaCost | null | undefined;
  durationKnown?: boolean;
  /** processing_progress.cost_by_pass of the last run */
  byPass?: Record<string, number | null> | null;
}) {
  if (!cost || (cost.spent_usd == null && cost.estimate_usd == null && cost.cap_usd == null)) {
    return (
      <p className="text-sm text-slate-500">
        Maliyet henüz ölçülmedi. Model çağrıları medya başına toplandığında harcanan tutar ve tavan burada görünür.
      </p>
    );
  }
  const frac = cost.cap_usd && cost.spent_usd != null ? cost.spent_usd / cost.cap_usd : null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 text-sm">
        <span>
          <span className="text-slate-500">Harcanan </span>
          {cost.spent_usd != null ? (
            <span className="font-semibold tabular-nums text-slate-900">{usd(cost.spent_usd)}</span>
          ) : (
            <span className="text-slate-500">henüz sayılmadı</span>
          )}
        </span>
        {cost.estimate_usd != null && durationKnown && (
          <span>
            <span className="text-slate-500">Tahmin </span>
            <span className="tabular-nums">{usd(cost.estimate_usd)}</span>
          </span>
        )}
        {cost.cap_usd != null && (
          <span>
            <span className="text-slate-500">Tavan </span>
            <span className="tabular-nums">{usd(cost.cap_usd)}</span>
          </span>
        )}
        {cost.calls != null && <span className="text-xs text-slate-500">{cost.calls} model çağrısı</span>}
      </div>
      {frac !== null && (
        <div className="max-w-sm">
          <ProgressBar value={Math.min(1, frac)} tone={frac > 1 ? "danger" : frac > 0.8 ? "warning" : "accent"} />
        </div>
      )}
      {byPass && Object.keys(byPass).length > 0 && (
        <ul className="space-y-0.5 text-xs text-slate-600">
          <li className="text-[11px] text-slate-400">Son çalışmanın geçişleri</li>
          {Object.entries(byPass).map(([k, v]) => (
            <li key={k} className="flex justify-between gap-2">
              <span>{passLabel(k)}</span>
              <span className="tabular-nums">{usd(v)}</span>
            </li>
          ))}
        </ul>
      )}
      {cost.basis && <p className="text-xs text-slate-500">Kaynak: {cost.basis}</p>}
    </div>
  );
}

// ---------------------------------------------------------------- rejection report (R8)

export const REJECT_REASON_LABEL: Record<string, string> = {
  black: "Siyah kare",
  frozen: "Donmuş görüntü",
  blur: "Bulanık",
  shake: "Titrek",
  underexposed: "Karanlık",
  overexposed: "Aşırı parlak",
  silence: "Sessiz",
  duplicate: "Tekrar eden görüntü",
  ...EXCLUSION_REASON_LABEL,
  too_short: "Çok kısa",
};

export const MEASURE_LABEL: Record<string, string> = {
  sharpness_rel: "Keskinlik (medya medyanına oran)",
  sharp_rel: "Keskinlik (medya medyanına oran)",
  "excluded span": "Dışlanan aralık",
  "ffmpeg blackdetect": "Siyah süre (sn)",
  "ffmpeg freezedetect": "Donma süresi (sn)",
  bright_p99: "En parlak %1'in parlaklığı",
  clipped_share: "Patlamış beyaz alan oranı",
  sharpness: "Keskinlik",
  luma: "Parlaklık",
  dark_ratio: "Karanlık alan oranı",
  bright_ratio: "Parlak alan oranı",
  black: "Siyah kare",
  frozen: "Donma",
  laplacian_var: "Keskinlik (Laplacian varyansı)",
  shake: "Titreme",
  jitter: "Titreme (kare genişliğine oran)",
  black_ratio: "Siyah kare oranı",
  freeze_sec: "Donma süresi",
  clipped_highlights: "Patlamış parlak alan oranı",
  crushed_shadows: "Ezik gölge oranı",
  mean_luma: "Ortalama parlaklık",
  loudness_lufs: "Ses seviyesi (LUFS)",
  silence_ratio: "Sessizlik oranı",
};

/** A rejected row that comes from an exclusion span (user or screen-content check), not from a measurement. */
export function isExclusionRow(r: { measure?: string | null; stage?: string | null }): boolean {
  return r.measure === "excluded span" || r.stage === "manual";
}

export function reasonLabel(r: string): string {
  return REJECT_REASON_LABEL[r] ?? r.replace(/_/g, " ");
}

export function measureLabel(m: string): string {
  return MEASURE_LABEL[m] ?? m.replace(/_/g, " ");
}

/** A <video> that can play exactly [start, end] and stop there. */
export function useRangePlayer() {
  const ref = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  const [range, setRange] = useState<{ start: number; end: number } | null>(null);
  const now = () => ref.current?.currentTime ?? null;

  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    const onTime = () => {
      if (stopAt.current !== null && v.currentTime >= stopAt.current) {
        v.pause();
        stopAt.current = null;
      }
    };
    v.addEventListener("timeupdate", onTime);
    return () => v.removeEventListener("timeupdate", onTime);
  });

  function play(start: number, end: number) {
    const v = ref.current;
    if (!v) return;
    setRange({ start, end });
    stopAt.current = end;
    v.currentTime = start;
    void v.play().catch(() => undefined);
    v.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  return { ref, play, range, now };
}

export function Timeline({
  duration,
  marks,
  active,
  onPick,
}: {
  duration: number;
  marks: { start: number; end: number; tone: "danger" | "warning" | "manual"; title: string }[];
  active?: { start: number; end: number } | null;
  onPick?: (m: { start: number; end: number }) => void;
}): ReactNode {
  if (!duration) return null;
  const pct = (t: number) => `${Math.max(0, Math.min(100, (t / duration) * 100))}%`;
  return (
    <div className="relative h-4 w-full overflow-hidden rounded bg-emerald-100 ring-1 ring-inset ring-emerald-200" aria-label="Zaman çizelgesi">
      {marks.map((m, i) => (
        <button
          key={i}
          type="button"
          title={m.title}
          onClick={() => onPick?.(m)}
          className={cx(
            "absolute top-0 h-full min-w-[2px]",
            m.tone === "danger"
              ? "bg-rose-500/80 hover:bg-rose-600"
              : m.tone === "manual"
                ? "bg-violet-600/80 hover:bg-violet-700"
                : "bg-amber-400/80 hover:bg-amber-500",
          )}
          style={{ left: pct(m.start), width: `calc(${pct(m.end)} - ${pct(m.start)})` }}
        />
      ))}
      {active && (
        <div
          className="pointer-events-none absolute top-0 h-full ring-2 ring-inset ring-indigo-600"
          style={{ left: pct(active.start), width: `calc(${pct(active.end)} - ${pct(active.start)})` }}
        />
      )}
    </div>
  );
}

export function checkText(c: { value: number | null; threshold: number | null; op?: string | null; unit?: string | null }) {
  const unit = c.unit ? ` ${c.unit}` : "";
  return `${fmtNum(c.value, 3)} ${c.op ?? "vs"} ${fmtNum(c.threshold, 3)}${unit}`;
}
