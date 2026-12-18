"use client";

// Final-video quality review (UC13 extension; advisory, never blocks approval).
// Contract: backend/app/api/creative_review_routes.py, app/p3_analysis/creative_review.py.
// The model only answers fixed-choice questions on the rendered ad; every check level is computed by code from
// config/settings/final_video_review.json (and selection / render / feature_scoring), each with its rule and source.

import { Fragment, useState } from "react";
import { useToast } from "@/components/toast";
import { Badge, Button, Card, Disclosure, ErrorBox, Spinner, cx } from "@/components/ui";
import { errorMessage, request } from "@/lib/api";
import { formatDate, usePoll } from "@/lib/useLoad";

export interface ReviewCheck {
  id: string;
  kind: string;
  level: "ok" | "warning" | string;
  value: unknown;
  rule: string;
  source: string;
  evidence: { answers: Record<string, string | null>; members: Record<string, Record<string, string | null>>; rationale?: Rationale | string | null } | null;
}

export type Rationale = { text: string; at_sec?: number | null };

export interface RoleScoreTrace {
  score: number;
  terms?: unknown[];
  steps: string[];
  sources: string[];
}

export interface CreativeReview {
  status: "none" | "queued" | "running" | "done" | "failed" | string;
  error?: string;
  generated_at?: number;
  updated_at?: number;
  weak?: boolean;
  checks?: ReviewCheck[];
  windows?: Record<string, [number, number]>;
  mode?: string;
  degraded?: boolean;
  model_version?: string;
  members?: { provider: string; model_version: string; input_mode: string; correction_rounds: number; unresolved_errors?: string[] }[];
  merge?: { disagreements?: unknown[]; basis?: unknown; votes?: unknown } | null;
  route?: { attempts?: { provider: string; role?: string; status?: string; kind?: string; reason?: string }[] } | null;
  scores?: { goal?: string; role_scores?: Record<string, RoleScoreTrace>; quality_gate?: { passed: boolean; reason?: string } };
  rationales?: Record<string, Rationale | null>;
  versions?: Record<string, string>;
}

export const reviewApi = {
  get: (creativeId: number) => request<CreativeReview>("GET", `/creatives/${creativeId}/review`),
  start: (creativeId: number) => request<{ status: string }>("POST", `/creatives/${creativeId}/review`),
};

/** Turkish names for the check ids in final_video_review.json -> checks (fallback: the id itself). */
const CHECK_LABEL: Record<string, string> = {
  hook_role_score: "Açılış (hook) rol puanı",
  closing_role_score: "Kapanış rol puanı",
  hook_type_present: "Açılışta hook türü var",
  technical_gate: "Teknik kalite kapısı",
  text_legible: "Metin okunur",
  text_not_obstructed: "Metin engellenmiyor",
  cta_visible: "CTA görünür",
  brand_at_end: "Sonda marka var",
  no_static_stretch: "Uzun durağan bölüm yok",
  no_repetition: "Tekrar eden çekim yok",
  no_cut_mid_action: "Hareket ortasında kesme yok",
  no_dark_frames: "Karanlık kare yok",
  duration_on_target: "Süre hedefte",
  audio_present: "Ses var",
  loudness_on_target: "Ses yüksekliği hedefte",
};
const WINDOW_LABEL: Record<string, string> = { opening: "açılış", closing: "kapanış", whole: "tüm video", technical: "teknik", pacing: "tempo" };

function fmtValue(v: unknown): string {
  if (v === null || v === undefined) return "–";
  if (v === "not applicable") return "uygulanmaz";
  if (typeof v === "number") return String(Math.round(v * 100) / 100);
  if (Array.isArray(v)) return v.length ? v.join(", ") : "yok";
  if (typeof v === "object") return Object.entries(v as Record<string, unknown>).map(([k, x]) => `${k}: ${fmtValue(x)}`).join(" · ");
  return String(v);
}

export function QualityReviewCard({ creativeId, canStart, onSeek }: { creativeId: number; canStart: boolean; onSeek?: (sec: number) => void }) {
  const toast = useToast();
  const review = usePoll<CreativeReview>(() => reviewApi.get(creativeId), [creativeId], (r) => r.status === "queued" || r.status === "running");
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const r = review.data;
  const busy = r?.status === "queued" || r?.status === "running";

  async function start() {
    setStarting(true);
    setError(null);
    try {
      await reviewApi.start(creativeId);
      toast.info("Kalite incelemesi kuyruğa alındı", "Video model tarafından izlenir; kontroller kodla hesaplanır.");
      await review.reload();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setStarting(false);
    }
  }

  const checks = r?.checks ?? [];
  const warnings = checks.filter((c) => c.level !== "ok");

  return (
    <Card
      title="Son video kalite raporu"
      icon="shield"
      description="Danışma amaçlıdır; onayı engellemez. Model yalnızca gözlem cevaplar, seviyeleri kod belirler."
      actions={
        canStart && (
          <Button size="xs" variant="secondary" icon="refresh" loading={starting || busy} disabled={starting || busy} onClick={() => void start()}>
            {r?.status === "done" || r?.status === "failed" ? "Yeniden çalıştır" : "Çalıştır"}
          </Button>
        )
      }
    >
      <ErrorBox message={review.error ?? error} onRetry={review.error ? () => void review.reload() : undefined} />
      {review.pollError && <p className="mb-2 text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor…</p>}
      {!r ? (
        review.loading && <Spinner />
      ) : r.status === "none" ? (
        <p className="text-sm text-slate-500">Bu video henüz incelenmedi.</p>
      ) : busy ? (
        <div className="flex items-center gap-2 text-sm text-slate-600">
          <Spinner /> {r.status === "queued" ? "Kuyrukta…" : "Video inceleniyor…"}
        </div>
      ) : r.status === "failed" ? (
        <ErrorBox message={`İnceleme başarısız: ${r.error ?? "bilinmeyen hata"}`} />
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={r.weak ? "danger" : warnings.length ? "warning" : "success"}>
              {r.weak ? "Zayıf video" : warnings.length ? `${warnings.length} uyarı` : "Uyarı yok"}
            </Badge>
            <span className="text-sm text-slate-600">
              {checks.length - warnings.length}/{checks.length} kontrol geçti
            </span>
            {r.degraded && <Badge tone="warning">Kısıtlı mod (bir sağlayıcı yanıt vermedi)</Badge>}
            {(r.members ?? []).length > 0 && (
              <span className="text-xs text-slate-500">
                {r.mode === "ensemble" ? "Topluluk" : "Model"}: {r.members!.map((m) => m.provider).join(", ")}
              </span>
            )}
          </div>

          <ul className="divide-y divide-slate-100 rounded-lg ring-1 ring-slate-200">
            {[...warnings, ...checks.filter((c) => c.level === "ok")].map((c) => (
              <CheckRow key={c.id} check={c} windows={r.windows} onSeek={onSeek} />
            ))}
          </ul>

          {r.scores?.role_scores && (
            <Disclosure title="Hook ve kapanış rol puanları (kod hesabı, T3.4)">
              <div className="space-y-3">
                {Object.entries(r.scores.role_scores).map(([role, rs]) => (
                  <div key={role} className="text-xs">
                    <div className="font-medium text-slate-800">
                      {role === "hook" ? "Hook" : role === "closing" ? "Kapanış" : role}: RS = {Math.round(rs.score * 100) / 100}
                    </div>
                    <ol className="mt-1 list-decimal space-y-0.5 pl-5 font-mono text-slate-600">
                      {rs.steps.map((st, i) => (
                        <li key={i}>{st}</li>
                      ))}
                    </ol>
                    {rs.sources.length > 0 && <div className="mt-1 text-slate-500">Kaynak: {rs.sources.join("; ")}</div>}
                  </div>
                ))}
              </div>
            </Disclosure>
          )}

          {r.merge && (r.merge.disagreements?.length ?? 0) > 0 && (
            <p className="text-xs text-amber-700">
              Topluluk üyeleri {r.merge.disagreements!.length} soruda ayrıştı; her soru ensemble_rule ile karara bağlandı (oybirliği / çoğunluk / temkinli).
            </p>
          )}
          {r.degraded && (r.route?.attempts?.length ?? 0) > 0 && (
            <p className="text-xs text-amber-700">
              Sağlayıcı denemeleri: {r.route!.attempts!.map((a) => `${a.provider} ${a.status ?? ""}${a.reason ? ` (${a.reason})` : ""}`).join(" · ")}
            </p>
          )}
          {(r.members ?? []).length === 1 && r.members![0].provider === "glm" && (
            <p className="text-xs text-slate-500">
              Bilinen sınır: yalnız GLM ile yapılan inceleme videonun en sonundaki kısa end card'ı kaçırıp CTA uyarısı verebilir.
            </p>
          )}

          <Disclosure title="Model ve sürümler">
            <dl className="grid gap-x-4 gap-y-1 text-xs sm:grid-cols-[auto_1fr]">
              <dt className="text-slate-500">Mod</dt>
              <dd>{r.mode === "ensemble" ? "Topluluk" : "Tek model"}</dd>
              <dt className="text-slate-500">Model</dt>
              <dd className="font-mono">{r.model_version ?? "–"}</dd>
              {(r.members ?? []).map((m) => (
                <Fragment key={m.provider}>
                  <dt className="text-slate-500">{m.provider}</dt>
                  <dd className="font-mono">
                    {m.model_version} · {m.input_mode} · düzeltme turu {m.correction_rounds}
                    {(m.unresolved_errors?.length ?? 0) > 0 && <span className="text-amber-700"> · çözülmemiş {m.unresolved_errors!.length}</span>}
                  </dd>
                </Fragment>
              ))}
              {Object.entries(r.versions ?? {}).map(([k, v]) => (
                <Fragment key={k}>
                  <dt className="text-slate-500">{k}</dt>
                  <dd className="font-mono">{v}</dd>
                </Fragment>
              ))}
              {r.generated_at && (
                <>
                  <dt className="text-slate-500">Oluşturulma</dt>
                  <dd>{formatDate(new Date(r.generated_at * 1000).toISOString())}</dd>
                </>
              )}
            </dl>
          </Disclosure>
        </div>
      )}
    </Card>
  );
}

function RationaleLine({ rationale, onSeek }: { rationale?: Rationale | string | null; onSeek?: (sec: number) => void }) {
  if (!rationale) return null;
  const r = typeof rationale === "string" ? { text: rationale, at_sec: null } : rationale;
  if (!r.text) return null;
  return (
    <p className="mt-1.5 whitespace-pre-line font-sans text-slate-600">
      Gerekçe: {r.text}
      {typeof r.at_sec === "number" && (
        <>
          {" "}
          {onSeek ? (
            <button type="button" className="font-medium text-indigo-700 hover:underline" onClick={() => onSeek(r.at_sec as number)}>
              ({r.at_sec.toFixed(1)} sn)
            </button>
          ) : (
            <span>({r.at_sec.toFixed(1)} sn)</span>
          )}
        </>
      )}
    </p>
  );
}

function CheckRow({ check, windows, onSeek }: { check: ReviewCheck; windows?: Record<string, [number, number]>; onSeek?: (sec: number) => void }) {
  const [open, setOpen] = useState(false);
  const warn = check.level !== "ok";
  const ev = check.evidence;
  const winKey = check.id.startsWith("hook") ? "opening" : check.id.startsWith("closing") || check.id === "brand_at_end" ? "closing" : null;
  const win = winKey ? windows?.[winKey] : undefined;
  return (
    <li className="px-3 py-2.5">
      <button type="button" className="flex w-full items-start gap-2 text-left" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className={cx("mt-1 h-2 w-2 shrink-0 rounded-full", warn ? "bg-amber-500" : "bg-emerald-500")} />
        <span className="min-w-0 flex-1">
          <span className="text-sm font-medium text-slate-800">{CHECK_LABEL[check.id] ?? check.id}</span>
          <span className="ml-2 text-xs text-slate-500">{fmtValue(check.value)}</span>
        </span>
        <Badge tone={warn ? "warning" : "success"}>{warn ? "Uyarı" : "Tamam"}</Badge>
      </button>
      {open && (
        <div className="ml-4 mt-2 space-y-2 text-xs text-slate-600">
          <div>
            <span className="font-medium text-slate-700">Kural (kod):</span> <span className="font-mono">{check.rule}</span>
          </div>
          <div>
            <span className="font-medium text-slate-700">Kaynak:</span> {check.source}
          </div>
          {win && onSeek && (
            <button type="button" className="font-medium text-indigo-700 hover:underline" onClick={() => onSeek(win[0])}>
              {WINDOW_LABEL[winKey!]} penceresine git ({win[0].toFixed(1)}–{win[1].toFixed(1)} sn)
            </button>
          )}
          {ev && Object.keys(ev.answers).length > 0 && (
            <div className="rounded-md bg-slate-50 p-2 ring-1 ring-slate-200">
              <div className="mb-1 font-medium text-slate-700">Model gözlemi</div>
              <ul className="space-y-0.5 font-mono">
                {Object.entries(ev.answers).map(([q, a]) => (
                  <li key={q}>
                    {q} = {a ?? "–"}
                    {Object.keys(ev.members).length > 1 && (
                      <span className="text-slate-400"> ({Object.entries(ev.members).map(([m, x]) => `${m}: ${x[q] ?? "–"}`).join(", ")})</span>
                    )}
                  </li>
                ))}
              </ul>
              <RationaleLine rationale={ev.rationale} onSeek={onSeek} />
            </div>
          )}
        </div>
      )}
    </li>
  );
}
