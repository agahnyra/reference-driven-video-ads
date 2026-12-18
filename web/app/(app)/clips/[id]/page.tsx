"use client";

// R8 score trace for one clip: model observations (fixed-option answers + rationale + timestamp) → code
// (T3.3 feature scores, T3.4 role scores) → rule sources. The model never scores; every number is code.

import { useParams } from "next/navigation";
import { useRef, useState, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { ScoreChip, fmtNum, fmtSec, humanize, useMediaToken } from "@/components/media";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  DescriptionList,
  ErrorBox,
  LinkButton,
  Loading,
  PageHeader,
  SectionTitle,
  StatusPill,
  Table,
  Td,
  Th,
  cx,
} from "@/components/ui";
import { FEATURES, errorMessage, mediaApi, type ClipDetail, type FeatureTrace, type MediaDetail } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CLIP_ROLE_LABEL, FEATURE_LABEL, GOAL_LABEL, exclusionReasonLabel, label } from "@/lib/labels";
import { useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

interface Loaded {
  clip: ClipDetail;
  media: MediaDetail;
}

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v);
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Indicators that feed a feature: keys of feature_trace[f].inputs (a "prefix:indicator" key counts
 * as the indicator) plus indicators named in the calculation steps (e.g. gate indicators).
 */
function indicatorsFor(trace: FeatureTrace | undefined, answers: Record<string, string>): string[] {
  if (!trace) return [];
  const names = Object.keys(answers);
  const found = new Set<string>();
  for (const key of Object.keys(trace.inputs ?? {})) {
    const k = key.includes(":") ? key.slice(key.lastIndexOf(":") + 1) : key;
    if (k in answers) found.add(k);
  }
  const text = (trace.steps ?? []).join("\n");
  for (const n of names) {
    if (!found.has(n) && new RegExp(`(^|[^A-Za-z0-9_])${escapeRe(n)}([^A-Za-z0-9_]|$)`).test(text)) found.add(n);
  }
  return names.filter((n) => found.has(n));
}

/** Provenance marker: what the model observed vs. what code computed (R8; the model observes, code judges). */
function Provenance({ kind, className }: { kind: "model" | "code"; className?: string }) {
  const model = kind === "model";
  return (
    <span
      title={
        model
          ? "Multimodal modelin sabit seçenekli cevabı ve kısa gerekçesi; model puan vermez."
          : "Ayar dosyalarındaki kurallarla deterministik kod tarafından hesaplandı."
      }
      className={cx(
        "inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ring-1 ring-inset",
        model ? "bg-sky-50 text-sky-700 ring-sky-200" : "bg-indigo-50 text-indigo-700 ring-indigo-200",
        className,
      )}
    >
      <Icon name={model ? "eye" : "cpu"} className="h-3 w-3" />
      {model ? "Model gözlemi" : "Kod hesabı"}
    </span>
  );
}

function SourceLine({ source, refText }: { source: ReactNode; refText?: ReactNode }) {
  return (
    <div className="text-xs text-slate-500">
      Kaynak: <span className="text-slate-700">{source || "–"}</span>
      {refText ? (
        <>
          {" "}
          · Referans: <span className="text-slate-700">{refText}</span>
        </>
      ) : null}
    </div>
  );
}

function AnswerValue({ value }: { value: string | undefined }) {
  return (
    <span className="inline-block rounded bg-sky-50 px-1.5 py-0.5 font-mono text-xs font-medium text-sky-800 ring-1 ring-inset ring-sky-200">
      {value ?? "–"}
    </span>
  );
}

export default function ClipDetailPage() {
  const params = useParams<{ id: string }>();
  const clipId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();

  const state = useLoad<Loaded>(async () => {
    const clip = await mediaApi.clip(clipId);
    const media = await mediaApi.get(clip.media_id);
    return { clip, media };
  }, [clipId]);
  const projectId = state.data?.media.project_id ?? null;
  const project = useProjectScope(projectId);
  const { token, error: tokenError } = useMediaToken(projectId);

  const videoRef = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  const [rescoring, setRescoring] = useState(false);

  function seek(sec: number, play = true, stop: number | null = null) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = sec;
    stopAt.current = stop;
    v.scrollIntoView({ behavior: "smooth", block: "nearest" });
    if (play) void v.play().catch(() => undefined);
  }

  async function rescore() {
    if (!projectId) return;
    setRescoring(true);
    try {
      const r = await mediaApi.rescore(projectId);
      toast.success(
        `${r.rescored} klip yeniden puanlandı`,
        "Projedeki klipler kayıtlı model cevaplarından, güncel kurallarla yeniden hesaplandı (model çağrısı yok).",
      );
      await state.reload();
    } catch (err) {
      toast.error("Yeniden puanlama başarısız", errorMessage(err));
    } finally {
      setRescoring(false);
    }
  }

  const crumbs = [
    { label: "Projeler", href: "/projects" },
    ...(projectId
      ? [
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Klip kütüphanesi", href: `/projects/${projectId}/library` },
        ]
      : []),
    { label: `Klip #${params.id}` },
  ];

  if (state.loading && !state.data) return <Loading />;
  if (state.error || !state.data) {
    return (
      <div>
        <PageHeader breadcrumbs={crumbs} title={`Klip #${params.id}`} />
        <ErrorBox message={state.error ?? "Klip bulunamadı."} onRetry={() => void state.reload()} />
      </div>
    );
  }

  const { clip: c, media } = state.data;
  const answers = c.indicator_responses ?? {};
  const meta = c.analysis_meta ?? {};
  const rolesMeta = (meta.roles ?? {}) as Record<string, unknown>;
  // Ensemble analysis: per-provider answers and the indicators they disagreed on (analysis_meta.ensemble).
  const ens = (meta.ensemble ?? null) as {
    rule?: string;
    degraded?: boolean;
    answers?: Record<string, { indicators?: Record<string, string> }>;
    disagreements?: string[];
    consistency_notes?: string[];
  } | null;
  const route = (meta.route ?? null) as { mode?: string; degraded?: boolean; selection_source?: string } | null;
  const disagree = new Set(ens?.disagreements ?? []);
  const ans = (k: string) => (
    <span className="inline-flex flex-wrap items-center gap-1">
      <AnswerValue value={answers[k]} />
      {ens?.answers && Object.keys(ens.answers).length > 1 && (
        <span className={disagree.has(k) ? "text-[11px] text-amber-700" : "text-[11px] text-slate-400"} title={disagree.has(k) ? "Topluluk üyeleri ayrıştı" : "Üyeler aynı cevabı verdi"}>
          ({Object.entries(ens.answers).map(([p, a]) => `${p}: ${a.indicators?.[k] ?? "–"}`).join(", ")}){disagree.has(k) ? " ≠" : ""}
        </span>
      )}
    </span>
  );
  const assigned = new Set<string>();
  const perFeature = FEATURES.map((f) => {
    const ind = indicatorsFor(c.feature_trace?.[f], answers);
    ind.forEach((i) => assigned.add(i));
    return { f, ind };
  });
  const unassigned = Object.keys(answers).filter((k) => !assigned.has(k));
  const roleRows = Object.entries(c.role_trace ?? {}).sort((a, b) => b[1].score - a[1].score);
  const tags = Object.entries(c.tags ?? {});
  const hooks = Object.entries(c.hook_types ?? {});
  const ruleKeys = Array.from(new Set([...Object.keys(c.rules_now ?? {}), ...Object.keys(c.rules_used ?? {})]));
  const goal = rolesMeta.goal;

  return (
    <div>
      <PageHeader
        breadcrumbs={crumbs}
        title={`Klip #${c.clip_id}`}
        subtitle={`${media.original_filename ?? `Medya #${media.media_id}`} · ${c.shot_order_index + 1}. çekim · ${fmtSec(
          c.start_time,
        )}–${fmtSec(c.end_time)} sn (${fmtSec(c.duration)} sn)`}
        meta={
          <>
            <StatusPill status={c.library_status} title={c.exclusion_reason ?? undefined} />
            {c.library_status === "excluded" && c.exclusion_reason && (
              <span className="text-xs text-rose-700" title={c.exclusion_reason}>
                {exclusionReasonLabel(c.exclusion_reason)}
              </span>
            )}
            {c.best_role && (
              <Badge tone="accent" title="En yüksek rol puanı (kod)">
                En iyi rol: {label(CLIP_ROLE_LABEL, c.best_role)}
              </Badge>
            )}
          </>
        }
        actions={
          <LinkButton href={`/projects/${media.project_id}/media`} variant="secondary" icon="upload">
            Medya dosyaları
          </LinkButton>
        }
      />

      <Callout tone="info" className="mb-4" title="Model gözlemler, kod puanlar">
        Multimodal model yalnızca gözlemlenebilir göstergelerle ilgili sabit soruları yanıtladı (evet/hayır veya üç
        seviye) ve zaman damgalı kısa bir gerekçe yazdı; hiçbir puan vermedi. Aşağıdaki tüm puanlar bu cevaplardan, ayar
        dosyalarındaki kurallarla deterministik kodla hesaplanır ve her kural kaynağını gösterir.
        <span className="mt-2 flex flex-wrap items-center gap-2">
          <Provenance kind="model" /> <span className="text-xs">modelin cevabı ve gerekçesi</span>
          <Provenance kind="code" className="ml-2" /> <span className="text-xs">kodun hesabı ve kural kaynağı</span>
        </span>
      </Callout>

      {c.needs_rescore && (
        <Callout
          tone="warning"
          className="mb-4"
          title="Kayıtlı puanlar güncel değil"
          action={
            canEdit && (
              <Button size="sm" variant="secondary" icon="refresh" loading={rescoring} onClick={() => void rescore()}>
                Yeniden puanla
              </Button>
            )
          }
        >
          Kayıtlı puanlar, güncel kurallardan veya kampanya hedefinden farklı bir sürümle hesaplanmış (aşağıdaki
          &quot;Kural sürümleri&quot; bölümüne bakın). Yeniden puanlama, kayıtlı model cevaplarından yeniden hesaplar; model
          çağrısı yapılmaz.
        </Callout>
      )}

      <div className="mb-8 grid gap-6 lg:grid-cols-5">
        <Card title="Önizleme videosu" icon="film" className="lg:col-span-3">
          <ErrorBox message={tokenError} />
          {!media.has_proxy ? (
            <p className="text-sm text-slate-500">Bu medya için önizleme (proxy) videosu yok.</p>
          ) : token ? (
            <video
              ref={videoRef}
              src={mediaApi.fileUrl(media.media_id, token, "proxy")}
              controls
              preload="metadata"
              className="w-full rounded-lg bg-black"
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = c.start_time;
              }}
              onTimeUpdate={(e) => {
                if (stopAt.current !== null && e.currentTarget.currentTime >= stopAt.current) {
                  e.currentTarget.pause();
                  stopAt.current = null;
                }
              }}
            />
          ) : (
            <Loading label="Video yükleniyor…" />
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            <Button size="sm" icon="play" onClick={() => seek(c.start_time, true, c.end_time)}>
              Klibi oynat ({fmtSec(c.start_time)}–{fmtSec(c.end_time)} sn)
            </Button>
            <Button size="sm" variant="secondary" onClick={() => seek(c.start_time, false)}>
              Başa git
            </Button>
            <Button size="sm" variant="secondary" onClick={() => seek(c.end_time, false)}>
              Sona git
            </Button>
          </div>
        </Card>

        <div className="space-y-6 lg:col-span-2">
          <Card title="Model gözlemleri" icon="eye" actions={<Provenance kind="model" />}>
            <DescriptionList
              columns={1}
              items={[
                { label: "Açıklama", value: c.description ?? "–" },
                {
                  label: "Etiketler",
                  value:
                    tags.length === 0 ? (
                      "–"
                    ) : (
                      <div className="flex flex-wrap gap-1">
                        {tags.map(([k, v]) => (
                          <span key={k} className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-700">
                            {humanize(k)}: {show(v)}
                          </span>
                        ))}
                      </div>
                    ),
                },
                {
                  label: "Hook türleri (model cevabı)",
                  value:
                    hooks.length === 0 ? (
                      "–"
                    ) : (
                      <div className="flex flex-wrap gap-1">
                        {hooks.map(([k, v]) => (
                          <Badge key={k} tone={v === "yes" ? "warning" : "neutral"}>
                            {humanize(k)}: {v}
                          </Badge>
                        ))}
                      </div>
                    ),
                },
              ]}
            />
          </Card>

          <Card title="Kalite kapısı" icon="shield" actions={<Provenance kind="code" />}>
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {c.quality_gate.included ? (
                <Badge tone="success">Kütüphaneye alındı</Badge>
              ) : (
                <Badge tone="danger">Elendi</Badge>
              )}
              {c.quality_gate.reason && <span className="text-slate-700">{c.quality_gate.reason}</span>}
            </div>
            <ThirdPartyCheckLine value={(meta.quality_gate as { third_party_check?: unknown } | undefined)?.third_party_check} />
            <div className="mt-2">
              <SourceLine source={show(c.quality_gate.source)} />
            </div>
          </Card>
        </div>
      </div>

      <SectionTitle>
        <span title="Rapor Tablo 3.3">Özellik puanları</span>
      </SectionTitle>
      <p className="-mt-1 mb-4 text-sm text-slate-500">
        Her özellik için: modelin gösterge sorularına verdiği cevaplar ve gerekçesi, ardından kodun bu cevaplardan
        yaptığı hesap ve kuralın kaynağı.
      </p>
      <div className="mb-8 grid gap-4 xl:grid-cols-2">
        {perFeature.map(({ f, ind }) => {
          const t = c.feature_trace?.[f];
          const stored = c.feature_scores?.[f];
          const rat = c.rationales?.[f];
          // Values the code derived (not a raw indicator name), e.g. "valence" or "arousal:<indicator>".
          const derived = Object.entries(t?.inputs ?? {}).filter(([k]) => !(k in answers));
          return (
            <section key={f} className="flex flex-col rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
              <header className="flex items-center justify-between gap-2 border-b border-slate-100 px-5 py-3.5">
                <h3 className="text-[15px] font-semibold text-slate-900" title={f}>
                  {label(FEATURE_LABEL, f)}
                </h3>
                <div className="flex items-center gap-2 text-xs text-slate-500">
                  {t && stored !== undefined && stored !== t.score && (
                    <span className="text-amber-700" title="Kayıtlı puan, şimdi yeniden hesaplanan puandan farklı">
                      kayıtlı {fmtNum(stored)}
                    </span>
                  )}
                  <span>Puan</span>
                  <ScoreChip value={t?.score ?? stored} title="Kodla hesaplanan özellik puanı (1–5)" />
                </div>
              </header>

              <div className="border-b border-slate-100 bg-sky-50/40 px-5 py-3">
                <Provenance kind="model" className="mb-2" />
                {ind.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Doğrudan eşlenen gösterge yok; &quot;Diğer gösterge cevapları&quot; bölümüne bakın.
                  </p>
                ) : (
                  <table className="w-full text-sm">
                    <tbody className="divide-y divide-sky-100">
                      {ind.map((k) => (
                        <tr key={k}>
                          <td className="py-1 pr-2 text-slate-600">{humanize(k)}</td>
                          <td className="py-1 pr-2">
                            {ans(k)}
                          </td>
                          <td className="py-1 text-right text-xs text-slate-500" title="Kodun bu cevaba verdiği değer">
                            {t && k in (t.inputs ?? {}) ? `değer ${show(t.inputs[k])}` : ""}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {rat && (
                  <p className="mt-2 text-sm text-slate-700">
                    <span className="text-xs font-medium text-slate-500">Gerekçe: </span>“{rat.text}”{" "}
                    <button
                      type="button"
                      onClick={() => seek(rat.at_sec)}
                      title="Videoda bu ana git"
                      className="ml-1 inline-flex items-center gap-1 whitespace-nowrap rounded bg-white px-1.5 py-0.5 text-xs font-medium text-indigo-700 ring-1 ring-inset ring-slate-200 hover:bg-indigo-50"
                    >
                      <Icon name="play" className="h-3 w-3" />
                      {fmtSec(rat.at_sec)} sn
                    </button>
                  </p>
                )}
              </div>

              <div className="flex-1 px-5 py-3">
                <Provenance kind="code" className="mb-2" />
                {derived.length > 0 && (
                  <div className="mb-1.5 text-xs text-slate-600">
                    Türetilen değerler: {derived.map(([k, v]) => `${humanize(k)} = ${show(v)}`).join(" · ")}
                  </div>
                )}
                {(t?.steps ?? []).length === 0 ? (
                  <p className="text-xs text-slate-500">Hesap adımı kaydı yok.</p>
                ) : (
                  <ol className="list-decimal space-y-0.5 pl-5 font-mono text-xs text-slate-700">
                    {(t?.steps ?? []).map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ol>
                )}
              </div>
              <div className="rounded-b-xl border-t border-slate-100 bg-slate-50/60 px-5 py-2.5">
                <SourceLine source={t?.source} refText={t?.ref} />
              </div>
            </section>
          );
        })}
      </div>

      {unassigned.length > 0 && (
        <Card
          title="Diğer gösterge cevapları"
          description="Belirli bir özelliğe doğrudan eşlenmeyen gözlem cevapları."
          icon="list"
          actions={<Provenance kind="model" />}
          className="mb-8"
        >
          <div className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-3">
            {unassigned.map((k) => (
              <div key={k} className="flex items-center justify-between gap-2 border-b border-slate-100 py-1">
                <span className="text-slate-600">{humanize(k)}</span>
                {ans(k)}
              </div>
            ))}
          </div>
        </Card>
      )}

      <SectionTitle actions={<Provenance kind="code" />}>
        <span title="Rapor Tablo 3.4">Rol puanları</span>
      </SectionTitle>
      <p className="-mt-1 mb-4 text-sm text-slate-500">
        Özellik puanlarının ağırlıklı toplamı; hedef:{" "}
        <span className="font-medium text-slate-700" title={show(goal)}>
          {typeof goal === "string" ? label(GOAL_LABEL, goal) : show(goal)}
        </span>
        {rolesMeta.dominant_hook_type ? <> · baskın hook türü: {humanize(String(rolesMeta.dominant_hook_type))}</> : null}
        . En iyi rol vurgulanır.
      </p>
      <div className="mb-8">
        <Table>
          <thead>
            <tr>
              <Th>Rol</Th>
              <Th>Puan</Th>
              <Th>Ağırlıklı terimler (özellik × ağırlık)</Th>
              <Th>Hesap adımları</Th>
              <Th>Kaynaklar</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {roleRows.map(([role, rt]) => {
              const best = role === c.best_role;
              const stored = c.role_scores?.[role];
              return (
                <tr key={role} className={best ? "bg-indigo-50/60" : undefined}>
                  <Td className="whitespace-nowrap font-medium text-slate-900">
                    <span title={role}>{label(CLIP_ROLE_LABEL, role)}</span>
                    {best && (
                      <Badge tone="accent" className="ml-1.5">
                        En iyi
                      </Badge>
                    )}
                  </Td>
                  <Td>
                    <span className="font-semibold tabular-nums">{fmtNum(rt.score)}</span>
                    {stored !== undefined && Math.abs(stored - rt.score) > 1e-6 && (
                      <div className="text-xs text-amber-700">kayıtlı {fmtNum(stored)}</div>
                    )}
                  </Td>
                  <Td>
                    <ul className="space-y-0.5 text-xs">
                      {rt.terms.map((term, i) => (
                        <li key={i}>
                          <span className="text-slate-600" title={term.feature}>
                            {label(FEATURE_LABEL, term.feature)}
                          </span>{" "}
                          <span className="tabular-nums">
                            {fmtNum(term.value)} × {fmtNum(term.weight)}
                          </span>
                          {term.note && <span className="text-slate-500"> ({term.note})</span>}
                        </li>
                      ))}
                    </ul>
                  </Td>
                  <Td>
                    <ol className="space-y-0.5 font-mono text-xs text-slate-700">
                      {rt.steps.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ol>
                  </Td>
                  <Td className="text-xs text-slate-600">{rt.sources.join("; ") || "–"}</Td>
                </tr>
              );
            })}
            {roleRows.length === 0 && (
              <tr>
                <Td colSpan={5} className="py-8 text-center text-slate-500">
                  Rol puanı yok.
                </Td>
              </tr>
            )}
          </tbody>
        </Table>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Analiz kaydı"
          description="Bu cevapları üreten model, talimat sürümü ve kullanılan kural sürümleri."
          icon="cpu"
        >
          <DescriptionList
            items={[
              { label: "Model sürümü", value: <span className="break-words">{show(c.model_version)}</span> },
              { label: "Talimat sürümü", value: <span className="break-words">{show(meta.instruction)}</span> },
              { label: "Sağlayıcı", value: show(meta.provider) },
              ...(route
                ? [
                    {
                      label: "Yönlendirme",
                      value: `${route.mode === "ensemble" ? "Topluluk" : "Tek model"} · seçim: ${route.selection_source ?? "–"}${route.degraded ? " · kısıtlı (bir sağlayıcı atlandı)" : ""}`,
                    },
                  ]
                : []),
              ...(ens
                ? [
                    {
                      label: "Topluluk",
                      value: (
                        <span className="break-words">
                          {Object.keys(ens.answers ?? {}).join(" + ") || "–"} · kural {show(ens.rule)} · {disagree.size} ayrışma
                          {(ens.consistency_notes?.length ?? 0) > 0 && ` · ${ens.consistency_notes!.join("; ")}`}
                        </span>
                      ),
                    },
                  ]
                : []),
              { label: "Girdi modu", value: show(meta.input_mode) },
              { label: "Segment", value: <span className="break-words">{show(meta.segment)}</span> },
              { label: "Düzeltme turu", value: show(meta.correction_rounds) },
              { label: "Kullanılan kural sürümleri", value: <span className="break-words">{show(meta.rules)}</span> },
              { label: "Rol kuralları", value: <span className="break-words">{show(rolesMeta.rules)}</span> },
              ...(meta.rule_notes !== undefined
                ? [{ label: "Kural notları", value: <span className="break-words">{show(meta.rule_notes)}</span> }]
                : []),
              ...(meta.llm_logs !== undefined
                ? [{ label: "LLM kayıtları", value: <span className="break-words">{show(meta.llm_logs)}</span> }]
                : []),
            ]}
          />
          <details className="mt-4 text-xs">
            <summary className="cursor-pointer text-slate-500 hover:text-slate-800">Ham analysis_meta</summary>
            <pre className="mt-2 max-h-96 overflow-auto rounded-lg bg-slate-50 p-2 text-slate-700 ring-1 ring-inset ring-slate-200">
              {JSON.stringify(meta, null, 2)}
            </pre>
          </details>
        </Card>

        <Card
          title="Kural sürümleri"
          description="Kayıtlı puanların hesaplandığı ayar sürümleri ile güncel sürümler."
          icon="sliders"
          actions={
            c.needs_rescore ? <Badge tone="warning">Güncel değil</Badge> : <Badge tone="success">Güncel</Badge>
          }
          bodyClassName="p-0"
        >
          <table className="min-w-full divide-y divide-slate-100 text-sm">
            <thead>
              <tr>
                <Th>Ayar dosyası</Th>
                <Th>Kayıtlı puanlarda</Th>
                <Th>Güncel</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {ruleKeys.map((k) => {
                const used = c.rules_used?.[k] ?? null;
                const now = c.rules_now?.[k] ?? null;
                return (
                  <tr key={k}>
                    <Td className="font-mono text-xs">{k}</Td>
                    <Td className={used !== now ? "font-medium text-amber-700" : undefined}>{show(used)}</Td>
                    <Td>{show(now)}</Td>
                  </tr>
                );
              })}
              {ruleKeys.length === 0 && (
                <tr>
                  <Td colSpan={3} className="py-6 text-center text-slate-500">
                    Kural sürümü kaydı yok.
                  </Td>
                </tr>
              )}
            </tbody>
          </table>
          <p className="border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
            {c.needs_rescore
              ? "Kayıtlı puanlar güncel kurallarla eşleşmiyor."
              : "Kayıtlı puanlar güncel kurallar ve hedefle eşleşiyor."}
          </p>
        </Card>
      </div>
    </div>
  );
}

/** analysis_meta.quality_gate.third_party_check: checked | required | "unchecked (legacy: …)". */
function ThirdPartyCheckLine({ value }: { value: unknown }) {
  if (typeof value !== "string" || !value) return null;
  const v = value.trim();
  const text =
    v === "checked"
      ? "yapıldı"
      : v === "required"
        ? "gerekli, henüz yapılmadı (klip bu yüzden dışlı kalır)"
        : v.startsWith("unchecked")
          ? `yapılmadı: kontrol eklenmeden önce analiz edildi, durumu korunur${v.includes(":") ? ` (${v.slice(v.indexOf(":") + 1).replace(/\)$/, "").trim()})` : ""}`
          : v;
  return (
    <p className="mt-2 text-xs text-slate-600">
      <span className="text-slate-500">Üçüncü kişi içeriği kontrolü: </span>
      {text}
    </p>
  );
}
