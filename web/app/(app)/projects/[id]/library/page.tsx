"use client";

// UC05 Review library report (DFD 3.0 output, store D3). Scores are code (T3.3/T3.4); the model only observed.

import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { FEATURE_ABBR, ScoreChip, fmtNum, fmtSec, useMediaToken } from "@/components/media";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  LinkButton,
  Loading,
  PageHeader,
  Segmented,
  Select,
  Stat,
  cx,
} from "@/components/ui";
import { CLIP_ROLES, FEATURES, errorMessage, mediaApi, type ClipSummary, type LibraryReport } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CLIP_ROLE_LABEL, FEATURE_LABEL, GOAL_LABEL, exclusionReasonLabel, humanizeKey, label } from "@/lib/labels";
import { useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

type StatusFilter = "all" | "included" | "excluded";

export default function LibraryPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();
  const project = useProjectScope(projectId);

  const [status, setStatus] = useState<StatusFilter>("all");
  const [role, setRole] = useState<string>("");
  const [minScore, setMinScore] = useState<string>("");
  const minNum = minScore.trim() === "" ? undefined : Number(minScore);

  const report = useLoad<LibraryReport>(
    () =>
      mediaApi.library(projectId, {
        status,
        role: role || undefined,
        min_role_score: role && minNum !== undefined && !Number.isNaN(minNum) ? minNum : undefined,
      }),
    [projectId, status, role, minScore],
  );
  const { token } = useMediaToken(projectId);
  const [rescoring, setRescoring] = useState(false);

  async function rescore() {
    setRescoring(true);
    try {
      const r = await mediaApi.rescore(projectId);
      toast.success(
        `${r.rescored} klip yeniden puanlandı`,
        "Kayıtlı model cevaplarından, güncel kurallarla (model çağrısı yok).",
      );
      await report.reload();
    } catch (err) {
      toast.error("Yeniden puanlama başarısız", errorMessage(err));
    } finally {
      setRescoring(false);
    }
  }

  const data = report.data;
  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Klip kütüphanesi" },
        ]}
        title="Klip kütüphanesi"
        subtitle="Analiz edilen klipler, özellik puanları (T3.3), rol puanları (T3.4) ve kalite kapısında elenenler."
        actions={
          canEdit && (
            <Button variant="secondary" icon="refresh" loading={rescoring} onClick={() => void rescore()}>
              Yeniden puanla
            </Button>
          )
        }
      />

      <Callout tone="info" className="mb-6" title="Model gözlemler, kod puanlar">
        Model her klip için yalnızca sabit cevaplı gözlem sorularını yanıtladı. Buradaki tüm puanlar bu cevaplardan ve
        ayar dosyalarındaki kurallardan kodla hesaplanır. Bir klibi açarak cevapları, hesap adımlarını ve her kuralın
        kaynağını görebilirsiniz.
      </Callout>

      {report.loading && !data ? (
        <Loading />
      ) : report.error && !data ? (
        <ErrorBox message={report.error} onRetry={() => void report.reload()} />
      ) : data ? (
        <>
          <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Medya dosyası" value={data.summary.media} icon="upload" href={`/projects/${projectId}/media`} />
            <Stat label="Klip" value={data.summary.clips} icon="film" />
            <Stat label="Kütüphanede" value={data.summary.included} icon="check" tone="success" />
            <div className="rounded-xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
              <div className="text-xs font-medium text-slate-500">Elenen ({data.summary.excluded})</div>
              {Object.keys(data.summary.excluded_by_reason).length === 0 ? (
                <div className="mt-2 text-sm text-slate-500">Yok</div>
              ) : (
                <ul className="mt-2 space-y-1 text-sm">
                  {Object.entries(data.summary.excluded_by_reason).map(([reason, n]) => (
                    <li key={reason} className="flex justify-between gap-2">
                      <span className="truncate text-slate-700" title={reason}>
                        {exclusionReasonLabel(reason)}
                      </span>
                      <span className="font-semibold tabular-nums">{n}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          <Card className="mb-6" bodyClassName="py-3">
            <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
              <div>
                <div className="mb-1.5 text-xs font-medium text-slate-500">Durum</div>
                <Segmented
                  size="sm"
                  value={status}
                  onChange={setStatus}
                  options={[
                    { value: "all", label: "Tümü" },
                    { value: "included", label: "Kütüphanede" },
                    { value: "excluded", label: "Elenen" },
                  ]}
                />
              </div>
              <Field label="Rol (puana göre sıralar)" className="w-48">
                <Select value={role} onChange={(e) => setRole(e.target.value)} className="py-1.5">
                  <option value="">Hepsi</option>
                  {CLIP_ROLES.map((r) => (
                    <option key={r} value={r}>
                      {label(CLIP_ROLE_LABEL, r)}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="En düşük rol puanı" className="w-40">
                <Input
                  type="number"
                  step="0.1"
                  min="0"
                  max="5"
                  value={minScore}
                  disabled={!role}
                  placeholder={role ? "örn. 3" : "önce rol seçin"}
                  onChange={(e) => setMinScore(e.target.value)}
                  className="py-1.5"
                />
              </Field>
              <div className="ml-auto text-right text-xs text-slate-500">
                <div>
                  Rol puanları hedefi:{" "}
                  {data.goal ? <Badge tone="accent">{label(GOAL_LABEL, data.goal)}</Badge> : "henüz brief yok"}
                  {data.brief_id && (
                    <Link href={`/briefs/${data.brief_id}`} className="ml-1 text-indigo-700 hover:underline">
                      Brief #{data.brief_id}
                    </Link>
                  )}
                </div>
                {data.dominant_hook_type && <div className="mt-1">Baskın hook türü: {humanizeKey(data.dominant_hook_type)}</div>}
              </div>
            </div>
          </Card>

          <ErrorBox message={report.error} />
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-sm text-slate-500">
            <span>
              {data.clips.length} klip{report.loading ? " · yükleniyor…" : ""}
            </span>
            <span className="text-xs">
              {FEATURES.map((f) => `${FEATURE_ABBR[f]} ${label(FEATURE_LABEL, f)}`).join(" · ")}
            </span>
          </div>
          {data.clips.length === 0 ? (
            <Card>
              <EmptyState
                icon="film"
                title="Eşleşen klip yok"
                description="Kullanım hakkı onaylı medya yükleyin ve analizin bitmesini bekleyin."
                action={
                  <LinkButton href={`/projects/${projectId}/media`} variant="secondary" icon="upload">
                    Medyaya git
                  </LinkButton>
                }
              />
            </Card>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4">
              {data.clips.map((c) => (
                <ClipCard key={c.clip_id} clip={c} token={token} focusRole={role || null} />
              ))}
            </div>
          )}
        </>
      ) : null}
    </div>
  );
}

function ClipThumb({ clipId, token }: { clipId: number; token: string | null }) {
  const [failed, setFailed] = useState(false);
  if (!token || failed) {
    return (
      <div className="flex aspect-video w-full items-center justify-center bg-slate-100 text-xs text-slate-400">
        {token ? "Önizleme yok" : "…"}
      </div>
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={mediaApi.thumbUrl(clipId, token)}
      alt={`Klip ${clipId}`}
      loading="lazy"
      onError={() => setFailed(true)}
      className="aspect-video w-full bg-slate-900 object-contain"
    />
  );
}

function ClipCard({ clip: c, token, focusRole }: { clip: ClipSummary; token: string | null; focusRole: string | null }) {
  const excluded = c.library_status === "excluded";
  const tags = Object.entries(c.tags ?? {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
  const roles = Object.entries(c.role_scores ?? {}).sort((a, b) => b[1] - a[1]);
  const hooks = Object.entries(c.hook_types ?? {}).filter(([, v]) => v === "yes");
  return (
    <div
      className={cx(
        "flex flex-col overflow-hidden rounded-xl bg-white shadow-sm ring-1",
        excluded ? "ring-rose-200" : "ring-slate-200",
      )}
    >
      <Link href={`/clips/${c.clip_id}`} className="relative block">
        <ClipThumb clipId={c.clip_id} token={token} />
        <span className="absolute bottom-2 right-2 rounded bg-black/70 px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-white">
          {fmtSec(c.duration, 1)} sn
        </span>
        {c.best_role && !excluded && (
          <span className="absolute left-2 top-2 rounded bg-indigo-600 px-1.5 py-0.5 text-[11px] font-medium text-white">
            {label(CLIP_ROLE_LABEL, c.best_role)}
          </span>
        )}
      </Link>
      <div className="flex flex-1 flex-col p-4">
        <div className="flex items-start justify-between gap-2">
          <Link href={`/clips/${c.clip_id}`} className="text-sm font-semibold text-slate-900 hover:text-indigo-700">
            Klip #{c.clip_id}
          </Link>
          {excluded ? (
            <Badge tone="danger" title={c.exclusion_reason ?? undefined}>
              Elendi{c.exclusion_reason ? `: ${exclusionReasonLabel(c.exclusion_reason)}` : ""}
            </Badge>
          ) : (
            <Badge tone="success">Kütüphanede</Badge>
          )}
        </div>
        <div className="mt-0.5 text-xs text-slate-500">
          Medya #{c.media_id} · {fmtSec(c.start_time, 1)}–{fmtSec(c.end_time, 1)} sn
        </div>
        <p className="mt-2 line-clamp-2 text-sm text-slate-700">{c.description ?? "–"}</p>
        {(tags.length > 0 || hooks.length > 0) && (
          <div className="mt-2 flex flex-wrap gap-1">
            {tags.slice(0, 5).map(([k, v]) => (
              <span key={k} className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600" title={humanizeKey(k)}>
                {humanizeKey(k)}: {String(v)}
              </span>
            ))}
            {hooks.map(([k]) => (
              <span key={k} className="rounded bg-amber-50 px-1.5 py-0.5 text-[11px] text-amber-800" title="hook türü (model: evet)">
                hook: {humanizeKey(k)}
              </span>
            ))}
          </div>
        )}
        <div className="mt-auto space-y-2 pt-3">
          <div className="flex flex-wrap gap-1">
            {FEATURES.map((f) => (
              <span key={f} className="inline-flex items-center gap-0.5 text-[11px] text-slate-500" title={label(FEATURE_LABEL, f)}>
                {FEATURE_ABBR[f]}
                <ScoreChip value={c.feature_scores?.[f]} title={label(FEATURE_LABEL, f)} />
              </span>
            ))}
          </div>
          {roles.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {roles.map(([r, v]) => {
                const best = r === c.best_role;
                const focus = r === focusRole;
                return (
                  <span
                    key={r}
                    title={best ? "En iyi rol" : undefined}
                    className={cx(
                      "rounded px-1.5 py-0.5 text-[11px] tabular-nums",
                      best
                        ? "bg-indigo-600 font-semibold text-white"
                        : focus
                          ? "bg-indigo-100 font-semibold text-indigo-800"
                          : "bg-slate-100 text-slate-700",
                    )}
                  >
                    {label(CLIP_ROLE_LABEL, r)} {fmtNum(v)}
                  </span>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
