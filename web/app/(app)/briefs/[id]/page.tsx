"use client";

// Brief workspace (UI redesign §8.3): stepper + tabs in usage order:
// Overview · Storyboards (UC06/UC10) · Videos (UC13, all renders with state) · Visuals (UC14) · Brief (UC01).

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import BriefForm from "@/components/BriefForm";
import { BriefStepper, useBriefProgress, type BriefProgress } from "@/components/flow";
import { useMediaToken } from "@/components/media";
import { BriefPlans } from "@/components/plans";
import { LatestVideos, VideoList } from "@/components/videos";
import { BriefPurposeSummary } from "@/components/projectInfo";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  Checkbox,
  DescriptionList,
  EmptyState,
  ErrorBox,
  LinkButton,
  Loading,
  PageHeader,
  StatusPill,
  Tabs,
} from "@/components/ui";
import { DEFAULT_LANGUAGE, api, errorMessage, type Brief } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { AUDIO_MODE_LABEL, CHANNEL_LABEL, GOAL_LABEL, LANGUAGE_LABEL, label } from "@/lib/labels";
import { isVisualJobActive, musicChoiceApi, planApi, type BriefVisuals } from "@/lib/planApi";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

type TabKey = "overview" | "plans" | "videos" | "visuals" | "edit";

export default function BriefPage() {
  return (
    <Suspense fallback={<Loading />}>
      <BriefWorkspace />
    </Suspense>
  );
}

function BriefWorkspace() {
  const params = useParams<{ id: string }>();
  const briefId = Number(params.id);
  const search = useSearchParams();
  const router = useRouter();
  const toast = useToast();
  const { canEdit } = useAuth();
  const brief = useLoad<Brief>(() => api.getBrief(briefId), [briefId]);
  const project = useProjectScope(brief.data?.project_id);
  const progress = useBriefProgress(brief.data);
  const [formKey, setFormKey] = useState(0);

  const tab = (search.get("tab") as TabKey) || "overview";
  // Video filters live in the URL so the overview chips and the storyboard table can open a filtered list.
  const videoStatus = search.get("status") ?? "all";
  const videoPlan = search.get("plan") ? Number(search.get("plan")) : null;
  const go = (t: string, extra: Record<string, string | number | null | undefined> = {}) => {
    const q = new URLSearchParams();
    if (t !== "overview") q.set("tab", t);
    for (const [k, v] of Object.entries(extra)) if (v !== null && v !== undefined && v !== "" && v !== "all") q.set(k, String(v));
    const qs = q.toString();
    router.replace(`/briefs/${briefId}${qs ? `?${qs}` : ""}`, { scroll: false });
  };
  const setTab = (t: string) => go(t);

  if (brief.loading && !brief.data) return <Loading />;
  if (brief.error || !brief.data)
    return <ErrorBox message={brief.error ?? "Brief bulunamadı."} onRetry={() => void brief.reload()} />;

  const b = brief.data;
  const plansCount = progress.data?.plans.length ?? null;
  const videosCount = progress.data ? progress.data.creatives.filter((c) => c.type === "video").length : null;
  const visualsCount = progress.data ? progress.data.creatives.filter((c) => c.type === "visual").length : null;

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${b.project_id}`, href: `/projects/${b.project_id}` },
          { label: "Brief'ler", href: `/projects/${b.project_id}/briefs` },
          { label: b.product_name },
        ]}
        title={b.product_name}
        meta={
          <>
            <Badge tone="accent">{label(GOAL_LABEL, b.goal)}</Badge>
            <Badge>{b.target_sec} sn</Badge>
            <Badge title="Ekran yazıları, başlıklar, seslendirme ve altyazı dili">{label(LANGUAGE_LABEL, b.language ?? DEFAULT_LANGUAGE)}</Badge>
            {b.channels.map((c) => (
              <Badge key={c}>{label(CHANNEL_LABEL, c)}</Badge>
            ))}
            <span className="text-xs text-slate-500">
              {b.brand_name} · Brief #{b.brief_id}
            </span>
          </>
        }
        actions={
          <LinkButton href={`/briefs/${b.brief_id}/editor-sheet`} variant="secondary" icon="file">
            Kurgucu brief sayfası
          </LinkButton>
        }
      />

      <BriefStepper progress={progress} />

      <Tabs
        active={tab}
        onSelect={setTab}
        items={[
          { key: "overview", label: "Özet", icon: "grid" },
          { key: "plans", label: "Storyboard'lar", icon: "layers", count: plansCount },
          { key: "videos", label: "Videolar", icon: "clapper", count: videosCount },
          { key: "visuals", label: "Görseller", icon: "image", count: visualsCount },
          { key: "edit", label: "Brief", icon: "edit" },
        ]}
      />

      {tab === "overview" && (
        <Overview brief={b} progress={progress} onTab={setTab} onVideos={(status) => go("videos", { status })} />
      )}
      {tab === "plans" && <BriefPlans brief={b} canEdit={canEdit} />}
      {tab === "videos" &&
        (progress.data ? (
          <VideoList
            creatives={progress.data.creatives}
            plans={progress.data.plans}
            projectId={b.project_id}
            status={videoStatus}
            onStatus={(st) => go("videos", { status: st, plan: videoPlan })}
            planFilter={videoPlan}
            onPlanFilter={(pl) => go("videos", { status: videoStatus, plan: pl })}
            error={progress.error}
          />
        ) : progress.error ? (
          <ErrorBox message={progress.error} onRetry={() => void progress.reload()} />
        ) : (
          <Loading />
        ))}
      {tab === "visuals" && <VisualCreatives briefId={briefId} projectId={b.project_id} canEdit={canEdit} />}
      {tab === "edit" && (
        <Card className="max-w-4xl">
          {!canEdit && (
            <Callout tone="neutral" className="mb-4">
              Salt okunur: rolünüz brief düzenleyemez.
            </Callout>
          )}
          <BriefForm
            key={formKey}
            initial={b}
            readOnly={!canEdit}
            submitLabel="Değişiklikleri kaydet"
            onSubmit={async (body, music) => {
              const updated = await api.updateBrief(briefId, body);
              if (music.changed) await musicChoiceApi.setBrief(briefId, music.choice);
              brief.setData(updated);
              setFormKey((k) => k + 1);
              toast.success("Brief kaydedildi");
            }}
          />
        </Card>
      )}
    </div>
  );
}

function Overview({
  brief: b,
  progress,
  onTab,
  onVideos,
}: {
  brief: Brief;
  progress: BriefProgress;
  onTab: (t: string) => void;
  onVideos: (status?: string) => void;
}) {
  const videos = (progress.data?.creatives ?? []).filter((c) => c.type === "video");
  return (
    <div className="space-y-6">
      <Card
        title="Videolar"
        icon="clapper"
        description="Bu brief'ten render edilen videolar ve onay durumları. Bir duruma tıklayın, filtreli listeyi açın."
        actions={
          videos.length > 0 ? (
            <Button size="sm" variant="ghost" iconRight="arrowRight" onClick={() => onVideos()}>
              Tüm videolar ({videos.length})
            </Button>
          ) : undefined
        }
      >
        {!progress.data ? (
          <Loading />
        ) : (
          <LatestVideos
            creatives={progress.data.creatives}
            plans={progress.data.plans}
            projectId={b.project_id}
            onOpen={onVideos}
          />
        )}
      </Card>

      <Card
        title="Brief özeti"
        icon="file"
        actions={
          <Button size="sm" variant="ghost" icon="edit" onClick={() => onTab("edit")}>
            Düzenle
          </Button>
        }
      >
        <div className="space-y-5">
          <div className="rounded-lg bg-slate-50 px-4 py-3 ring-1 ring-inset ring-slate-200">
            <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Brief amacı</div>
            <BriefPurposeSummary brief={b} />
          </div>
          <DescriptionList
            columns={4}
            items={[
              { label: "Ürün / marka", value: `${b.product_name} · ${b.brand_name}` },
              { label: "Hedef", value: label(GOAL_LABEL, b.goal) },
              { label: "Kanallar", value: b.channels.map((c) => label(CHANNEL_LABEL, c)).join(", ") },
              { label: "Hedef süre", value: `${b.target_sec} sn` },
              { label: "Dil", value: label(LANGUAGE_LABEL, b.language ?? DEFAULT_LANGUAGE) },
              {
                label: "Ses",
                value: `${label(AUDIO_MODE_LABEL, b.audio_mode)}${b.voiceover ? ` · seslendirme ${b.voiceover.voice}` : " · seslendirme kapalı"}`,
              },
              { label: "CTA", value: b.cta_text || "–" },
              { label: "İçerik türleri", value: b.content_types.length ? b.content_types.join(", ") : "–" },
              { label: "Yeni / pahalı ürün", value: b.new_or_expensive ? "Evet" : "Hayır" },
              { label: "Oluşturuldu", value: formatDate(b.created_at) },
            ]}
          />
        </div>
      </Card>
    </div>
  );
}

/** UC14 (DFD 8.0): real frames of the project's own media + model headline/CTA, laid out by code per format (C3). */
function VisualCreatives({ briefId, projectId, canEdit }: { briefId: number; projectId: number; canEdit: boolean }) {
  const toast = useToast();
  const visuals = usePoll<BriefVisuals>(() => planApi.getVisuals(briefId), [briefId], (v) => isVisualJobActive(v.job));
  const v = visuals.data;
  const { token, error: tokenError } = useMediaToken(projectId);
  // null = not touched yet -> all default formats (visual.json -> aspect_ratios)
  const [picked, setPicked] = useState<string[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const formats = v?.formats ?? [];
  const selected = picked ?? formats;
  const active = isVisualJobActive(v?.job);
  const jobStatus = v?.job.status;

  const wasActive = useRef(false);
  useEffect(() => {
    if (active) wasActive.current = true;
    else if (wasActive.current) {
      wasActive.current = false;
      if (jobStatus === "done") toast.success("Görseller hazır");
      if (jobStatus === "failed") toast.error("Görsel üretimi başarısız oldu");
    }
  }, [active, jobStatus, toast]);

  function toggle(r: string) {
    setPicked((cur) => {
      const base = cur ?? formats;
      return base.includes(r) ? base.filter((x) => x !== r) : [...base, r];
    });
  }

  async function generate() {
    setBusy(true);
    setError(null);
    try {
      await planApi.requestVisuals(
        briefId,
        formats.filter((r) => selected.includes(r)),
      );
      toast.info("Görsel üretimi sıraya alındı");
      await visuals.reload();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  const job = v?.job;
  if (visuals.loading && !v) return <Loading />;
  if (visuals.error || !v)
    return <ErrorBox message={visuals.error ?? "Görseller yüklenemedi."} onRetry={() => void visuals.reload()} />;

  return (
    <div className="grid gap-6 xl:grid-cols-4">
      <Card
        className="xl:col-span-1"
        title="Statik görsel üret"
        description="Kod, hakları onaylı kliplerden aday kareleri seçer. Model her kare için sabit soruları cevaplar ve başlık/CTA önerir. Kareyi kod puanlayıp seçer ve her formata yerleştirir."
      >
        {canEdit ? (
          <div className="space-y-4">
            <div className="space-y-2">
              <div className="text-xs font-medium text-slate-500">Formatlar</div>
              {formats.map((r) => (
                <Checkbox
                  key={r}
                  checked={selected.includes(r)}
                  onChange={() => toggle(r)}
                  disabled={busy || active}
                  label={r}
                  hint={r === "9:16" ? "Reels / Stories" : r === "4:5" ? "Akış (feed)" : r === "16:9" ? "Yatay" : undefined}
                />
              ))}
            </div>
            <Button
              className="w-full"
              icon="sparkles"
              onClick={() => void generate()}
              loading={busy || active}
              disabled={selected.length === 0}
            >
              {active ? "Üretiliyor…" : "Görselleri üret"}
            </Button>
          </div>
        ) : (
          <p className="text-sm text-slate-500">Salt okunur görünüm.</p>
        )}
        <div className="mt-4 space-y-1 border-t border-slate-100 pt-3 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            Son iş: <StatusPill status={job?.status ?? null} />
          </div>
          {job?.aspect_ratios && job.aspect_ratios.length > 0 && <div>{job.aspect_ratios.join(", ")}</div>}
          {job?.at && <div>{formatDate(job.at)}</div>}
        </div>
      </Card>

      <div className="space-y-4 xl:col-span-3">
        {job?.status === "failed" && (
          <ErrorBox message={`Görsel üretimi başarısız: ${job.error ?? "bilinmeyen hata"}`} />
        )}
        <ErrorBox message={error} />
        <ErrorBox message={tokenError} />
        {visuals.pollError && <Callout tone="warning">Durum yenilenemedi, yeniden deneniyor…</Callout>}
        {v.creatives.length === 0 ? (
          <Card>
            <EmptyState
              icon="image"
              title="Henüz görsel yok"
              description="Format seçip üretin; her format için bir görsel oluşur ve ayrı ayrı onaylanır."
            />
          </Card>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[...v.creatives]
              .sort((x, y) => y.creative_id - x.creative_id)
              .map((c) => (
                <Link
                  key={c.creative_id}
                  href={`/creatives/${c.creative_id}`}
                  className="group block overflow-hidden rounded-xl bg-white shadow-sm ring-1 ring-slate-200 transition hover:shadow-md hover:ring-indigo-300"
                >
                  <div className="flex h-72 items-center justify-center bg-slate-100 p-3">
                    {c.has_file && token ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={planApi.creativeFileUrl(c.creative_id, token)}
                        alt={`Görsel #${c.creative_id}`}
                        className="max-h-full max-w-full rounded object-contain shadow-sm"
                        loading="lazy"
                      />
                    ) : (
                      <span className="text-xs text-slate-500">{c.has_file ? "Yükleniyor…" : "Dosya yok"}</span>
                    )}
                  </div>
                  <div className="flex items-center justify-between gap-2 px-4 py-3">
                    <div>
                      <div className="text-sm font-medium text-slate-900 group-hover:text-indigo-700">
                        Görsel #{c.creative_id}
                      </div>
                      <div className="text-xs text-slate-500">
                        {c.aspect_ratio ?? "–"} · {formatDate(c.created_at)}
                      </div>
                    </div>
                    <StatusPill status={c.approval_status} />
                  </div>
                </Link>
              ))}
          </div>
        )}
      </div>
    </div>
  );
}
