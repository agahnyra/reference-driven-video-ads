"use client";

// Project overview (UI redesign §3.3): what is in the project and what to do next.

import Link from "next/link";
import { useParams } from "next/navigation";
import { BriefList } from "@/components/briefs";
import { Icon, type IconName } from "@/components/icons";
import { ProjectInfoCard } from "@/components/projectInfo";
import { Badge, Card, ErrorBox, LinkButton, Loading, PageHeader, Stat } from "@/components/ui";
import { api, mediaApi, type Brief, type Media, type Project } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CONVERSION_LABEL, label } from "@/lib/labels";
import { planApi, type CreativeOut, type PlanSummary } from "@/lib/planApi";
import { formatDate, useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

export default function ProjectDetailPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  useProjectScope(projectId);

  const project = useLoad<Project>(() => api.getProject(projectId), [projectId]);
  const briefs = useLoad<Brief[]>(() => api.listBriefs(projectId), [projectId]);
  const media = useLoad<Media[]>(() => mediaApi.list(projectId), [projectId]);
  const plans = useLoad<PlanSummary[]>(() => planApi.projectPlans(projectId), [projectId]);
  // Every video creative of the project (a plan can have many renders; plan.render only tracks the last job).
  const briefKey = (briefs.data ?? []).map((b) => b.brief_id).join(",");
  const creatives = useLoad<CreativeOut[]>(
    async () => (briefKey ? (await Promise.all(briefKey.split(",").map((b) => planApi.briefCreatives(Number(b))))).flat() : []),
    [briefKey],
  );

  if (project.loading) return <Loading />;
  if (project.error || !project.data)
    return <ErrorBox message={project.error ?? "Proje bulunamadı."} onRetry={() => void project.reload()} />;

  const p = project.data;
  const m = media.data ?? [];
  const ready = m.filter((x) => x.processing_status === "ready" && x.rights_cleared).length;
  const rightsPending = m.filter((x) => !x.rights_cleared).length;
  const processing = m.filter((x) => x.processing_status === "processing" || x.processing_status === "uploaded").length;
  const pl = plans.data ?? [];
  const vids = (creatives.data ?? []).filter((c) => c.type === "video");
  const pendingVideos = vids.filter((c) => c.approval_status === "pending").length;
  const approvedVideos = vids.filter((c) => c.approval_status === "approved").length;
  const approvedPlans = pl.filter((x) => x.status === "approved").length;

  return (
    <div>
      <PageHeader
        breadcrumbs={[{ label: "Projeler", href: "/projects" }, { label: p.name }]}
        title={p.name}
        meta={
          <>
            <Badge>{p.category?.name ?? `Kategori #${p.category_id}`}</Badge>
            {p.category && <Badge tone="accent">{label(CONVERSION_LABEL, p.category.conversion_type)}</Badge>}
            <span className="text-xs text-slate-500">{formatDate(p.created_at)}</span>
          </>
        }
        actions={
          canEdit && (
            <>
              <LinkButton href={`/projects/${projectId}/media`} variant="secondary" icon="upload">
                Medya yükle
              </LinkButton>
              <LinkButton href={`/projects/${projectId}/briefs/new`} icon="plus">
                Yeni brief
              </LinkButton>
            </>
          )
        }
      />

      <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Kullanılabilir medya"
          value={media.data ? ready : "–"}
          icon="upload"
          href={`/projects/${projectId}/media`}
          tone={rightsPending ? "warning" : processing ? "info" : "neutral"}
          hint={
            rightsPending
              ? `${rightsPending} hak onayı bekliyor`
              : processing
                ? `${processing} analiz ediliyor`
                : `${m.length} dosya`
          }
        />
        <Stat
          label="Brief'ler"
          value={briefs.data ? briefs.data.length : "–"}
          icon="file"
          href={`/projects/${projectId}/briefs`}
        />
        <Stat
          label="Onaylı storyboard"
          value={plans.data ? approvedPlans : "–"}
          icon="layers"
          href={`/projects/${projectId}/plans`}
          hint={plans.data ? `${pl.length} storyboard` : undefined}
        />
        <Stat
          label="Videolar"
          value={creatives.data ? vids.length : "–"}
          icon="clapper"
          href={`/projects/${projectId}/videos`}
          tone={pendingVideos ? "warning" : "neutral"}
          hint={creatives.data ? `${approvedVideos} onaylı · ${pendingVideos} onay bekliyor` : undefined}
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-3">
        <div className="min-w-0 space-y-6 xl:col-span-2">
          <Card
            title="Brief'ler"
            description="Her brief beş adımda yayınlanabilir videoya ilerler: brief → medya ve analiz → storyboard → render → onay."
            actions={
              <LinkButton href={`/projects/${projectId}/briefs`} size="sm" variant="ghost" iconRight="arrowRight">
                Tümü
              </LinkButton>
            }
            bodyClassName="p-0"
          >
            <ErrorBox message={briefs.error} onRetry={() => void briefs.reload()} />
            {briefs.loading && !briefs.data ? (
              <div className="px-5">
                <Loading />
              </div>
            ) : (
              <BriefList briefs={briefs.data ?? []} projectId={projectId} canEdit={canEdit} limit={6} />
            )}
          </Card>
          <ProjectInfoCard project={p} canEdit={canEdit} onSaved={(np) => project.setData({ ...p, ...np })} />
        </div>

        <div className="space-y-6">
          <Card title="Proje hazırlığı" description="Bir kez kurulur, tüm brief'lerde kullanılır.">
            <ul className="space-y-1">
              <SetupLink
                href="#project-info"
                icon="shield"
                title="Proje bilgisi"
                text={
                  (p.facts?.length ?? 0) > 0
                    ? `${p.facts!.length} doğrulanmış bilgi${p.description ? " ve açıklama" : ""}`
                    : "Henüz doğrulanmış bilgi yok"
                }
              />
              <SetupLink
                href={`/projects/${projectId}/brand`}
                icon="palette"
                title="Marka kiti"
                text="Renkler, logo, metin stili ve end card"
              />
              <SetupLink
                href={`/projects/${projectId}/references`}
                icon="target"
                title="Referanslar ve profil"
                text="Rakip ve kendi başarılı reklamlarınızdan kurgu profili"
              />
              <SetupLink
                href={`/projects/${projectId}/library`}
                icon="film"
                title="Klip kütüphanesi"
                text="Analiz edilen klipler, puanlar ve elenenler"
              />
            </ul>
          </Card>
          {p.category && Object.keys(p.category.term_mapping ?? {}).length > 0 && (
            <Card title="Kategori terimleri" description="Puanlama sorularında kullanılan kategoriye özel terimler.">
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(p.category.term_mapping).map(([k, v]) => (
                  <Badge key={k}>
                    {k} → {v}
                  </Badge>
                ))}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function SetupLink({ href, icon, title, text }: { href: string; icon: IconName; title: string; text: string }) {
  return (
    <li>
      <Link href={href} className="group -mx-2 flex items-center gap-3 rounded-lg px-2 py-2 hover:bg-slate-50">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-slate-50 text-slate-500 ring-1 ring-slate-200 group-hover:text-indigo-600">
          <Icon name={icon} className="h-4 w-4" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-sm font-medium text-slate-900">{title}</span>
          <span className="block truncate text-xs text-slate-500">{text}</span>
        </span>
        <Icon name="chevronRight" className="h-4 w-4 text-slate-300 group-hover:text-slate-500" />
      </Link>
    </li>
  );
}
