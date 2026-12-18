"use client";

// Storyboards of a project (UI redesign §8.2): every editing plan (UC06) with its storyboard (UC10) state and how many
// videos it produced (UC13). Videos themselves are listed on /projects/[id]/videos.

import { useParams } from "next/navigation";
import { PlansTable } from "@/components/plans";
import { Callout, ErrorBox, LinkButton, Loading, PageHeader } from "@/components/ui";
import { api, type Brief } from "@/lib/api";
import { isPlanning, isRendering, planApi, type CreativeOut, type PlanSummary } from "@/lib/planApi";
import { useLoad, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";
import { briefName } from "@/components/videos";

export default function ProjectPlansPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const project = useProjectScope(projectId);

  const plans = usePoll<PlanSummary[]>(
    () => planApi.projectPlans(projectId),
    [projectId],
    (ps) => ps.some((p) => isPlanning(p.planning_status) || isRendering(p.render)),
  );
  const briefs = useLoad<Brief[]>(() => api.listBriefs(projectId), [projectId]);

  const briefKey = [...new Set((plans.data ?? []).map((p) => p.brief_id))].sort((a, b) => a - b).join(",");
  const creatives = useLoad<CreativeOut[]>(
    async () => (briefKey ? (await Promise.all(briefKey.split(",").map((b) => planApi.briefCreatives(Number(b))))).flat() : []),
    [briefKey],
  );
  const names = Object.fromEntries((briefs.data ?? []).map((b) => [b.brief_id, briefName(b)]));

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Storyboard'lar" },
        ]}
        title="Storyboard'lar"
        subtitle="Projedeki tüm kurgu planları ve storyboard durumları. Yeni storyboard bir brief'ten oluşturulur."
        actions={
          <>
            <LinkButton href={`/projects/${projectId}/videos`} variant="secondary" icon="clapper">
              Videolar
            </LinkButton>
            <LinkButton href={`/projects/${projectId}/briefs`} variant="secondary" icon="file">
              Brief&apos;ler
            </LinkButton>
          </>
        }
      />
      <ErrorBox message={plans.error} onRetry={() => void plans.reload()} />
      {plans.pollError && (
        <Callout tone="warning" className="mb-4">
          Durum yenilenemedi, yeniden deneniyor…
        </Callout>
      )}
      {plans.loading && !plans.data ? (
        <Loading />
      ) : (
        <PlansTable plans={plans.data ?? []} creatives={creatives.data ?? []} briefNames={names} showBrief />
      )}
    </div>
  );
}
