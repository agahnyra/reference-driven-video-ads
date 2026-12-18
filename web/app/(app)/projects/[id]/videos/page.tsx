"use client";

// All videos of a project (UI redesign §8.2): every rendered video creative (UC13) with preview, brief, storyboard,
// concept, format and approval state; filters by state, brief, storyboard and format. Read-only list.

import { useParams } from "next/navigation";
import { VideoList, briefName } from "@/components/videos";
import { ErrorBox, LinkButton, Loading, PageHeader } from "@/components/ui";
import { api, type Brief } from "@/lib/api";
import { planApi, type CreativeOut, type PlanSummary } from "@/lib/planApi";
import { useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

export default function ProjectVideosPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const project = useProjectScope(projectId);

  const briefs = useLoad<Brief[]>(() => api.listBriefs(projectId), [projectId]);
  const plans = useLoad<PlanSummary[]>(() => planApi.projectPlans(projectId), [projectId]);
  const briefKey = (briefs.data ?? []).map((b) => b.brief_id).join(",");
  const creatives = useLoad<CreativeOut[]>(
    async () => (briefKey ? (await Promise.all(briefKey.split(",").map((b) => planApi.briefCreatives(Number(b))))).flat() : []),
    [briefKey],
  );
  const names = Object.fromEntries((briefs.data ?? []).map((b) => [b.brief_id, briefName(b)]));
  const loading = (briefs.loading && !briefs.data) || (creatives.loading && !creatives.data);

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Videolar" },
        ]}
        title="Videolar"
        subtitle="Projede render edilen tüm videolar ve onay durumları. Önizleme için kartın üzerine gelin; incelemek ve onaylamak için açın."
        actions={
          <LinkButton href={`/projects/${projectId}/plans`} variant="secondary" icon="layers">
            Storyboard&apos;lar
          </LinkButton>
        }
      />
      <ErrorBox message={briefs.error ?? creatives.error} onRetry={() => void briefs.reload()} />
      {loading ? (
        <Loading />
      ) : (
        <VideoList
          creatives={creatives.data ?? []}
          plans={plans.data ?? []}
          briefs={names}
          projectId={projectId}
          emptyHint="Bir brief'ten storyboard oluşturup onaylayın ve render edin; videolar burada toplanır."
        />
      )}
    </div>
  );
}
