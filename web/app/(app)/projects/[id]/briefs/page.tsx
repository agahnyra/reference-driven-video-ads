"use client";

// All briefs of a project with their five-step progress (UI redesign §3.2).

import { useParams } from "next/navigation";
import { BriefList } from "@/components/briefs";
import { Card, ErrorBox, LinkButton, Loading, PageHeader } from "@/components/ui";
import { api, type Brief } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

export default function ProjectBriefsPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  const project = useProjectScope(projectId);
  const briefs = useLoad<Brief[]>(() => api.listBriefs(projectId), [projectId]);

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Brief'ler" },
        ]}
        title="Brief'ler"
        subtitle="Brief; ürün, hedef, kanal ve süreyi tanımlar. Her brief'in ilerlemesi ve sıradaki adımı aşağıda."
        actions={
          canEdit && (
            <LinkButton href={`/projects/${projectId}/briefs/new`} icon="plus">
              Yeni brief
            </LinkButton>
          )
        }
      />
      <ErrorBox message={briefs.error} onRetry={() => void briefs.reload()} />
      <Card bodyClassName="p-0">
        {briefs.loading && !briefs.data ? (
          <div className="px-5">
            <Loading />
          </div>
        ) : (
          <BriefList briefs={briefs.data ?? []} projectId={projectId} canEdit={canEdit} />
        )}
      </Card>
    </div>
  );
}
