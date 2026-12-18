"use client";

// Brand kit of a project.

import { useParams } from "next/navigation";
import { BrandKitCard } from "@/components/brandKit";
import { ProjectMusicCard } from "@/components/musicChoice";
import { PageHeader } from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { useProjectScope } from "@/lib/workspace";

export default function ProjectBrandPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  const project = useProjectScope(projectId);

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Marka kiti" },
        ]}
        title="Marka kiti"
        subtitle="Projenin tüm planlarına ve render'larına uygulanır: görünüm, renkler, logo, giriş/kapanış klipleri, metin stili, end card ve müzik varsayılanı."
      />
      <BrandKitCard projectId={projectId} canEdit={canEdit} />
      <div className="mt-6">
        <ProjectMusicCard projectId={projectId} canEdit={canEdit} />
      </div>
    </div>
  );
}
