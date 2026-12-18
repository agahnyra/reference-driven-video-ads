"use client";

import { useParams, useRouter } from "next/navigation";
import BriefForm from "@/components/BriefForm";
import { useToast } from "@/components/toast";
import { Callout, Card, PageHeader } from "@/components/ui";
import { api, errorMessage } from "@/lib/api";
import { musicChoiceApi } from "@/lib/planApi";
import { useAuth } from "@/lib/auth";
import { useProjectScope } from "@/lib/workspace";

/** UC01 Create brief. */
export default function NewBriefPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const router = useRouter();
  const toast = useToast();
  const { canEdit } = useAuth();
  const project = useProjectScope(projectId);

  return (
    <div className="max-w-4xl">
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Brief'ler", href: `/projects/${projectId}/briefs` },
          { label: "Yeni brief" },
        ]}
        title="Yeni brief"
        subtitle="Ürün, hedef, kanal ve süreyi girin. Kaydettikten sonra medya ve plan adımlarına geçersiniz."
      />
      {canEdit ? (
        <Card>
          <BriefForm
            projectId={projectId}
            submitLabel="Brief oluştur"
            onSubmit={async (body, music) => {
              const brief = await api.createBrief(projectId, body);
              if (music.changed && music.choice !== null) {
                try {
                  await musicChoiceApi.setBrief(brief.brief_id, music.choice);
                } catch (e) {
                  toast.error("Müzik seçimi kaydedilemedi", errorMessage(e));
                }
              }
              toast.success("Brief oluşturuldu", brief.product_name);
              router.push(`/briefs/${brief.brief_id}`);
            }}
            onCancel={() => router.push(`/projects/${projectId}`)}
          />
        </Card>
      ) : (
        <Callout tone="warning">Rolünüz brief oluşturamaz (yönetici veya kreatif gerekir).</Callout>
      )}
    </div>
  );
}
