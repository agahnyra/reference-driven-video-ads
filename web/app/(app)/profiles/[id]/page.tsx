"use client";

// Profile detail + UC18 approval (DFD 7.0, store D6). An approved profile adds the hook bonus (Table 3.5).

import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { fmtNum } from "@/components/media";
import {
  AnalysisBadge,
  ApprovalBadge,
  RoleSequence,
  SlotBars,
  SourceBadge,
  SubLabel,
  SuccessCell,
  humanize,
  platformLabel,
  show,
} from "@/components/references";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  DescriptionList,
  EmptyState,
  ErrorBox,
  Loading,
  PageHeader,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { api, errorMessage, refApi, type ApprovalStatus, type Category, type ProfileDetail } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, useLoad } from "@/lib/useLoad";

export default function ProfileDetailPage() {
  const params = useParams<{ id: string }>();
  const profileId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();
  const state = useLoad<ProfileDetail>(() => refApi.getProfile(profileId), [profileId]);
  const categories = useLoad<Category[]>(() => api.listCategories(), []);
  const [busy, setBusy] = useState<ApprovalStatus | null>(null);

  async function setStatus(s: ApprovalStatus) {
    setBusy(s);
    try {
      state.setData(await refApi.setProfileStatus(profileId, s));
      if (s === "approved")
        toast.success(
          "Profil onaylandı",
          "Artık bir briefe eklenebilir; bu profili kullanan briflerin rol puanları yeniden hesaplandı.",
        );
      else if (s === "rejected")
        toast.info("Profil reddedildi", "Bu profili kullanan brifler artık hook bonusu almaz.");
      else toast.info("Profil yeniden aday durumuna alındı");
    } catch (err) {
      toast.error("Durum değiştirilemedi", errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  if (state.loading && !state.data) return <Loading />;
  if (state.error || !state.data)
    return <ErrorBox message={state.error ?? "Profil bulunamadı."} onRetry={() => void state.reload()} />;
  const p = state.data;
  const cat = categories.data?.find((c) => c.category_id === p.category_id);
  const roles = p.role_sequence ?? [];
  const title = p.name ?? `Profil #${p.profile_id}`;

  return (
    <div>
      <PageHeader
        breadcrumbs={[{ label: "Referans profilleri", href: "/profiles" }, { label: title }]}
        title={title}
        subtitle={`Profil #${p.profile_id} · kategori: ${cat?.name ?? `#${p.category_id}`} · güncellendi: ${formatDate(p.updated_at)}`}
        meta={<ApprovalBadge status={p.approval_status} />}
        actions={
          canEdit && (
            <>
              {p.approval_status !== "rejected" && (
                <Button
                  variant="secondary"
                  icon="x"
                  className="text-rose-700"
                  loading={busy === "rejected"}
                  disabled={busy !== null}
                  onClick={() => void setStatus("rejected")}
                >
                  Reddet
                </Button>
              )}
              {p.approval_status !== "approved" && (
                <Button
                  variant="success"
                  icon="check"
                  loading={busy === "approved"}
                  disabled={busy !== null}
                  onClick={() => void setStatus("approved")}
                >
                  Onayla
                </Button>
              )}
            </>
          )
        }
      />

      <Callout tone="info" className="mb-6" title="Briefte kullanım">
        Onaylanmış bir profil bir briefe eklenebilir (brief formuna profil numarası{" "}
        <strong>{p.profile_id}</strong> girilir). Bu durumda hook türü profilin baskın hook türüyle
        {p.dominant_hook_type ? (
          <>
            {" "}
            (<strong>{humanize(p.dominant_hook_type)}</strong>)
          </>
        ) : null}{" "}
        eşleşen kliplerin hook puanına <strong>+0,5</strong> eklenir.
      </Callout>

      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        <Card title="Yapı" icon="layers">
          {p.summary_sentence && <p className="mb-4 text-sm text-slate-800">{p.summary_sentence}</p>}
          <SubLabel>Rol dizisi</SubLabel>
          <div className="mb-4">
            <RoleSequence roles={roles} />
          </div>
          {roles.length > 0 && (
            <>
              <SubLabel>Medyan slot süreleri</SubLabel>
              <SlotBars roles={roles} durations={p.slot_durations ?? []} />
            </>
          )}
        </Card>

        <Card title="Stil" icon="palette">
          <DescriptionList
            items={[
              {
                label: "Baskın hook türü",
                value: p.dominant_hook_type ? <Badge tone="accent">{humanize(p.dominant_hook_type)}</Badge> : "–",
              },
              { label: "Baskın duygu", value: p.dominant_emotion ?? "–" },
              { label: "Kesme sıklığı (kesme / 10 sn)", value: fmtNum(p.cut_frequency, 2) },
              { label: "Müzik temposu (BPM)", value: fmtNum(p.music_tempo, 1) },
              { label: "Ses profili", value: <span className="break-words">{show(p.audio_profile)}</span> },
              { label: "Model sürümü", value: show(p.model_version) },
            ]}
          />
        </Card>
      </div>

      <Card
        title="Üye referanslar"
        description={`${p.references.length} referans`}
        icon="target"
        bodyClassName="p-0"
      >
        {p.references.length === 0 ? (
          <EmptyState icon="target" title="Üye referans yok" />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Referans</Th>
                <Th>Kaynak</Th>
                <Th>Platform</Th>
                <Th>Rakip</Th>
                <Th>Başarı puanı</Th>
                <Th>Analiz</Th>
                <Th>Rol dizisi</Th>
                <Th>Baskın hook</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {p.references.map((r) => (
                <tr key={r.reference_id} className="hover:bg-slate-50/60">
                  <Td>
                    <Link href={`/references/${r.reference_id}`} className="font-medium text-indigo-700 hover:underline">
                      #{r.reference_id}
                    </Link>
                  </Td>
                  <Td>
                    <SourceBadge source={r.source_type} />
                  </Td>
                  <Td className="whitespace-nowrap text-xs">{platformLabel(r.platform)}</Td>
                  <Td>{r.competitor_brand ?? "–"}</Td>
                  <Td>
                    {r.source_type === "winner" ? "–" : <SuccessCell score={r.success_score} successful={r.is_successful} />}
                  </Td>
                  <Td>
                    <AnalysisBadge status={r.analysis_status} />
                  </Td>
                  <Td>
                    <RoleSequence roles={r.role_sequence} />
                  </Td>
                  <Td className="text-xs">
                    {r.perceptual_summary?.dominant_hook_type
                      ? humanize(String(r.perceptual_summary.dominant_hook_type))
                      : "–"}
                  </Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </div>
  );
}
