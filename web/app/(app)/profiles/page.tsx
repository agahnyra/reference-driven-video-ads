"use client";

// UC17 / UC18: reference profiles (DFD 7.0 output, store D6).

import Link from "next/link";
import { useState } from "react";
import { fmtNum } from "@/components/media";
import { ApprovalBadge, RoleSequence, humanize } from "@/components/references";
import {
  Callout,
  Card,
  EmptyState,
  ErrorBox,
  Field,
  Loading,
  PageHeader,
  Segmented,
  Select,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { APPROVAL_STATUSES, api, refApi, type Category, type Profile } from "@/lib/api";
import { statusMeta } from "@/lib/labels";
import { timeAgo, formatDate, useLoad } from "@/lib/useLoad";

export default function ProfilesPage() {
  const [status, setStatus] = useState("");
  const [categoryId, setCategoryId] = useState("");
  const categories = useLoad<Category[]>(() => api.listCategories(), []);
  const profiles = useLoad<Profile[]>(
    () => refApi.listProfiles({ status: status || undefined, category_id: categoryId ? Number(categoryId) : undefined }),
    [status, categoryId],
  );
  const catName = (id: number) => categories.data?.find((c) => c.category_id === id)?.name ?? `#${id}`;
  const list = profiles.data ?? [];

  return (
    <div>
      <PageHeader
        title="Referans profilleri"
        subtitle="Başarılı referansların ortak yapısı. Yeni aday profilleri bir projenin Referanslar sayfasından önerebilirsiniz."
      />
      <Callout tone="info" className="mb-6" title="Profil nedir?">
        Bir profil, bir kategorideki başarılı referansların ve kendi kazanan içeriklerinizin yapısını özetler: rol dizisi,
        medyan slot süreleri, kesme sıklığı, baskın hook türü, duygu ve tempo. Yalnızca onaylanmış bir profil bir briefe
        eklenebilir.
      </Callout>

      <Card className="mb-6" bodyClassName="py-3">
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <div>
            <div className="mb-1.5 text-xs font-medium text-slate-500">Durum</div>
            <Segmented
              size="sm"
              value={status}
              onChange={setStatus}
              options={[
                { value: "", label: "Tümü" },
                ...APPROVAL_STATUSES.map((s) => ({ value: s as string, label: statusMeta(s).label })),
              ]}
            />
          </div>
          <Field label="Kategori" className="w-56">
            <Select value={categoryId} onChange={(e) => setCategoryId(e.target.value)} className="py-1.5">
              <option value="">Tümü</option>
              {(categories.data ?? []).map((c) => (
                <option key={c.category_id} value={c.category_id}>
                  {c.name}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      </Card>

      <Card
        title="Profiller"
        description={list.length ? `${list.length} profil` : undefined}
        bodyClassName="p-0"
      >
        <div className="px-5 pt-3 empty:hidden">
          <ErrorBox message={profiles.error} onRetry={() => void profiles.reload()} />
        </div>
        {profiles.loading && !profiles.data ? (
          <div className="px-5">
            <Loading />
          </div>
        ) : list.length === 0 ? (
          <EmptyState
            icon="layers"
            title="Profil bulunamadı"
            description="Bir projenin Referanslar sayfasında “Profil öner” ile aday profiller oluşturun."
          />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Profil</Th>
                <Th>Kategori</Th>
                <Th>Durum</Th>
                <Th>Rol dizisi</Th>
                <Th>Baskın hook</Th>
                <Th>Duygu</Th>
                <Th className="text-right">Kesme / 10 sn</Th>
                <Th className="text-right">Tempo (BPM)</Th>
                <Th>Güncellendi</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((p) => (
                <tr key={p.profile_id} className="hover:bg-slate-50/60">
                  <Td>
                    <Link href={`/profiles/${p.profile_id}`} className="font-medium text-indigo-700 hover:underline">
                      {p.name ?? `Profil #${p.profile_id}`}
                    </Link>
                    {p.name && <div className="text-xs text-slate-500">#{p.profile_id}</div>}
                  </Td>
                  <Td>{catName(p.category_id)}</Td>
                  <Td>
                    <ApprovalBadge status={p.approval_status} />
                  </Td>
                  <Td>
                    <RoleSequence roles={p.role_sequence} />
                  </Td>
                  <Td className="text-xs">{p.dominant_hook_type ? humanize(p.dominant_hook_type) : "–"}</Td>
                  <Td className="text-xs">{p.dominant_emotion ?? "–"}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(p.cut_frequency, 2)}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(p.music_tempo, 1)}</Td>
                  <Td className="whitespace-nowrap text-xs text-slate-500">
                    <span title={formatDate(p.updated_at)}>{timeAgo(p.updated_at)}</span>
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
