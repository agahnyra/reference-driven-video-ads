"use client";

import Link from "next/link";
import { useState } from "react";
import { Icon } from "@/components/icons";
import { Badge, Callout, Card, EmptyState, ErrorBox, Input, PageHeader, Skeleton } from "@/components/ui";
import { api, type SettingsSummary } from "@/lib/api";
import { useLoad } from "@/lib/useLoad";

/** UC28 — rule/threshold documents from config/settings (D8). */
export default function SettingsPage() {
  const settings = useLoad<SettingsSummary[]>(() => api.listSettings());
  const [q, setQ] = useState("");
  const all = settings.data ?? [];
  const needle = q.trim().toLowerCase();
  const list = needle
    ? all.filter((s) => s.name.toLowerCase().includes(needle) || (s.description ?? "").toLowerCase().includes(needle))
    : all;

  return (
    <div>
      <PageHeader
        title="Ayarlar ve eşikler"
        subtitle="Puanlama, seçim ve render kurallarında kullanılan eşikler, ağırlıklar ve kurallar. Koddaki her kural buradaki bir ayara, her ayar da bir kaynağa bağlıdır."
      />

      <Callout tone="info" className="mb-6" title="Her kural bir kaynağa bağlı">
        Her ayar girdisi bir değer, bir kaynak (literatür atfı, &quot;design decision&quot; veya &quot;platform
        practice&quot;) ve rapordaki ilgili tabloya/bölüme bir referans taşır. Eşikler bu proje içinde ayarlanmaz.
        <span className="mt-1 block text-xs opacity-70">Rapor §3.1.2, §3.3.5</span>
      </Callout>

      {settings.loading && !settings.data ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <Skeleton key={i} className="h-32 rounded-xl" />
          ))}
        </div>
      ) : settings.error && !settings.data ? (
        <ErrorBox message={settings.error} onRetry={() => void settings.reload()} />
      ) : all.length === 0 ? (
        <Card>
          <EmptyState icon="sliders" title="Ayar dokümanı bulunamadı" description="config/settings klasörü boş görünüyor." />
        </Card>
      ) : (
        <>
          <ErrorBox message={settings.error} onRetry={() => void settings.reload()} />
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="w-full max-w-xs">
              <Input placeholder="Doküman ara…" value={q} onChange={(e) => setQ(e.target.value)} />
            </div>
            <span className="text-sm text-slate-500">
              {list.length} doküman · {list.reduce((n, s) => n + (s.item_count ?? 0), 0)} ayar
            </span>
          </div>
          {list.length === 0 ? (
            <Card>
              <EmptyState icon="search" title="Eşleşen doküman yok" />
            </Card>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {list.map((s) => (
                <Link
                  key={s.name}
                  href={`/settings/${encodeURIComponent(s.name)}`}
                  className="group flex flex-col rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200 transition hover:shadow-md hover:ring-indigo-300"
                >
                  <div className="flex items-start justify-between gap-3">
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-50 text-indigo-700">
                        <Icon name="sliders" className="h-4 w-4" />
                      </span>
                      <span className="truncate font-mono text-sm font-semibold text-slate-900">{s.name}</span>
                    </span>
                    <Badge title="Doküman sürümü">v{s.version}</Badge>
                  </div>
                  <p className="mb-4 mt-3 line-clamp-3 text-sm text-slate-600">{s.description || "–"}</p>
                  <div className="mt-auto flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-500">
                    <span className="tabular-nums">{s.item_count} ayar</span>
                    <Icon
                      name="arrowRight"
                      className="h-4 w-4 text-slate-300 transition group-hover:translate-x-0.5 group-hover:text-indigo-600"
                    />
                  </div>
                </Link>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
