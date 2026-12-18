"use client";

import { useParams } from "next/navigation";
import { useState } from "react";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  EmptyState,
  ErrorBox,
  Input,
  Loading,
  PageHeader,
  Table,
  Td,
  Textarea,
  Th,
} from "@/components/ui";
import { api, errorMessage, type SettingsDocument } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import type { Tone } from "@/lib/labels";
import { useLoad } from "@/lib/useLoad";

type SourceKind = "literature" | "platform" | "design";

const SOURCE_KIND: Record<SourceKind, { label: string; tone: Tone; hint: string }> = {
  literature: { label: "Literatür", tone: "success", hint: "Bölüm 2'deki bir kaynağa atıf" },
  platform: { label: "Platform pratiği", tone: "info", hint: "Platform pratiği (platform practice)" },
  design: { label: "Tasarım kararı", tone: "warning", hint: "Tasarım kararı (design decision)" },
};

/** Classify a free-text `source` (Report §3.1.2): a citation wins over platform practice, which wins over design decision. */
function sourceKinds(source: string): SourceKind[] {
  const kinds: SourceKind[] = [];
  if (/[A-Z][A-Za-z'’-]+(?: et al\.)?(?: (?:and|&) [A-Z][A-Za-z'’-]+)? \(\d{4}\)/.test(source)) kinds.push("literature");
  if (/platform practice/i.test(source)) kinds.push("platform");
  if (/design decision/i.test(source)) kinds.push("design");
  return kinds;
}

/** UC28 — one settings document. Admin can replace the whole document (PUT, validated server-side). */
export default function SettingsDetailPage() {
  const params = useParams<{ name: string }>();
  const name = safeDecode(params.name);
  const { isAdmin } = useAuth();
  const toast = useToast();
  const doc = useLoad<SettingsDocument>(() => api.getSettings(name), [name]);

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [q, setQ] = useState("");

  const startEdit = () => {
    if (!doc.data) return;
    setDraft(JSON.stringify(doc.data, null, 2));
    setError(null);
    setEditing(true);
  };

  const save = async () => {
    setError(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(draft);
    } catch (err) {
      setError(`Geçersiz JSON: ${errorMessage(err)}`);
      return;
    }
    setSaving(true);
    try {
      const updated = await api.putSettings(name, parsed);
      // Some servers may return no body; fall back to a fresh GET.
      if (updated && typeof updated === "object" && "items" in updated) doc.setData(updated);
      else await doc.reload();
      setEditing(false);
      toast.success("Ayarlar kaydedildi", "Önceki sürüm ayar geçmişinde saklandı.");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const crumbs = [{ label: "Ayarlar ve eşikler", href: "/settings" }, { label: name }];

  if (doc.loading && !doc.data) return <Loading />;
  if (doc.error || !doc.data) {
    return (
      <div>
        <PageHeader breadcrumbs={crumbs} title={name} />
        <ErrorBox message={doc.error ?? "Ayar dokümanı bulunamadı."} onRetry={() => void doc.reload()} />
      </div>
    );
  }

  const d = doc.data;
  const items = Object.entries(d.items ?? {});
  const counts: Record<SourceKind, number> = { literature: 0, platform: 0, design: 0 };
  for (const [, item] of items) for (const k of sourceKinds(item.source ?? "")) counts[k] += 1;
  const missingSource = items.filter(([, item]) => !item.source?.trim()).length;
  const needle = q.trim().toLowerCase();
  const shown = needle
    ? items.filter(
        ([key, item]) =>
          key.toLowerCase().includes(needle) ||
          (item.source ?? "").toLowerCase().includes(needle) ||
          (item.ref ?? "").toLowerCase().includes(needle),
      )
    : items;

  return (
    <div>
      <PageHeader
        breadcrumbs={crumbs}
        title={<span className="font-mono">{name}</span>}
        subtitle={d.description || undefined}
        meta={
          <>
            <Badge title="Doküman sürümü">Sürüm {d.version}</Badge>
            <Badge>{items.length} ayar</Badge>
            {(Object.keys(SOURCE_KIND) as SourceKind[]).map(
              (k) =>
                counts[k] > 0 && (
                  <Badge key={k} tone={SOURCE_KIND[k].tone} title={SOURCE_KIND[k].hint}>
                    {SOURCE_KIND[k].label}: {counts[k]}
                  </Badge>
                ),
            )}
            {missingSource > 0 && <Badge tone="danger">Kaynaksız: {missingSource}</Badge>}
          </>
        }
        actions={
          isAdmin &&
          !editing && (
            <Button variant="secondary" icon="edit" onClick={startEdit}>
              JSON olarak düzenle
            </Button>
          )
        }
      />

      {editing && (
        <Card
          title="Dokümanı düzenle"
          description="Tüm doküman birlikte kaydedilir ve sunucuda doğrulanır."
          icon="edit"
          className="mb-6"
        >
          <Callout tone="warning" className="mb-3">
            Her ayar girdisi <code>value</code>, boş olmayan bir <code>source</code> ve <code>ref</code> içermelidir.
            Değerleri değiştirirken <code>version</code> alanını artırın.
          </Callout>
          <Textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            spellCheck={false}
            rows={24}
            className="font-mono text-xs"
            aria-label="Ayar dokümanı (JSON)"
          />
          <div className="mt-3 space-y-3">
            <ErrorBox message={error} />
            <div className="flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setEditing(false)} disabled={saving}>
                Vazgeç
              </Button>
              <Button icon="check" onClick={() => void save()} loading={saving}>
                Kaydet
              </Button>
            </div>
          </div>
        </Card>
      )}

      {items.length === 0 ? (
        <Card>
          <EmptyState icon="sliders" title="Bu dokümanda ayar yok" />
        </Card>
      ) : (
        <>
          {items.length > 6 && (
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="w-full max-w-xs">
                <Input placeholder="Anahtar, kaynak veya referans ara…" value={q} onChange={(e) => setQ(e.target.value)} />
              </div>
              {needle && (
                <span className="text-sm text-slate-500">
                  {shown.length} / {items.length} ayar
                </span>
              )}
            </div>
          )}
          <Table>
            <thead>
              <tr>
                <Th>Anahtar</Th>
                <Th>Değer</Th>
                <Th className="min-w-[14rem]">Kaynak</Th>
                <Th className="min-w-[14rem]">Referans</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {shown.length === 0 ? (
                <tr>
                  <Td colSpan={4} className="py-8 text-center text-slate-500">
                    Eşleşen ayar yok.
                  </Td>
                </tr>
              ) : (
                shown.map(([key, item]) => {
                  const kinds = sourceKinds(item.source ?? "");
                  return (
                    <tr key={key} className="hover:bg-slate-50/60">
                      <Td className="whitespace-nowrap font-mono text-xs font-semibold text-slate-900">{key}</Td>
                      <Td>
                        <SettingValue value={item.value} />
                      </Td>
                      <Td>
                        {kinds.length > 0 && (
                          <div className="mb-1 flex flex-wrap gap-1">
                            {kinds.map((k) => (
                              <Badge key={k} tone={SOURCE_KIND[k].tone} title={SOURCE_KIND[k].hint}>
                                {SOURCE_KIND[k].label}
                              </Badge>
                            ))}
                          </div>
                        )}
                        {item.source?.trim() ? (
                          <span className="text-xs leading-relaxed text-slate-700">{item.source}</span>
                        ) : (
                          <Badge tone="danger">Kaynak yok</Badge>
                        )}
                      </Td>
                      <Td className="text-xs leading-relaxed text-slate-600">{item.ref || "–"}</Td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </Table>
        </>
      )}
    </div>
  );
}

/** Scalars inline, short lists as chips, anything else as formatted JSON. */
function SettingValue({ value }: { value: unknown }) {
  if (value === null || value === undefined) return <span className="font-mono text-xs text-slate-400">null</span>;
  if (typeof value !== "object") {
    return (
      <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800">
        {typeof value === "string" ? `"${value}"` : String(value)}
      </code>
    );
  }
  if (Array.isArray(value) && value.length <= 12 && value.every((v) => v === null || typeof v !== "object")) {
    if (value.length === 0) return <span className="font-mono text-xs text-slate-400">[]</span>;
    return (
      <div className="flex max-w-xl flex-wrap gap-1">
        {value.map((v, i) => (
          <code key={i} className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800">
            {String(v)}
          </code>
        ))}
      </div>
    );
  }
  return (
    <pre className="max-h-72 max-w-xl overflow-auto whitespace-pre-wrap break-words rounded-lg bg-slate-50 p-2 font-mono text-xs text-slate-800 ring-1 ring-inset ring-slate-200">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

function safeDecode(s: string): string {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}
