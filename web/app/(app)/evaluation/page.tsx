"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  StatusPill,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { evalApi, errorMessage, type Eligibility, type EvalSettings, type SampleListRow } from "@/lib/evalApi";
import { formatDate, useLoad } from "@/lib/useLoad";

const KEY_SETTINGS: [string, string][] = [
  ["rq1_sample_size", "RQ1 örneklemi"],
  ["rq1_coders", "Kodlayıcı"],
  ["kappa_target", "κ hedefi"],
  ["kappa_weights", "Ağırlıklı κ"],
  ["rq2_briefs", "RQ2 brief sayısı"],
  ["rq2_raters", "Puanlayıcı"],
  ["noninferiority_margin", "Marj Δ"],
  ["icc", "ICC"],
];

const ELIGIBLE_LABEL = { clips: "Uygun klipler", references: "Uygun referanslar" } as const;

function short(v: unknown): string {
  if (v && typeof v === "object" && !Array.isArray(v)) {
    const o = v as Record<string, unknown>;
    if ("form" in o) return String(o.form);
    return Object.entries(o)
      .map(([k, x]) => `${x} ${k}`)
      .join(" + ");
  }
  return String(v);
}

/** Evaluation overview: pre-registered settings, eligible material, samples (report §3.6, T3.7). */
export default function EvaluationPage() {
  const { canEdit } = useAuth();
  const router = useRouter();
  const toast = useToast();
  const settings = useLoad<EvalSettings>(() => evalApi.settings(), []);
  const elig = useLoad<Eligibility>(() => evalApi.eligibility(), []);
  const samples = useLoad<SampleListRow[]>(() => evalApi.listSamples(), []);
  const [rq1, setRq1] = useState({ name: "", seed: "", n_clips: "", n_references: "", clip_mv: "", ref_mv: "" });
  const [rq2, setRq2] = useState({ name: "", seed: "" });
  const [busy, setBusy] = useState<"rq1" | "rq2" | null>(null);

  const num = (s: string) => (s.trim() === "" ? null : Number(s));

  async function createRq1(e: FormEvent) {
    e.preventDefault();
    setBusy("rq1");
    try {
      const s = await evalApi.createRq1({
        name: rq1.name,
        seed: num(rq1.seed),
        n_clips: num(rq1.n_clips),
        n_references: num(rq1.n_references),
        clip_model_version: rq1.clip_mv || null,
        reference_model_version: rq1.ref_mv || null,
      });
      toast.success("Örneklem çekildi", s.name);
      router.push(`/evaluation/${s.sample_id}`);
    } catch (err) {
      toast.error("Örneklem çekilemedi", errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function createRq2(e: FormEvent) {
    e.preventDefault();
    setBusy("rq2");
    try {
      const s = await evalApi.createRq2({ name: rq2.name, seed: num(rq2.seed) });
      toast.success("Çalışma oluşturuldu", s.name);
      router.push(`/evaluation/${s.sample_id}`);
    } catch (err) {
      toast.error("Çalışma oluşturulamadı", errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  const eligRows = (kind: "clips" | "references") =>
    Object.entries(elig.data?.[kind] ?? {}).flatMap(([cat, byMv]) =>
      Object.entries(byMv).map(([mv, n]) => ({ cat, mv, n })),
    );

  const list = samples.data ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Değerlendirme"
        subtitle={
          <span title="Rapor §3.6, Tablo 3.7">
            RQ1: indikatör cevaplarının insan kodlayıcılarla uyumu · RQ2: otomatik ve manuel kurguların karşılaştırılması
          </span>
        }
      />

      <Callout tone="info" title="Kodlama, kurgu ve puanlama insan görevleridir">
        <span title="§3.6.2, §3.7">
          Kodlayıcılar ve puanlayıcılar takma adla (C01, R07) katılır: kendilerine özel imzalı bağlantıyı açar,
          bilgilendirilmiş onam verir; modelin cevaplarını ya da hangi kurgunun otomatik olduğunu asla görmezler. Aşağıdaki
          tüm değerler veri toplamadan önce <code className="rounded bg-sky-100 px-1">config/settings/evaluation.json</code>{" "}
          içinde sabitlenmiştir.
        </span>
      </Callout>

      <Card
        title="Ön kayıtlı ayarlar"
        icon="sliders"
        description="Fareyle üzerine gelince ayarın kaynağı görünür."
        actions={settings.data ? <Badge tone="neutral">v{settings.data.version}</Badge> : undefined}
      >
        <ErrorBox message={settings.error} onRetry={() => void settings.reload()} />
        {settings.loading && !settings.data ? (
          <Loading />
        ) : (
          settings.data && (
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {KEY_SETTINGS.map(([k, label]) => {
                const it = settings.data!.items[k];
                return it ? (
                  <div
                    key={k}
                    className="rounded-lg bg-slate-50 px-3 py-2.5 ring-1 ring-inset ring-slate-200"
                    title={`${it.ref}\nKaynak: ${it.source}`}
                  >
                    <div className="text-xs font-medium text-slate-500">{label}</div>
                    <div className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{short(it.value)}</div>
                    <div className="mt-0.5 truncate text-[11px] text-slate-400">{it.source}</div>
                  </div>
                ) : null;
              })}
            </div>
          )
        )}
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="RQ1 · Yeni kodlama örneklemi"
          icon="beaker"
          description={
            <span title="§3.7">
              Kategori başına dengeli, tohumlu rastgele seçim. Yalnızca analiz edilmiş klipler (kullanım hakkı onaylı,
              proxy&apos;li) ve medyası olan analiz edilmiş referanslar uygundur; her öğe türü için tek model sürümü.
            </span>
          }
        >
          <ErrorBox message={elig.error} onRetry={() => void elig.reload()} />
          <div className="mb-5 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
            {(["clips", "references"] as const).map((k) => {
              const rows = eligRows(k);
              return (
                <div key={k} className="rounded-lg bg-slate-50 px-3 py-2.5 ring-1 ring-inset ring-slate-200">
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <span className="font-medium text-slate-700">{ELIGIBLE_LABEL[k]}</span>
                    <span className="text-slate-500">gerekli: {elig.data?.required[k] ?? "…"}</span>
                  </div>
                  {elig.loading && !elig.data ? (
                    <div className="text-slate-400">Yükleniyor…</div>
                  ) : rows.length === 0 ? (
                    <div className="text-slate-400">yok</div>
                  ) : (
                    <ul className="space-y-0.5">
                      {rows.map((r) => (
                        <li key={`${r.cat}-${r.mv}`} className="flex items-baseline justify-between gap-2">
                          <span className="min-w-0 truncate text-slate-700">
                            {r.cat} <span className="font-mono text-[11px] text-slate-400">{r.mv}</span>
                          </span>
                          <span className="font-semibold tabular-nums text-slate-900">{r.n}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              );
            })}
          </div>
          {canEdit ? (
            <form onSubmit={createRq1} className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <Field label="Ad" required className="sm:col-span-2">
                <Input value={rq1.name} onChange={(e) => setRq1({ ...rq1, name: e.target.value })} required />
              </Field>
              <Field label="Tohum (seed)" hint="Boş = rastgele, kaydedilir">
                <Input value={rq1.seed} inputMode="numeric" onChange={(e) => setRq1({ ...rq1, seed: e.target.value })} />
              </Field>
              <div className="hidden sm:block" />
              <Field label="Klip sayısı" hint={<span title="T3.7">Boş = ön kayıtlı boyut (pilot için daha küçük)</span>}>
                <Input value={rq1.n_clips} inputMode="numeric" onChange={(e) => setRq1({ ...rq1, n_clips: e.target.value })} />
              </Field>
              <Field label="Referans sayısı" hint={<span title="T3.7">Boş = ön kayıtlı boyut</span>}>
                <Input
                  value={rq1.n_references}
                  inputMode="numeric"
                  onChange={(e) => setRq1({ ...rq1, n_references: e.target.value })}
                />
              </Field>
              <Field label="Klip model sürümü" hint="Yalnızca birden fazla sürüm varsa">
                <Input value={rq1.clip_mv} onChange={(e) => setRq1({ ...rq1, clip_mv: e.target.value })} />
              </Field>
              <Field label="Referans model sürümü">
                <Input value={rq1.ref_mv} onChange={(e) => setRq1({ ...rq1, ref_mv: e.target.value })} />
              </Field>
              <div className="sm:col-span-2">
                <Button type="submit" icon="beaker" loading={busy === "rq1"} disabled={busy !== null || !rq1.name}>
                  Örneklem çek
                </Button>
              </div>
            </form>
          ) : (
            <Callout tone="neutral">Örneklem çekmek için yönetici veya kreatif rolü gerekir.</Callout>
          )}
        </Card>

        <Card
          title="RQ2 · Yeni puanlama çalışması"
          icon="users"
          description="Her brief için bir otomatik (onaylı kreatif) ve bir manuel kurguyu üretim süresiyle kaydedin; ardından kör ve rastgele sıralı puanlamayı açmak için çalışmayı kilitleyin."
        >
          {canEdit ? (
            <form onSubmit={createRq2} className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <Field label="Ad" required className="sm:col-span-2">
                <Input value={rq2.name} onChange={(e) => setRq2({ ...rq2, name: e.target.value })} required />
              </Field>
              <Field label="Tohum (seed)" hint="Boş = rastgele, kaydedilir">
                <Input value={rq2.seed} inputMode="numeric" onChange={(e) => setRq2({ ...rq2, seed: e.target.value })} />
              </Field>
              <div className="sm:col-span-2">
                <Button type="submit" icon="plus" loading={busy === "rq2"} disabled={busy !== null || !rq2.name}>
                  Çalışma oluştur
                </Button>
              </div>
            </form>
          ) : (
            <Callout tone="neutral">Çalışma oluşturmak için yönetici veya kreatif rolü gerekir.</Callout>
          )}
        </Card>
      </div>

      <Card
        title="Örneklemler"
        icon="list"
        description={list.length ? `${list.length} örneklem` : undefined}
        bodyClassName="p-0"
      >
        {samples.error && (
          <div className="px-5 pt-4">
            <ErrorBox message={samples.error} onRetry={() => void samples.reload()} />
          </div>
        )}
        {samples.loading && !samples.data ? (
          <div className="px-5">
            <Loading />
          </div>
        ) : list.length === 0 ? (
          !samples.error && (
            <EmptyState
              icon="beaker"
              title="Henüz örneklem yok"
              description="Yukarıdan bir RQ1 kodlama örneklemi çekin ya da bir RQ2 puanlama çalışması oluşturun."
            />
          )
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>ID</Th>
                <Th>Çalışma</Th>
                <Th>Ad</Th>
                <Th>Durum</Th>
                <Th className="text-right">Birim</Th>
                <Th className="text-right">Katılımcı</Th>
                <Th>Tohum</Th>
                <Th>Oluşturulma</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((s) => (
                <tr key={s.sample_id} className="hover:bg-slate-50/60">
                  <Td className="tabular-nums text-slate-500">#{s.sample_id}</Td>
                  <Td>
                    <Badge tone="accent">{s.kind.toUpperCase()}</Badge>
                  </Td>
                  <Td>
                    <Link href={`/evaluation/${s.sample_id}`} className="font-medium text-indigo-700 hover:underline">
                      {s.name}
                    </Link>
                  </Td>
                  <Td>
                    <StatusPill status={s.status} />
                  </Td>
                  <Td className="text-right tabular-nums">{s.units}</Td>
                  <Td className="text-right tabular-nums">{s.participants}</Td>
                  <Td className="font-mono text-xs">{s.seed}</Td>
                  <Td className="whitespace-nowrap text-xs text-slate-500">{formatDate(s.created_at)}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </div>
  );
}
