"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useMemo, useState, type FormEvent } from "react";
import { ProgressBar, fmtDuration } from "@/components/evaluation";
import { Icon } from "@/components/icons";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  Checkbox,
  DescriptionList,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  LinkButton,
  Loading,
  PageHeader,
  Select,
  StatusPill,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { useAuth } from "@/lib/auth";
import {
  evalApi,
  errorMessage,
  type BriefOption,
  type EditRow,
  type ParticipantLink,
  type SampleDetail,
} from "@/lib/evalApi";
import { statusMeta } from "@/lib/labels";
import { formatDate, useLoad, usePoll } from "@/lib/useLoad";

function absoluteLink(path: string): string {
  return typeof window === "undefined" ? path : `${window.location.origin}${path}`;
}

async function copy(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

/** Blind-file conversion still running (worth polling). */
const blindBusy = (e: EditRow) => e.blind_status === "pending" || e.blind_status === "processing";

/** Blind status → status pill. "pending" here means queued for conversion, not awaiting approval. */
function BlindPill({ status }: { status: EditRow["blind_status"] }) {
  return <StatusPill status={status === "pending" ? "queued" : status} title={status} />;
}

const ITEM_TYPE_LABEL: Record<string, string> = { clip: "Klip", reference: "Referans" };

/** Sample detail: participants and their signed links, progress, RQ1 items or RQ2 edits. */
export default function SampleDetailPage() {
  const { id } = useParams<{ id: string }>();
  const sampleId = Number(id);
  const router = useRouter();
  const toast = useToast();
  const { canEdit, isAdmin } = useAuth();
  const sample = usePoll<SampleDetail>(
    () => evalApi.getSample(sampleId),
    [sampleId],
    (d) => (d.edits ?? []).some(blindBusy),
  );
  const [count, setCount] = useState("1");
  const [links, setLinks] = useState<ParticipantLink[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  async function run(key: string, fn: () => Promise<unknown>, ok?: string) {
    setBusy(key);
    try {
      await fn();
      if (ok) toast.success(ok);
      await sample.reload();
    } catch (err) {
      toast.error("İşlem başarısız", errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function removeSample() {
    setDeleting(true);
    try {
      await evalApi.deleteSample(sampleId);
      toast.success("Örneklem silindi");
      router.push("/evaluation");
    } catch (err) {
      toast.error("Örneklem silinemedi", errorMessage(err));
      setDeleting(false);
      setConfirmDelete(false);
    }
  }

  const crumbs = [{ label: "Değerlendirme", href: "/evaluation" }, { label: `Örneklem #${sampleId}` }];

  const s = sample.data;
  if (sample.loading && !s) {
    return (
      <div>
        <PageHeader breadcrumbs={crumbs} title={`Örneklem #${sampleId}`} />
        <Loading />
      </div>
    );
  }
  if (!s) {
    return (
      <div>
        <PageHeader breadcrumbs={crumbs} title={`Örneklem #${sampleId}`} />
        <ErrorBox message={sample.error ?? "Örneklem bulunamadı."} onRetry={() => void sample.reload()} />
      </div>
    );
  }
  const role = s.kind === "rq1" ? "coder" : "rater";
  const roleLabel = role === "coder" ? "Kodlayıcı" : "Puanlayıcı";

  return (
    <div className="space-y-6">
      <PageHeader
        breadcrumbs={crumbs}
        title={s.name}
        meta={
          <>
            <Badge tone="accent">{s.kind.toUpperCase()}</Badge>
            <StatusPill status={s.status} />
            <span className="text-xs text-slate-500">
              Örneklem #{s.sample_id} · tohum <span className="font-mono">{s.seed}</span> · ayarlar v{s.settings_version}{" "}
              · {formatDate(s.created_at)}
            </span>
          </>
        }
        actions={
          <>
            {s.kind === "rq1" && (
              <LinkButton href={`/evaluation/${s.sample_id}/consensus`} variant="secondary" icon="users">
                Uzlaşı
              </LinkButton>
            )}
            <LinkButton href={`/evaluation/${s.sample_id}/results`} variant="secondary" icon="chart">
              Sonuçlar
            </LinkButton>
            {canEdit && s.status === "open" && (
              <Button
                variant="secondary"
                icon="lock"
                loading={busy === "status"}
                onClick={() => run("status", () => evalApi.setStatus(sampleId, "closed"), "Örneklem kapatıldı")}
              >
                Kapat
              </Button>
            )}
            {canEdit && s.status === "closed" && (
              <Button
                variant="secondary"
                icon="refresh"
                loading={busy === "status"}
                onClick={() => run("status", () => evalApi.setStatus(sampleId, "open"), "Örneklem yeniden açıldı")}
              >
                Yeniden aç
              </Button>
            )}
            {isAdmin && (
              <Button variant="danger" icon="trash" onClick={() => setConfirmDelete(true)}>
                Sil
              </Button>
            )}
          </>
        }
      />

      {Boolean(s.config.deviates_from_settings) && (
        <Callout tone="warning" title="Ön kayıtlı boyuttan sapma">
          <span title="T3.7">
            Bu örneklem ön kayıtlı örneklem boyutundan sapıyor (pilot ya da kayıtlı sapma); sonuçlarda raporlanır.
          </span>
        </Callout>
      )}

      <Card
        title={role === "coder" ? "Kodlayıcılar" : "Puanlayıcılar"}
        icon="users"
        description={
          <>
            Takma adlı katılımcılar. Her kişiye kendi bağlantısını gönderin; bağlantı, uygulama hesabı olmadan kör{" "}
            {role === "coder" ? "kodlama" : "puanlama"} ekranını açar. Bir katılımcıyı devre dışı bırakmak önceki tüm
            bağlantılarını geçersiz kılar. Ad veya e-posta saklanmaz.
            {s.kind === "rq2" && s.status === "draft" && " Puanlama sıraları çalışma kilitlendiğinde çekilir."}
          </>
        }
        bodyClassName="p-0"
      >
        {canEdit && s.status !== "closed" && (
          <div className="flex flex-wrap items-end gap-2 border-b border-slate-100 px-5 py-4">
            <Field label="Adet" className="w-24">
              <Input value={count} inputMode="numeric" onChange={(e) => setCount(e.target.value)} />
            </Field>
            <Button
              icon="plus"
              loading={busy === "add"}
              onClick={() =>
                run(
                  "add",
                  async () => {
                    const created = await evalApi.addParticipants(sampleId, Number(count) || 1);
                    setLinks(created);
                  },
                  "Katılımcılar eklendi; bağlantıları aşağıdan kopyalayın.",
                )
              }
            >
              {roleLabel} ekle
            </Button>
          </div>
        )}
        {links.length > 0 && (
          <div className="border-b border-slate-100 px-5 py-4">
            <Callout
              tone="success"
              title="Bağlantılar"
              action={
                <Button size="xs" variant="ghost" icon="x" aria-label="Kapat" title="Kapat" onClick={() => setLinks([])} />
              }
            >
              <ul className="mt-1 space-y-1.5">
                {links.map((l) => (
                  <li key={l.participant_id} className="flex items-center gap-2">
                    <span className="w-10 shrink-0 font-semibold">{l.code}</span>
                    <code className="min-w-0 flex-1 truncate rounded bg-white/70 px-1.5 py-0.5 text-xs">
                      {absoluteLink(l.path)}
                    </code>
                    <Button
                      size="xs"
                      variant="secondary"
                      icon="link"
                      onClick={async () => {
                        if (await copy(absoluteLink(l.path))) toast.success(`${l.code} bağlantısı kopyalandı`);
                        else toast.error("Kopyalanamadı", "Bağlantıyı elle seçip kopyalayın.");
                      }}
                    >
                      Kopyala
                    </Button>
                  </li>
                ))}
              </ul>
            </Callout>
          </div>
        )}
        {s.participants.length === 0 ? (
          <EmptyState
            icon="users"
            title="Henüz katılımcı yok"
            description={canEdit && s.status !== "closed" ? `Yukarıdan ${roleLabel.toLowerCase()} ekleyin.` : undefined}
          />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Kod</Th>
                <Th>Durum</Th>
                <Th>Onam</Th>
                <Th>İlerleme</Th>
                {canEdit && <Th className="text-right">İşlemler</Th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {s.participants.map((p) => (
                <tr key={p.participant_id} className="hover:bg-slate-50/60">
                  <Td className="font-semibold text-slate-900">{p.code}</Td>
                  <Td>{p.active ? <Badge tone="success">Etkin</Badge> : <Badge>İptal edildi</Badge>}</Td>
                  <Td className="whitespace-nowrap text-xs">
                    {p.consented_at ? formatDate(p.consented_at) : <span className="text-slate-400">henüz yok</span>}
                  </Td>
                  <Td>
                    <ProgressBar done={p.done} total={p.total} />
                  </Td>
                  {canEdit && (
                    <Td>
                      <div className="flex justify-end gap-1">
                        {p.active && (
                          <>
                            <Button
                              size="xs"
                              variant="secondary"
                              icon="link"
                              loading={busy === `link-${p.participant_id}`}
                              onClick={() =>
                                run(
                                  `link-${p.participant_id}`,
                                  async () => {
                                    const l = await evalApi.participantLink(p.participant_id);
                                    const ok = await copy(absoluteLink(l.path));
                                    setLinks([l]);
                                    if (!ok) throw new Error("Kopyalanamadı; bağlantı yukarıda gösteriliyor.");
                                  },
                                  `${p.code} bağlantısı kopyalandı`,
                                )
                              }
                            >
                              Bağlantıyı kopyala
                            </Button>
                            <Button
                              size="xs"
                              variant="ghost"
                              disabled={busy === `active-${p.participant_id}`}
                              onClick={() =>
                                run(
                                  `active-${p.participant_id}`,
                                  () => evalApi.setParticipantActive(p.participant_id, false),
                                  `${p.code} devre dışı bırakıldı`,
                                )
                              }
                            >
                              İptal et
                            </Button>
                          </>
                        )}
                        {!p.active && (
                          <Button
                            size="xs"
                            variant="ghost"
                            icon="refresh"
                            loading={busy === `active-${p.participant_id}`}
                            onClick={() =>
                              run(
                                `active-${p.participant_id}`,
                                async () => {
                                  const l = await evalApi.setParticipantActive(p.participant_id, true);
                                  if ("token" in l) setLinks([l]);
                                },
                                `${p.code} yeni bağlantıyla yeniden etkinleştirildi`,
                              )
                            }
                          >
                            Yeniden etkinleştir
                          </Button>
                        )}
                      </div>
                    </Td>
                  )}
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>

      {s.kind === "rq1" ? (
        <Rq1Items sample={s} />
      ) : (
        <Rq2Edits sample={s} canEdit={canEdit} onChange={() => sample.reload()} pollError={sample.pollError} />
      )}

      <Dialog
        open={confirmDelete}
        onClose={() => !deleting && setConfirmDelete(false)}
        title="Örneklemi sil"
        description={s.name}
        footer={
          <>
            <Button variant="secondary" disabled={deleting} onClick={() => setConfirmDelete(false)}>
              Vazgeç
            </Button>
            <Button variant="danger" icon="trash" loading={deleting} onClick={() => void removeSample()}>
              Kalıcı olarak sil
            </Button>
          </>
        }
      >
        <Callout tone="danger">
          Örneklem tüm kodlamaları, puanlamaları ve katılımcı bağlantılarıyla birlikte silinir. Bu işlem geri alınamaz.
        </Callout>
      </Dialog>
    </div>
  );
}

function Rq1Items({ sample }: { sample: SampleDetail }) {
  const items = sample.items ?? [];
  const alloc = (sample.config.allocation ?? {}) as Record<string, Record<string, number>>;
  const mv = (sample.config.model_versions ?? {}) as Record<string, string | null>;
  const joinAlloc = (m: Record<string, number> | undefined) =>
    Object.entries(m ?? {})
      .map(([c, n]) => `${c} ${n}`)
      .join(", ") || "–";
  return (
    <Card
      title={`Öğeler (${items.length})`}
      icon="list"
      description="Model cevapları örneklem çekilirken dondurulur; kodlayıcılar bunları asla görmez. Yalnızca araştırmacı görünümü."
      bodyClassName="p-0"
    >
      <div className="border-b border-slate-100 px-5 py-4">
        <DescriptionList
          columns={3}
          items={[
            { label: "Klip dağılımı", value: joinAlloc(alloc.clips) },
            { label: "Referans dağılımı", value: joinAlloc(alloc.references) },
            {
              label: "Model sürümü",
              value: (
                <span className="text-xs">
                  klip <code className="rounded bg-slate-100 px-1">{mv.clip ?? "–"}</code> · referans{" "}
                  <code className="rounded bg-slate-100 px-1">{mv.reference ?? "–"}</code>
                </span>
              ),
            },
          ]}
        />
      </div>
      {items.length === 0 ? (
        <EmptyState icon="list" title="Bu örneklemde öğe yok" />
      ) : (
        <Table className="rounded-none shadow-none ring-0">
          <thead>
            <tr>
              <Th>#</Th>
              <Th>Tür</Th>
              <Th>Kategori</Th>
              <Th>Kaynak</Th>
              <Th>Model sürümü</Th>
              <Th>Talimat sürümü</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {items.map((it, n) => (
              <tr key={it.uid} className="hover:bg-slate-50/60">
                <Td className="tabular-nums text-slate-500">{n + 1}</Td>
                <Td>
                  <Badge tone={it.item_type === "clip" ? "accent" : "info"}>
                    {ITEM_TYPE_LABEL[it.item_type] ?? it.item_type}
                  </Badge>
                </Td>
                <Td>{it.category}</Td>
                <Td>
                  {it.clip_id ? (
                    <Link href={`/clips/${it.clip_id}`} className="text-indigo-700 hover:underline">
                      klip #{it.clip_id}
                    </Link>
                  ) : it.reference_id ? (
                    <Link href={`/references/${it.reference_id}`} className="text-indigo-700 hover:underline">
                      referans #{it.reference_id}
                    </Link>
                  ) : (
                    <span className="text-slate-400">silinmiş</span>
                  )}
                </Td>
                <Td className="font-mono text-xs">{it.model_version}</Td>
                <Td className="font-mono text-xs">{it.instruction_version}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </Card>
  );
}

function Rq2Edits({
  sample,
  canEdit,
  onChange,
  pollError,
}: {
  sample: SampleDetail;
  canEdit: boolean;
  onChange: () => Promise<void>;
  pollError: string | null;
}) {
  const toast = useToast();
  const briefs = useLoad<BriefOption[]>(() => evalApi.briefs(), []);
  const [auto, setAuto] = useState({ brief: "", creative: "", minutes: "", note: "" });
  const [manual, setManual] = useState({ brief: "", minutes: "", editor: "", note: "" });
  const [file, setFile] = useState<File | null>(null);
  const [accept, setAccept] = useState(false);
  const [preview, setPreview] = useState<{ uid: string; url: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const draft = sample.status === "draft";
  const edits = sample.edits ?? [];
  const planned = Number(sample.config.briefs ?? 0);
  const converting = edits.filter(blindBusy).length;

  const byBrief = useMemo(() => {
    const m = new Map<number, { auto?: EditRow; manual?: EditRow }>();
    for (const e of edits) m.set(e.brief_id, { ...(m.get(e.brief_id) ?? {}), [e.kind]: e });
    return m;
  }, [edits]);
  const briefOpt = (id: string) => briefs.data?.find((b) => String(b.brief_id) === id);

  async function act(key: string, fn: () => Promise<unknown>, ok?: string): Promise<boolean> {
    setBusy(key);
    try {
      await fn();
      if (ok) toast.success(ok);
      await onChange();
      return true;
    } catch (err) {
      toast.error("İşlem başarısız", errorMessage(err));
      return false;
    } finally {
      setBusy(null);
    }
  }

  async function addAuto(e: FormEvent) {
    e.preventDefault();
    await act(
      "auto",
      async () => {
        await evalApi.addAutoEdit(sample.sample_id, {
          brief_id: Number(auto.brief),
          creative_id: Number(auto.creative),
          production_seconds: auto.minutes ? Number(auto.minutes) * 60 : null,
          timing_note: auto.note || undefined,
        });
        setAuto({ brief: "", creative: "", minutes: "", note: "" });
      },
      "Otomatik kurgu kaydedildi",
    );
  }

  async function addManual(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    await act(
      "manual",
      async () => {
        await evalApi.addManualEdit(sample.sample_id, {
          brief_id: Number(manual.brief),
          production_seconds: Number(manual.minutes) * 60,
          editor_code: manual.editor || undefined,
          timing_note: manual.note || undefined,
          file,
        });
        setManual({ brief: "", minutes: "", editor: "", note: "" });
        setFile(null);
      },
      "Manuel kurgu yüklendi; kör dosya hazırlanıyor",
    );
  }

  async function showPreview(uid: string) {
    try {
      const { token } = await evalApi.mediaToken(sample.sample_id);
      setPreview({ uid, url: evalApi.mediaUrl(`/api/eval/media/${uid}`, token) });
    } catch (err) {
      toast.error("Önizleme açılamadı", errorMessage(err));
    }
  }

  return (
    <>
      <Card
        title={`Kurgular · ${byBrief.size}/${planned} brief`}
        icon="film"
        description={
          converting > 0
            ? `${converting} kör dosya hazırlanıyor; liste otomatik yenilenir.`
            : "Puanlayıcılar yalnızca kör dosyaları görür; hangi kurgunun otomatik olduğu gizlidir."
        }
        bodyClassName="p-0"
      >
        {pollError && (
          <p className="px-5 pt-3 text-xs text-amber-700" title={pollError}>
            Kör dosya durumu yenilenemedi, yeniden deneniyor…
          </p>
        )}
        {edits.length === 0 ? (
          <EmptyState
            icon="film"
            title="Henüz kurgu kaydedilmedi"
            description={canEdit && draft ? "Aşağıdaki formlarla her brief için bir otomatik ve bir manuel kurgu kaydedin." : undefined}
          />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Brief</Th>
                <Th>Kategori</Th>
                <Th>Tür</Th>
                <Th>Üretim süresi</Th>
                <Th>Zamanlama</Th>
                <Th>Kör dosya</Th>
                <Th className="text-right">İşlemler</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {edits.map((e) => (
                <tr key={e.edit_id} className="hover:bg-slate-50/60">
                  <Td>
                    <Link href={`/briefs/${e.brief_id}`} className="font-medium text-indigo-700 hover:underline">
                      #{e.brief_id}
                    </Link>
                  </Td>
                  <Td>{e.category}</Td>
                  <Td>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge tone={e.kind === "auto" ? "accent" : "neutral"} title={e.kind}>
                        {e.kind === "auto" ? "Otomatik" : "Manuel"}
                      </Badge>
                      {e.creative_id ? <span className="text-xs text-slate-500">kreatif #{e.creative_id}</span> : null}
                      {e.editor_code ? <span className="text-xs text-slate-500">{e.editor_code}</span> : null}
                      {e.kind === "manual" && (
                        <Link
                          href={`/briefs/${e.brief_id}/editor-sheet`}
                          target="_blank"
                          className="text-xs text-indigo-700 hover:underline"
                          title="Kurgucuya verilen brief sayfası"
                        >
                          brief sayfası
                        </Link>
                      )}
                    </div>
                  </Td>
                  <Td className="whitespace-nowrap tabular-nums">{fmtDuration(e.production_seconds)}</Td>
                  <Td className="text-xs text-slate-500">{String(e.timing_meta?.method ?? "")}</Td>
                  <Td>
                    <BlindPill status={e.blind_status} />
                    {e.blind_error && (
                      <div className="mt-1 max-w-xs truncate text-xs text-rose-700" title={e.blind_error}>
                        {e.blind_error}
                      </div>
                    )}
                  </Td>
                  <Td>
                    <div className="flex justify-end gap-1">
                      {e.blind_status === "ready" && (
                        <Button size="xs" variant="secondary" icon="eye" onClick={() => void showPreview(e.uid)}>
                          Önizle
                        </Button>
                      )}
                      {canEdit && (e.blind_status === "failed" || e.blind_status === "pending") && (
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="refresh"
                          loading={busy === `retry-${e.edit_id}`}
                          onClick={() =>
                            void act(`retry-${e.edit_id}`, () => evalApi.retryBlind(e.edit_id), "Kör dosya yeniden sıraya alındı")
                          }
                        >
                          Yeniden dene
                        </Button>
                      )}
                      {canEdit && draft && (
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="trash"
                          className="text-rose-600 hover:bg-rose-50 hover:text-rose-700"
                          loading={busy === `remove-${e.edit_id}`}
                          onClick={() => void act(`remove-${e.edit_id}`, () => evalApi.deleteEdit(e.edit_id), "Kurgu kaldırıldı")}
                        >
                          Kaldır
                        </Button>
                      )}
                    </div>
                  </Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
        {preview && (
          <div className="border-t border-slate-100 px-5 py-4">
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-500">Puanlayıcıların göreceği kör dosya</span>
              <Button size="xs" variant="ghost" icon="x" onClick={() => setPreview(null)}>
                Kapat
              </Button>
            </div>
            <video key={preview.url} src={preview.url} controls className="max-h-96 rounded-lg bg-black" />
          </div>
        )}
        {canEdit && draft && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 bg-slate-50/60 px-5 py-4">
            <Checkbox
              checked={accept}
              onChange={setAccept}
              label={`${planned} brief hedefinden sapmayı kabul et`}
              hint="Sapma kaydedilir ve sonuçlarda raporlanır."
            />
            <Button
              icon="lock"
              loading={busy === "lock"}
              onClick={() => void act("lock", () => evalApi.lock(sample.sample_id, accept), "Kurgular kilitlendi, puanlama açıldı")}
            >
              Kurguları kilitle ve puanlamayı aç
            </Button>
          </div>
        )}
      </Card>

      {canEdit && draft && (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Otomatik kurgu kaydet" icon="sparkles" description="Onaylanmış, render edilmiş kreatif.">
            <ErrorBox message={briefs.error} onRetry={() => void briefs.reload()} />
            <form onSubmit={addAuto} className="space-y-4">
              <Field label="Brief" required>
                <Select value={auto.brief} onChange={(e) => setAuto({ ...auto, brief: e.target.value, creative: "" })} required>
                  <option value="">Seçin…</option>
                  {(briefs.data ?? []).map((b) => (
                    <option key={b.brief_id} value={b.brief_id} disabled={Boolean(byBrief.get(b.brief_id)?.auto)}>
                      #{b.brief_id} · {b.category} · {b.project_name} · {b.product_name}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Onaylı kreatif (render edilmiş video)" required>
                <Select value={auto.creative} onChange={(e) => setAuto({ ...auto, creative: e.target.value })} required>
                  <option value="">Seçin…</option>
                  {(briefOpt(auto.brief)?.creatives ?? []).map((c) => (
                    <option key={c.creative_id} value={c.creative_id} disabled={c.approval_status !== "approved" || !c.has_file}>
                      #{c.creative_id} · {statusMeta(c.approval_status).label}
                      {c.has_file ? "" : " · dosya yok"}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field
                label="Üretim süresi, elle (dakika)"
                hint={<span title="§3.6.2, Ç-5">Boş = ölçülen süre: görüntü yükleme → kreatif onayı</span>}
              >
                <Input value={auto.minutes} inputMode="decimal" onChange={(e) => setAuto({ ...auto, minutes: e.target.value })} />
              </Field>
              {auto.minutes && (
                <Field label="Elle girme gerekçesi" required>
                  <Input value={auto.note} onChange={(e) => setAuto({ ...auto, note: e.target.value })} required />
                </Field>
              )}
              <Button type="submit" icon="check" loading={busy === "auto"} disabled={!auto.brief || !auto.creative}>
                Kaydet
              </Button>
            </form>
          </Card>
          <Card title="Manuel kurgu kaydet" icon="upload" description="Bir kurgucunun elle hazırladığı nihai video.">
            <ErrorBox message={briefs.error} onRetry={() => void briefs.reload()} />
            <form onSubmit={addManual} className="space-y-4">
              <Field
                label="Brief"
                required
                hint={
                  manual.brief ? (
                    <Link
                      href={`/briefs/${manual.brief}/editor-sheet`}
                      target="_blank"
                      className="inline-flex items-center gap-1 font-medium text-indigo-700 hover:underline"
                    >
                      <Icon name="file" className="h-3.5 w-3.5" /> Brief #{manual.brief} için kurgucu brief sayfası
                    </Link>
                  ) : (
                    "Kurgucuya, seçilen brief'in yazdırılabilir kurgucu brief sayfası verilir."
                  )
                }
              >
                <Select value={manual.brief} onChange={(e) => setManual({ ...manual, brief: e.target.value })} required>
                  <option value="">Seçin…</option>
                  {(briefs.data ?? []).map((b) => (
                    <option key={b.brief_id} value={b.brief_id} disabled={Boolean(byBrief.get(b.brief_id)?.manual)}>
                      #{b.brief_id} · {b.category} · {b.project_name} · {b.product_name}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Nihai video dosyası" required hint="Anlamsız bir adla saklanır; dosya adı tutulmaz.">
                <input
                  type="file"
                  accept="video/*"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  className="block w-full text-sm text-slate-700 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-200"
                  required
                />
              </Field>
              <Field label="Üretim süresi (dakika)" required hint={<span title="§3.6.2">Ham görüntü → nihai dosya</span>}>
                <Input
                  value={manual.minutes}
                  inputMode="decimal"
                  onChange={(e) => setManual({ ...manual, minutes: e.target.value })}
                  required
                />
              </Field>
              <div className="grid gap-4 sm:grid-cols-2">
                <Field label="Kurgucu kodu" hint="Takma ad, ör. E01 (isim yazmayın)">
                  <Input value={manual.editor} onChange={(e) => setManual({ ...manual, editor: e.target.value })} />
                </Field>
                <Field label="Zamanlama notu">
                  <Input value={manual.note} onChange={(e) => setManual({ ...manual, note: e.target.value })} />
                </Field>
              </div>
              <Button
                type="submit"
                icon="upload"
                loading={busy === "manual"}
                disabled={!manual.brief || !manual.minutes || !file}
              >
                Yükle
              </Button>
            </form>
          </Card>
        </div>
      )}
    </>
  );
}
