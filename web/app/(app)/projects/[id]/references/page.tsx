"use client";

// UC15 competitors + references, UC16 collection, UC19 own winners, UC20 metrics, UC17 profile suggestion
// (DFD 7.0 / 9.0, store D6). Competitor media is internal analysis only (R9).

import Link from "next/link";
import { useParams } from "next/navigation";
import { useState, type FormEvent } from "react";
import { fmtNum } from "@/components/media";
import {
  AnalysisBadge,
  ApprovalBadge,
  InternalUseNote,
  R9_ACK_TEXT,
  RoleSequence,
  SourceBadge,
  SuccessCell,
  humanize,
  isAnalysisActive,
  parseList,
  platformLabel,
  show,
  yesNo,
} from "@/components/references";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Callout,
  Card,
  Checkbox,
  Dialog,
  Disclosure,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  LinkButton,
  Loading,
  PageHeader,
  ProgressBar,
  Segmented,
  Select,
  Table,
  Td,
  Th,
} from "@/components/ui";
import {
  ApiError,
  REF_PLATFORMS,
  errorMessage,
  refApi,
  type CollectResult,
  type Competitor,
  type CompetitorIn,
  type OwnMetricsResult,
  type ProfileSuggestResult,
  type RefPlatform,
  type Reference,
} from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, usePoll, useLoad } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

type SourceFilter = "all" | "competitor" | "winner";

type Confirm = { kind: "reference"; ref: Reference } | { kind: "competitor"; competitor: Competitor } | null;

export default function ProjectReferencesPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();
  const project = useProjectScope(projectId);

  const competitors = useLoad<Competitor[]>(() => refApi.listCompetitors(projectId), [projectId]);
  const [source, setSource] = useState<SourceFilter>("all");
  // Background refresh every 3 s while any reference analysis is queued or processing.
  const refs = usePoll<Reference[]>(
    () => refApi.list(projectId, source),
    [projectId, source],
    (rs) => rs.some((r) => isAnalysisActive(r.analysis_status)),
  );

  const [busy, setBusy] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<Confirm>(null);

  async function run(key: string, fn: () => Promise<void>) {
    setBusy(key);
    try {
      await fn();
    } catch (err) {
      toast.error("İşlem başarısız", errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  const list = refs.data ?? [];
  const replaceRef = (r: Reference) => refs.setData(list.map((x) => (x.reference_id === r.reference_id ? r : x)));

  const analyze = (r: Reference) =>
    run(`analyze-${r.reference_id}`, async () => {
      replaceRef(await refApi.analyze(r.reference_id));
      toast.info(`Referans #${r.reference_id} analiz sırasına alındı`);
    });

  const removeRef = (r: Reference) =>
    run(`delete-${r.reference_id}`, async () => {
      await refApi.remove(r.reference_id);
      refs.setData(list.filter((x) => x.reference_id !== r.reference_id));
      toast.success(`Referans #${r.reference_id} silindi`);
    });

  async function deleteCompetitor(c: Competitor) {
    try {
      await refApi.deleteCompetitor(c.competitor_id);
      competitors.setData((competitors.data ?? []).filter((x) => x.competitor_id !== c.competitor_id));
      toast.success(`"${c.brand_name}" silindi`);
    } catch (err) {
      toast.error("Rakip silinemedi", errorMessage(err));
    }
  }

  const recompute = () =>
    run("score", async () => {
      const res = await refApi.score();
      toast.success(
        "Başarı puanları yeniden hesaplandı",
        `${res.scored} rakip referansı puanlandı (tüm projeler); ${res.successful} tanesi ${fmtNum(res.threshold, 2)} eşiğinde ya da üzerinde.`,
      );
      await refs.reload();
    });

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Referanslar" },
        ]}
        title="Referanslar"
        subtitle="Rakip reklamları ve kendi başarılı içeriklerinizi toplayın, metriklerini girin, yapılarını analiz edin ve bunlardan referans profilleri önerin."
        actions={
          <LinkButton href="/profiles" variant="secondary" iconRight="arrowRight">
            Profiller
          </LinkButton>
        }
      />
      <InternalUseNote />

      {!canEdit && (
        <Callout tone="neutral" className="mb-6">
          Salt okunur: rolünüz referans ekleyemez veya değiştiremez.
        </Callout>
      )}

      <CompetitorsCard
        competitors={competitors.data}
        loading={competitors.loading}
        error={competitors.error}
        onRetry={() => void competitors.reload()}
        canEdit={canEdit}
        projectId={projectId}
        onChange={(l) => competitors.setData(l)}
        onDelete={(c) => setConfirm({ kind: "competitor", competitor: c })}
      />

      {canEdit && (
        <div className="mb-6 grid gap-6 xl:grid-cols-2">
          <AddReferenceCard
            projectId={projectId}
            competitors={competitors.data ?? []}
            onAdded={(r) => {
              if (source !== "winner") refs.setData([...list, r]);
              if (r.has_media)
                toast.success(
                  `Referans #${r.reference_id} eklendi`,
                  "Analizi tablodan ya da detay sayfasından başlatabilirsiniz.",
                );
              else
                toast.info(
                  `Referans #${r.reference_id} videosuz eklendi`,
                  "Videoyu daha sonra detay sayfasından yükleyebilirsiniz.",
                );
            }}
          />
          <ToolsCard
            projectId={projectId}
            scoring={busy === "score"}
            onRecompute={() => void recompute()}
            onChanged={() => void refs.reload()}
          />
        </div>
      )}

      <Card
        title="Referans listesi"
        description={
          list.length
            ? `${list.length} referans${refs.polling ? " · analiz sürüyor, liste otomatik yenileniyor" : ""}`
            : undefined
        }
        actions={
          <Segmented
            size="sm"
            value={source}
            onChange={setSource}
            options={[
              { value: "all", label: "Tümü" },
              { value: "competitor", label: "Rakip" },
              { value: "winner", label: "Kendi kazananlarımız" },
            ]}
          />
        }
        bodyClassName="p-0"
      >
        <div className="px-5 pt-3 empty:hidden">
          <ErrorBox message={refs.error} onRetry={() => void refs.reload()} />
        </div>
        {refs.pollError && <p className="px-5 pt-3 text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor…</p>}
        {refs.loading && !refs.data ? (
          <div className="px-5">
            <Loading />
          </div>
        ) : list.length === 0 ? (
          <EmptyState
            icon="target"
            title="Henüz referans yok"
            description={
              canEdit
                ? "Önce bir rakip ekleyin, ardından reklamlarını referans olarak ekleyin ya da kendi metrik dosyanızı içe aktarın."
                : undefined
            }
          />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Referans</Th>
                <Th>Kaynak</Th>
                <Th>Platform</Th>
                <Th>Rakip</Th>
                <Th>İçerik türü</Th>
                <Th>Yayın tarihi</Th>
                <Th>Video</Th>
                <Th>Başarı puanı</Th>
                <Th>Analiz</Th>
                <Th>Rol dizisi</Th>
                <Th>Baskın hook</Th>
                {canEdit && <Th className="text-right">İşlemler</Th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((r) => (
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
                  <Td className="text-xs">{r.content_type ?? "–"}</Td>
                  <Td className="whitespace-nowrap text-xs text-slate-500">{formatDate(r.posted_at)}</Td>
                  <Td>{r.has_media ? <Badge tone="success">Var</Badge> : <Badge tone="warning">Yok</Badge>}</Td>
                  <Td>
                    {r.source_type === "winner" ? (
                      <span className="text-xs text-slate-500" title="UC19">
                        Kazanan kuralı
                      </span>
                    ) : (
                      <SuccessCell score={r.success_score} successful={r.is_successful} />
                    )}
                  </Td>
                  <Td>
                    <AnalysisBadge status={r.analysis_status} />
                    {r.analysis_error && (
                      <div className="mt-1 max-w-xs whitespace-pre-wrap text-xs text-rose-700">{r.analysis_error}</div>
                    )}
                  </Td>
                  <Td>
                    <RoleSequence roles={r.role_sequence} />
                  </Td>
                  <Td className="text-xs">
                    {r.perceptual_summary?.dominant_hook_type
                      ? humanize(String(r.perceptual_summary.dominant_hook_type))
                      : "–"}
                  </Td>
                  {canEdit && (
                    <Td>
                      <div className="flex justify-end gap-1">
                        {r.has_media && !isAnalysisActive(r.analysis_status) && (
                          <Button
                            size="xs"
                            variant="ghost"
                            icon="refresh"
                            loading={busy === `analyze-${r.reference_id}`}
                            onClick={() => void analyze(r)}
                          >
                            {r.analysis_status ? "Yeniden analiz" : "Analiz et"}
                          </Button>
                        )}
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="trash"
                          title="Sil"
                          aria-label="Sil"
                          className="text-rose-600 hover:bg-rose-50 hover:text-rose-700"
                          disabled={busy === `delete-${r.reference_id}`}
                          onClick={() => setConfirm({ kind: "reference", ref: r })}
                        />
                      </div>
                    </Td>
                  )}
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>

      <Dialog
        open={confirm !== null}
        onClose={() => setConfirm(null)}
        title={confirm?.kind === "competitor" ? "Rakibi sil" : "Referansı sil"}
        description={
          confirm?.kind === "competitor"
            ? confirm.competitor.brand_name
            : confirm?.kind === "reference"
              ? `Referans #${confirm.ref.reference_id}`
              : undefined
        }
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirm(null)}>
              Vazgeç
            </Button>
            <Button
              variant="danger"
              icon="trash"
              onClick={() => {
                const c = confirm;
                setConfirm(null);
                if (c?.kind === "reference") void removeRef(c.ref);
                else if (c?.kind === "competitor") void deleteCompetitor(c.competitor);
              }}
            >
              Kalıcı olarak sil
            </Button>
          </>
        }
      >
        <Callout tone="danger">
          {confirm?.kind === "competitor"
            ? "Rakibe bağlı referanslar da silinebilir. Bu işlem geri alınamaz."
            : "Referansın videosu ve metrikleri de silinir. Bu işlem geri alınamaz."}
        </Callout>
      </Dialog>
    </div>
  );
}

// ----------------------------------------------------------------- competitors (UC15)

interface CompetitorDraft {
  brand_name: string;
  product_name: string;
  meta_page_ids: string;
  subreddits: string;
  x_accounts: string;
}

const EMPTY_DRAFT: CompetitorDraft = { brand_name: "", product_name: "", meta_page_ids: "", subreddits: "", x_accounts: "" };

function toDraft(c: Competitor): CompetitorDraft {
  return {
    brand_name: c.brand_name,
    product_name: c.product_name ?? "",
    meta_page_ids: c.meta_page_ids.join(", "),
    subreddits: c.subreddits.join(", "),
    x_accounts: c.x_accounts.join(", "),
  };
}

function fromDraft(d: CompetitorDraft): CompetitorIn {
  return {
    brand_name: d.brand_name.trim(),
    product_name: d.product_name.trim() || null,
    meta_page_ids: parseList(d.meta_page_ids),
    subreddits: parseList(d.subreddits),
    x_accounts: parseList(d.x_accounts),
  };
}

function CompetitorsCard({
  competitors,
  loading,
  error,
  onRetry,
  canEdit,
  projectId,
  onChange,
  onDelete,
}: {
  competitors: Competitor[] | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  canEdit: boolean;
  projectId: number;
  onChange: (list: Competitor[]) => void;
  onDelete: (c: Competitor) => void;
}) {
  const toast = useToast();
  const list = competitors ?? [];
  const [editing, setEditing] = useState<number | "new" | null>(null);
  const [draft, setDraft] = useState<CompetitorDraft>(EMPTY_DRAFT);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [collect, setCollect] = useState<Record<number, CollectResult | { error: string }>>({});
  const [collecting, setCollecting] = useState<number | null>(null);

  function startNew() {
    setDraft(EMPTY_DRAFT);
    setEditing("new");
    setErr(null);
  }

  function startEdit(c: Competitor) {
    setDraft(toDraft(c));
    setEditing(c.competitor_id);
    setErr(null);
  }

  async function save(e: FormEvent) {
    e.preventDefault();
    if (!draft.brand_name.trim()) {
      setErr("Marka adı zorunludur.");
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      if (editing === "new") {
        const c = await refApi.createCompetitor(projectId, fromDraft(draft));
        onChange([...list, c]);
        toast.success(`"${c.brand_name}" eklendi`);
      } else if (typeof editing === "number") {
        const c = await refApi.updateCompetitor(editing, fromDraft(draft));
        onChange(list.map((x) => (x.competitor_id === c.competitor_id ? c : x)));
        toast.success("Rakip güncellendi");
      }
      setEditing(null);
    } catch (e2) {
      toast.error("Rakip kaydedilemedi", errorMessage(e2));
    } finally {
      setBusy(false);
    }
  }

  async function runCollect(c: Competitor) {
    setCollecting(c.competitor_id);
    try {
      const res = await refApi.collect(c.competitor_id);
      setCollect((m) => ({ ...m, [c.competitor_id]: res }));
    } catch (e2) {
      const msg =
        e2 instanceof ApiError && (e2.status === 404 || e2.status === 405)
          ? "Toplama servisi sunucuda yok. Referansları elle ekleyin."
          : errorMessage(e2);
      setCollect((m) => ({ ...m, [c.competitor_id]: { error: msg } }));
    } finally {
      setCollecting(null);
    }
  }

  return (
    <Card
      title="Rakipler"
      icon="users"
      description="Rakip markalar ve resmi kaynaklardaki hesapları. Toplama yalnızca resmi API'leri kullanır."
      actions={
        canEdit &&
        editing === null && (
          <Button size="sm" icon="plus" onClick={startNew}>
            Rakip ekle
          </Button>
        )
      }
      className="mb-6"
      bodyClassName="p-0"
    >
      <div className="px-5 pt-3 empty:hidden">
        <ErrorBox message={error} onRetry={onRetry} />
      </div>
      {editing !== null && (
        <form onSubmit={save} className="space-y-4 border-b border-slate-100 bg-slate-50/60 px-5 py-4">
          <div className="text-sm font-semibold text-slate-900">
            {editing === "new" ? "Yeni rakip" : "Rakibi düzenle"}
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Marka adı" required>
              <Input value={draft.brand_name} onChange={(e) => setDraft({ ...draft, brand_name: e.target.value })} />
            </Field>
            <Field label="Ürün adı">
              <Input value={draft.product_name} onChange={(e) => setDraft({ ...draft, product_name: e.target.value })} />
            </Field>
            <Field label="Meta sayfa kimlikleri" hint="Virgülle ayırın. Yalnızca resmi Ad Library API ile kullanılır.">
              <Input value={draft.meta_page_ids} onChange={(e) => setDraft({ ...draft, meta_page_ids: e.target.value })} />
            </Field>
            <Field label="Subreddit'ler" hint="Virgülle ayırın, r/ olmadan.">
              <Input value={draft.subreddits} onChange={(e) => setDraft({ ...draft, subreddits: e.target.value })} />
            </Field>
            <Field label="X hesapları" hint="Virgülle ayrılmış marka hesapları (kişisel kullanıcı adı girmeyin).">
              <Input value={draft.x_accounts} onChange={(e) => setDraft({ ...draft, x_accounts: e.target.value })} />
            </Field>
          </div>
          {err && <p className="text-sm text-rose-700">{err}</p>}
          <div className="flex gap-2">
            <Button type="submit" icon="check" loading={busy}>
              {editing === "new" ? "Ekle" : "Kaydet"}
            </Button>
            <Button variant="secondary" onClick={() => setEditing(null)} disabled={busy}>
              Vazgeç
            </Button>
          </div>
        </form>
      )}

      {loading && !competitors ? (
        <div className="px-5">
          <Loading />
        </div>
      ) : list.length === 0 ? (
        <EmptyState
          icon="users"
          title="Henüz rakip yok"
          description={canEdit ? "Referans eklemek için önce bir rakip marka tanımlayın." : undefined}
        />
      ) : (
        <Table className="rounded-none shadow-none ring-0">
          <thead>
            <tr>
              <Th>Marka</Th>
              <Th>Ürün</Th>
              <Th>Meta sayfa kimlikleri</Th>
              <Th>Subreddit&apos;ler</Th>
              <Th>X hesapları</Th>
              <Th>Toplama</Th>
              {canEdit && <Th className="text-right">İşlemler</Th>}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {list.map((c) => {
              const res = collect[c.competitor_id];
              return (
                <tr key={c.competitor_id} className="hover:bg-slate-50/60">
                  <Td className="font-medium text-slate-900">{c.brand_name}</Td>
                  <Td>{c.product_name ?? "–"}</Td>
                  <Td className="text-xs">{c.meta_page_ids.join(", ") || "–"}</Td>
                  <Td className="text-xs">{c.subreddits.map((s) => `r/${s}`).join(", ") || "–"}</Td>
                  <Td className="text-xs">{c.x_accounts.join(", ") || "–"}</Td>
                  <Td className="max-w-xs">
                    {res ? <CollectStatus result={res} /> : <span className="text-xs text-slate-400">Çalıştırılmadı</span>}
                  </Td>
                  {canEdit && (
                    <Td>
                      <div className="flex justify-end gap-1">
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="download"
                          title="Resmi API'lerden topla"
                          loading={collecting === c.competitor_id}
                          onClick={() => void runCollect(c)}
                        >
                          Topla
                        </Button>
                        <Button size="xs" variant="ghost" icon="edit" onClick={() => startEdit(c)}>
                          Düzenle
                        </Button>
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="trash"
                          title="Sil"
                          aria-label="Sil"
                          className="text-rose-600 hover:bg-rose-50 hover:text-rose-700"
                          onClick={() => onDelete(c)}
                        />
                      </div>
                    </Td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </Table>
      )}
    </Card>
  );
}

const COLLECT_STATUS_LABEL: Record<string, string> = {
  ok: "Tamam",
  error: "Hata",
  disabled: "Kapalı",
};

function CollectStatus({ result }: { result: CollectResult | { error: string } }) {
  if ("error" in result) return <div className="text-xs text-rose-700">{result.error}</div>;
  const entries = Object.entries(result.platforms ?? {});
  const allDisabled = entries.length > 0 && entries.every(([, p]) => p.status === "disabled");
  return (
    <div className="space-y-1 text-xs">
      {entries.map(([name, p]) => (
        <div key={name} className="flex flex-wrap items-center gap-1">
          <span className="text-slate-600">{platformLabel(name)}:</span>
          <Badge tone={p.status === "ok" ? "success" : p.status === "error" ? "danger" : "neutral"} title={p.status}>
            {COLLECT_STATUS_LABEL[p.status] ?? p.status}
          </Badge>
          {p.status === "ok" && (
            <span className="text-slate-500">
              {p.created ?? 0} yeni, {p.updated ?? 0} güncellendi
            </span>
          )}
          {p.message && <span className="text-slate-500">{p.message}</span>}
        </div>
      ))}
      {allDisabled && <div className="text-amber-800">Canlı toplama henüz kapalı; referansları elle ekleyin.</div>}
    </div>
  );
}

// ----------------------------------------------------------------- add reference (UC15, manual)

function AddReferenceCard({
  projectId,
  competitors,
  onAdded,
}: {
  projectId: number;
  competitors: Competitor[];
  onAdded: (r: Reference) => void;
}) {
  const toast = useToast();
  const [competitorId, setCompetitorId] = useState("");
  const [platform, setPlatform] = useState<RefPlatform>("meta_ad_library");
  const [contentType, setContentType] = useState("");
  const [postedAt, setPostedAt] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [ack, setAck] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [fileKey, setFileKey] = useState(0);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!competitorId) {
      setError("Bir rakip seçin.");
      return;
    }
    if (!ack) {
      setError("İç kullanım beyanını onaylayın.");
      return;
    }
    let posted: string | undefined;
    if (postedAt) {
      const d = new Date(postedAt);
      if (Number.isNaN(d.getTime())) {
        setError("Yayın tarihi geçerli değil.");
        return;
      }
      posted = d.toISOString();
    }
    setError(null);
    setProgress(0);
    try {
      const r = await refApi.createReference(
        projectId,
        {
          competitor_id: Number(competitorId),
          platform,
          content_type: contentType.trim() || undefined,
          posted_at: posted,
          source_url: sourceUrl.trim() || undefined,
          internal_use_ack: ack,
          file,
        },
        setProgress,
      );
      onAdded(r);
      setContentType("");
      setPostedAt("");
      setSourceUrl("");
      setAck(false);
      setFile(null);
      setFileKey((k) => k + 1);
    } catch (err) {
      toast.error("Referans eklenemedi", errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  return (
    <Card
      title="Rakip referansı ekle"
      icon="plus"
      description="Reklamı resmi kaynağından kendiniz indirip ekleyin; sistem veri kazımaz."
    >
      {competitors.length === 0 ? (
        <EmptyState icon="users" title="Önce bir rakip ekleyin" className="py-6" />
      ) : (
        <form onSubmit={submit} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Rakip" required>
              <Select value={competitorId} onChange={(e) => setCompetitorId(e.target.value)}>
                <option value="">Seçin…</option>
                {competitors.map((c) => (
                  <option key={c.competitor_id} value={c.competitor_id}>
                    {c.brand_name}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Platform" required>
              <Select value={platform} onChange={(e) => setPlatform(e.target.value as RefPlatform)}>
                {REF_PLATFORMS.map((p) => (
                  <option key={p} value={p}>
                    {platformLabel(p)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="İçerik türü" hint="Yüzdelik gruplarını belirler (örn. video, reels).">
              <Input value={contentType} onChange={(e) => setContentType(e.target.value)} placeholder="video" />
            </Field>
            <Field label="Yayın tarihi">
              <Input type="datetime-local" value={postedAt} onChange={(e) => setPostedAt(e.target.value)} />
            </Field>
            <Field
              label="Kaynak bağlantısı"
              className="sm:col-span-2"
              hint="Örn. Meta Ad Library snapshot bağlantısı. Medyayı buradan kendiniz indirin; sistem veri kazımaz."
            >
              <Input
                type="url"
                value={sourceUrl}
                onChange={(e) => setSourceUrl(e.target.value)}
                placeholder="https://www.facebook.com/ads/library/?id=…"
              />
            </Field>
            <Field
              label="Video (isteğe bağlı)"
              className="sm:col-span-2"
              hint="MP4, MOV, M4V, WEBM ya da MKV. Daha sonra da eklenebilir."
            >
              <Input
                key={fileKey}
                type="file"
                accept="video/*,.mkv"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                className="py-1.5"
              />
            </Field>
          </div>
          <Checkbox
            checked={ack}
            onChange={setAck}
            label={R9_ACK_TEXT}
            hint="Zorunludur. Rakip medyası hiçbir çıktıya girmez."
          />
          {error && <p className="text-sm text-rose-700">{error}</p>}
          {progress !== null && file && (
            <div className="space-y-1">
              <ProgressBar value={progress} />
              <div className="text-xs text-slate-500">%{Math.round(progress * 100)} yüklendi</div>
            </div>
          )}
          <Button type="submit" icon="plus" loading={progress !== null} disabled={!ack || !competitorId}>
            {progress !== null ? "Kaydediliyor…" : "Referans ekle"}
          </Button>
        </form>
      )}
    </Card>
  );
}

// ----------------------------------------------------------------- tools: metrics, score, winners, profiles

function FilePick({
  label,
  hint,
  buttonLabel,
  onRun,
}: {
  label: string;
  hint: string;
  buttonLabel: string;
  onRun: (file: File) => Promise<void>;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [key, setKey] = useState(0);
  const [busy, setBusy] = useState(false);
  return (
    <div className="space-y-2">
      <Field label={label} hint={hint}>
        <Input
          key={key}
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="py-1.5"
        />
      </Field>
      <Button
        size="sm"
        variant="secondary"
        icon="upload"
        loading={busy}
        disabled={!file}
        onClick={async () => {
          if (!file) return;
          setBusy(true);
          try {
            await onRun(file);
            setFile(null);
            setKey((k) => k + 1);
          } finally {
            setBusy(false);
          }
        }}
      >
        {buttonLabel}
      </Button>
    </div>
  );
}

function ToolsCard({
  projectId,
  scoring,
  onRecompute,
  onChanged,
}: {
  projectId: number;
  scoring: boolean;
  onRecompute: () => void;
  onChanged: () => void;
}) {
  const toast = useToast();
  const [own, setOwn] = useState<OwnMetricsResult | null>(null);
  const [suggest, setSuggest] = useState<ProfileSuggestResult | null>(null);
  const [suggesting, setSuggesting] = useState(false);

  async function wrap(title: string, fn: () => Promise<void>) {
    try {
      await fn();
    } catch (err) {
      toast.error(title, errorMessage(err));
    }
  }

  return (
    <Card
      title="Metrikler, başarı puanı ve profiller"
      icon="chart"
      description="Puanlar deterministik kodla hesaplanır; model çağrısı yapılmaz."
    >
      <div className="space-y-6">
        <div title="T3.5">
          <h3 className="text-sm font-semibold text-slate-900">Başarı puanı</h3>
          <p className="mb-2 mt-0.5 text-xs text-slate-500">
            Her rakip referansının son metriklerinden yüzdelik tabanlı başarı puanını yeniden hesaplar. Tüm projelerdeki
            rakip referanslarını kapsar.
          </p>
          <Button size="sm" icon="refresh" loading={scoring} onClick={onRecompute}>
            Başarı puanlarını yeniden hesapla
          </Button>
        </div>

        <FilePick
          label="Metrik CSV'si içe aktar"
          hint="Sütunlar: reference_id, signal, value, timestamp (ISO 8601; boş = şimdi)."
          buttonLabel="Metrikleri içe aktar"
          onRun={(file) =>
            wrap("Metrikler içe aktarılamadı", async () => {
              const r = await refApi.importMetricsCsv(projectId, file);
              toast.success(
                `${r.imported} metrik satırı içe aktarıldı`,
                "Uygulamak için başarı puanlarını yeniden hesaplayın.",
              );
            })
          }
        />

        <FilePick
          label="Kendi metriklerinizi içe aktarın (CSV)"
          hint="Sütunlar: post_id, platform, account, format, type (organic|ad), goal (reklamlar), posted_at, impressions, interactions, plays_3s, clicks, conversions; isteğe bağlı content_type ve media_file (data/inbox içindeki yol)."
          buttonLabel="Kendi metriklerimi içe aktar"
          onRun={(file) =>
            wrap("Kendi metrikleriniz içe aktarılamadı", async () => {
              const r = await refApi.importOwnMetrics(projectId, file);
              setOwn(r);
              toast.success(`${r.posts} gönderi okundu`, `${r.winners} kazanan referans oluşturuldu.`);
              onChanged();
            })
          }
        />

        <div>
          <h3 className="text-sm font-semibold text-slate-900">Profil öner</h3>
          <p className="mb-2 mt-0.5 text-xs text-slate-500">
            Bu projenin kategorisindeki analiz edilmiş başarılı referansları ve kendi kazananlarınızı aday profillerde
            gruplar. Bir profil yalnızca onaylandıktan sonra kullanılır.
          </p>
          <Button
            size="sm"
            variant="secondary"
            icon="sparkles"
            loading={suggesting}
            onClick={() =>
              void wrap("Profil önerilemedi", async () => {
                setSuggesting(true);
                try {
                  setSuggest(await refApi.suggestProfiles(projectId));
                } finally {
                  setSuggesting(false);
                }
              })
            }
          >
            Profil öner
          </Button>
        </div>

        {suggest && (
          <div className="rounded-lg bg-slate-50 p-3 text-sm ring-1 ring-inset ring-slate-200">
            <div className="mb-2 text-xs text-slate-500">
              Kategori #{suggest.category_id} · profil başına en az {suggest.min_references} referans
            </div>
            {suggest.candidates.length === 0 ? (
              <p className="text-slate-500">Aday profil yok: henüz yeterli sayıda analiz edilmiş başarılı referans bulunmuyor.</p>
            ) : (
              <ul className="space-y-1.5">
                {suggest.candidates.map((p) => (
                  <li key={p.profile_id} className="flex flex-wrap items-center gap-2">
                    <Link href={`/profiles/${p.profile_id}`} className="font-medium text-indigo-700 hover:underline">
                      {p.name ?? `Profil #${p.profile_id}`}
                    </Link>
                    <ApprovalBadge status={p.approval_status} />
                    <RoleSequence roles={p.role_sequence} />
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>

      {own && <OwnMetricsTable result={own} />}
    </Card>
  );
}

const POST_TYPE_LABEL: Record<string, string> = { organic: "Organik", ad: "Reklam" };

function OwnMetricsTable({ result }: { result: OwnMetricsResult }) {
  return (
    <div className="mt-6 border-t border-slate-100 pt-5">
      <h3 className="text-sm font-semibold text-slate-900">Kendi metrikleriniz: sonuç</h3>
      <ul className="mb-2 mt-1 list-disc space-y-0.5 pl-5 text-xs text-slate-600">
        <li>
          <strong>Organik</strong>: etkileşim oranı (etkileşim / gösterim), aynı hesap ve formatta son 30 gündeki en iyi
          %10 içinde.
        </li>
        <li>
          <strong>Reklam</strong>: en az 5.000 gösterimden sonra hesabın en iyi %10&apos;u; hook oranı (3 sn izlenme /
          gösterim, bilinirlik) ya da dönüşüm oranı (dönüşüm hedefi).
        </li>
      </ul>
      <p className="mb-3 text-xs text-slate-500">
        Ham dosya: <code className="rounded bg-slate-100 px-1">{result.raw_file}</code>
        {result.reference_ids.length > 0 && (
          <>
            {" "}
            · kazanan referanslar:{" "}
            {result.reference_ids.map((id, i) => (
              <span key={id}>
                {i > 0 && ", "}
                <Link href={`/references/${id}`} className="text-indigo-700 hover:underline">
                  #{id}
                </Link>
              </span>
            ))}
          </>
        )}
      </p>
      <Disclosure title={`Satır satır sonuç (${result.rows.length})`} defaultOpen className="shadow-none">
        {result.rows.length === 0 ? (
          <EmptyState icon="list" title="Satır yok" className="py-6" />
        ) : (
          <Table className="shadow-none">
            <thead>
              <tr>
                <Th>Gönderi</Th>
                <Th>Tür</Th>
                <Th>Metrik</Th>
                <Th className="text-right">Değer</Th>
                <Th>Grup</Th>
                <Th>Uygun</Th>
                <Th>Kazanan</Th>
                <Th>Gerekçe</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {result.rows.map((row, i) => (
                <tr key={`${row.post_id}-${i}`} className={row.is_winner ? "bg-emerald-50/60" : undefined}>
                  <Td className="font-mono text-xs">{row.post_id}</Td>
                  <Td className="text-xs">{POST_TYPE_LABEL[row.type] ?? row.type}</Td>
                  <Td className="text-xs">{humanize(row.metric)}</Td>
                  <Td className="text-right tabular-nums">{fmtNum(row.value, 4)}</Td>
                  <Td className="text-xs">{show(row.group)}</Td>
                  <Td className="text-xs">{yesNo(row.eligible)}</Td>
                  <Td>{row.is_winner ? <Badge tone="success">Kazanan</Badge> : "–"}</Td>
                  <Td className="text-xs text-slate-600">{row.reason}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Disclosure>
    </div>
  );
}
