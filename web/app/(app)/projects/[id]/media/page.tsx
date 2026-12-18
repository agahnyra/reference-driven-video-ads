"use client";

// UC02 Upload media + UC03 Approve usage rights (DFD 2.0, store D2). Rights must be confirmed before analysis (R9).

import Link from "next/link";
import { useParams } from "next/navigation";
import { useRef, useState, type DragEvent, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { fmtSec } from "@/components/media";
import {
  CostLine,
  FileCheckNotes,
  LimitsHint,
  StageProgressInline,
  canResume,
  isHeld,
  progressOf,
  useFileCheck,
  useUploadLimits,
} from "@/components/mediaQuality";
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
  StatusPill,
  Table,
  Td,
  Th,
  cx,
} from "@/components/ui";
import { MEDIA_TYPES, errorMessage, mediaApi, type Media, type MediaType } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { MEDIA_TYPE_LABEL, label } from "@/lib/labels";
import { timeAgo, usePoll } from "@/lib/useLoad";
import { useProjectScope } from "@/lib/workspace";

const RIGHTS_TEXT =
  "Bu dosyadaki kişiler, görüntüler ve ses için kullanım haklarına sahip olduğumuzu onaylıyorum (KVKK, 6698 sayılı Kanun).";

/** A media row is still moving through the pipeline (worth polling). */
function isActive(m: Media): boolean {
  return (
    m.processing_status === "processing" || (m.processing_status === "uploaded" && m.rights_cleared && !isHeld(m))
  );
}

type Confirm = { kind: "rights" | "delete"; media: Media } | null;

export default function ProjectMediaPage() {
  const params = useParams<{ id: string }>();
  const projectId = Number(params.id);
  const { canEdit } = useAuth();
  const toast = useToast();
  const project = useProjectScope(projectId);

  const media = usePoll<Media[]>(() => mediaApi.list(projectId), [projectId], (ms) => ms.some(isActive));
  const [busyId, setBusyId] = useState<number | null>(null);
  const [confirm, setConfirm] = useState<Confirm>(null);

  const list = media.data ?? [];
  const replaceRow = (m: Media) => media.setData(list.map((x) => (x.media_id === m.media_id ? m : x)));

  async function run(id: number, fn: () => Promise<void>) {
    setBusyId(id);
    try {
      await fn();
    } catch (err) {
      toast.error("İşlem başarısız", errorMessage(err));
    } finally {
      setBusyId(null);
    }
  }

  const approve = (m: Media) =>
    run(m.media_id, async () => {
      replaceRow(await mediaApi.setRights(m.media_id, true));
      toast.success("Kullanım hakkı onaylandı", "Dosya analiz sırasına alındı.");
    });

  const resume = (m: Media) =>
    run(m.media_id, async () => {
      replaceRow(await mediaApi.resume(m.media_id));
      toast.info("Analiz kaldığı yerden sürüyor", "Biten parçalar tekrarlanmaz.");
    });

  const reanalyze = (m: Media) =>
    run(m.media_id, async () => {
      replaceRow(await mediaApi.analyze(m.media_id));
      toast.info("Yeniden analiz sırasına alındı");
    });

  const remove = (m: Media) =>
    run(m.media_id, async () => {
      await mediaApi.remove(m.media_id);
      media.setData(list.filter((x) => x.media_id !== m.media_id));
      toast.success("Medya silindi");
    });

  const added = (m: Media) => {
    media.setData([...list, m]);
    if (m.rights_cleared) toast.success("Medya eklendi", `"${m.original_filename}" analiz sırasına alındı.`);
    else toast.info("Medya saklandı", "Kullanım hakkı onaylanana kadar analiz edilmez.");
  };

  const ready = list.filter((m) => m.processing_status === "ready" && m.rights_cleared).length;
  const pending = list.filter((m) => !m.rights_cleared).length;
  const processing = list.filter(isActive).length;
  const clips = list.reduce((n, m) => n + m.clip_count, 0);

  return (
    <div>
      <PageHeader
        breadcrumbs={[
          { label: "Projeler", href: "/projects" },
          { label: project?.name ?? `Proje #${projectId}`, href: `/projects/${projectId}` },
          { label: "Medya" },
        ]}
        title="Medya"
        subtitle="Ürün görüntülerini yükleyin. Kullanım hakkı onaylanan her dosya sahnelere bölünür, klipler çıkarılır ve analiz edilir."
        actions={
          clips > 0 && (
            <LinkButton href={`/projects/${projectId}/library`} variant="secondary" iconRight="arrowRight">
              Klip kütüphanesi ({clips})
            </LinkButton>
          )
        }
      />

      {canEdit ? (
        <div className="mb-6">
          <UploadPanel projectId={projectId} onAdded={added} />
        </div>
      ) : (
        <Callout tone="neutral" className="mb-6">
          Salt okunur: rolünüz medya yükleyemez veya değiştiremez.
        </Callout>
      )}

      {pending > 0 && canEdit && (
        <Callout tone="warning" className="mb-4" title={`${pending} dosya kullanım hakkı onayı bekliyor`}>
          Hakları onaylanmayan dosyalar saklanır ama analiz edilmez ve planlarda kullanılmaz.
        </Callout>
      )}

      <Card
        title="Proje medyası"
        description={
          list.length
            ? `${list.length} dosya · ${ready} kullanılabilir${processing ? ` · ${processing} işleniyor` : ""} · ${clips} klip`
            : undefined
        }
        bodyClassName="p-0"
      >
        <ErrorBox message={media.error} onRetry={() => void media.reload()} />
        {media.pollError && (
          <p className="px-5 pt-3 text-xs text-amber-700">Durum yenilenemedi, yeniden deneniyor…</p>
        )}
        {media.loading && !media.data ? (
          <div className="px-5">
            <Loading />
          </div>
        ) : list.length === 0 ? (
          <EmptyState icon="film" title="Henüz medya yok" description="Yukarıdan video ya da fotoğraf yükleyin." />
        ) : (
          <Table className="rounded-none shadow-none ring-0">
            <thead>
              <tr>
                <Th>Dosya</Th>
                <Th>Tür</Th>
                <Th className="text-right">Süre</Th>
                <Th>Çözünürlük</Th>
                <Th>Kullanım hakkı</Th>
                <Th>Analiz</Th>
                <Th className="text-right">Sahne / klip</Th>
                <Th>Eklendi</Th>
                {canEdit && <Th className="text-right">İşlemler</Th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((m) => (
                <tr key={m.media_id} className="hover:bg-slate-50/60">
                  <Td className="max-w-xs">
                    <div className="flex items-center gap-2">
                      <Icon
                        name={m.type === "video" ? "film" : "image"}
                        className="h-4 w-4 shrink-0 text-slate-400"
                      />
                      <Link
                        href={`/projects/${projectId}/media/${m.media_id}`}
                        className="break-all font-medium text-slate-900 hover:text-indigo-700 hover:underline"
                      >
                        {m.original_filename ?? "–"}
                      </Link>
                    </div>
                    {m.processing_error && (
                      <div className={cx("mt-1 whitespace-pre-wrap text-xs", isHeld(m) ? "text-amber-700" : "text-rose-700")}>
                        {m.processing_error}
                      </div>
                    )}
                  </Td>
                  <Td className="text-xs">{label(MEDIA_TYPE_LABEL, m.type)}</Td>
                  <Td className="text-right tabular-nums">{m.duration_sec ? `${fmtSec(m.duration_sec, 1)} sn` : "–"}</Td>
                  <Td className="whitespace-nowrap text-xs">
                    {m.resolution ?? "–"}
                    {m.frame_rate ? <span className="text-slate-500"> · {fmtSec(m.frame_rate, 0)} fps</span> : null}
                  </Td>
                  <Td>
                    {m.rights_cleared ? (
                      <Badge tone="success">
                        <Icon name="shield" className="h-3 w-3" /> Onaylı
                      </Badge>
                    ) : (
                      <Badge tone="warning">Onay bekliyor</Badge>
                    )}
                  </Td>
                  <Td>
                    {m.processing_status === "uploaded" && !m.rights_cleared ? (
                      <span className="text-xs text-slate-500">Hak onayından sonra</span>
                    ) : (
                      <>
                        <StatusPill status={m.processing_status} />
                        {m.processing_status === "processing" && <StageProgressInline progress={progressOf(m)} />}
                        {m.cost && (
                          <div>
                            <CostLine cost={m.cost} />
                          </div>
                        )}
                      </>
                    )}
                  </Td>
                  <Td className="text-right tabular-nums">
                    {m.shot_count} / {m.clip_count}
                  </Td>
                  <Td className="whitespace-nowrap text-xs text-slate-500">{timeAgo(m.created_at)}</Td>
                  {canEdit && (
                    <Td>
                      <div className="flex justify-end gap-1">
                        {!m.rights_cleared && (
                          <Button
                            size="xs"
                            icon="shield"
                            loading={busyId === m.media_id}
                            onClick={() => setConfirm({ kind: "rights", media: m })}
                          >
                            Hakkı onayla
                          </Button>
                        )}
                        {canResume(m) && (
                          <Button
                            size="xs"
                            icon="play"
                            title="Yarıda kalan analizi kaldığı yerden sürdür"
                            loading={busyId === m.media_id}
                            onClick={() => void resume(m)}
                          >
                            Sürdür
                          </Button>
                        )}
                        {m.rights_cleared && m.processing_status !== "processing" && (
                          <Button
                            size="xs"
                            variant="ghost"
                            icon="refresh"
                            title="Yeniden analiz et"
                            disabled={busyId === m.media_id}
                            onClick={() => void reanalyze(m)}
                          >
                            Analiz
                          </Button>
                        )}
                        <Button
                          size="xs"
                          variant="ghost"
                          icon="trash"
                          title="Sil"
                          aria-label="Sil"
                          className="text-rose-600 hover:bg-rose-50 hover:text-rose-700"
                          disabled={busyId === m.media_id}
                          onClick={() => setConfirm({ kind: "delete", media: m })}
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
        title={confirm?.kind === "rights" ? "Kullanım hakkını onayla" : "Medyayı sil"}
        description={confirm?.media.original_filename ?? undefined}
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirm(null)}>
              Vazgeç
            </Button>
            {confirm?.kind === "rights" ? (
              <Button
                icon="shield"
                onClick={() => {
                  const m = confirm.media;
                  setConfirm(null);
                  void approve(m);
                }}
              >
                Onayla ve analiz et
              </Button>
            ) : (
              <Button
                variant="danger"
                icon="trash"
                onClick={() => {
                  const m = confirm!.media;
                  setConfirm(null);
                  void remove(m);
                }}
              >
                Kalıcı olarak sil
              </Button>
            )}
          </>
        }
      >
        {confirm?.kind === "rights" ? (
          <p className="text-sm text-slate-700">{RIGHTS_TEXT}</p>
        ) : (
          <Callout tone="danger">
            Dosyanın sahneleri, klipleri ve puanları da silinir. Bu işlem geri alınamaz.
          </Callout>
        )}
      </Dialog>
    </div>
  );
}

function RightsCheckbox({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <Checkbox
      checked={checked}
      onChange={onChange}
      label={RIGHTS_TEXT}
      hint="Analizden önce zorunludur. Onaysız dosya saklanır ama analiz edilmez; onayı daha sonra tablodan verebilirsiniz."
    />
  );
}

function TypePicker({ value, onChange }: { value: MediaType; onChange: (t: MediaType) => void }) {
  return (
    <Segmented
      value={value}
      onChange={onChange}
      options={MEDIA_TYPES.map((t) => ({ value: t, label: MEDIA_TYPE_LABEL[t] ?? t }))}
    />
  );
}

function UploadPanel({ projectId, onAdded }: { projectId: number; onAdded: (m: Media) => void }) {
  const toast = useToast();
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [type, setType] = useState<MediaType>("video");
  const [rights, setRights] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [drag, setDrag] = useState(false);
  const limits = useUploadLimits();
  const check = useFileCheck(file, type === "video", limits);
  const blocked = !!check && check.blockers.length > 0;

  const accept = type === "video" ? "video/*,.mkv,.avi" : "image/jpeg,image/png,image/webp";

  function pick(f: File | null) {
    setFile(f);
    if (f && f.type.startsWith("image/") && type === "video") setType("photo");
    if (f && f.type.startsWith("video/")) setType("video");
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDrag(false);
    pick(e.dataTransfer.files?.[0] ?? null);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file || blocked) return;
    setProgress(0);
    try {
      const m = await mediaApi.upload(projectId, file, type, rights, setProgress);
      onAdded(m);
      setFile(null);
      setRights(false);
      if (inputRef.current) inputRef.current.value = "";
    } catch (err) {
      toast.error("Yükleme başarısız", errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  return (
    <Card title="Medya yükle" icon="upload" description="Video, fotoğraf ya da logo. Büyük dosyalar için sunucu klasöründen içe aktarmayı kullanın.">
      <form onSubmit={submit} className="grid gap-5 lg:grid-cols-[1fr_360px]">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={cx(
            "flex min-h-[150px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition",
            drag ? "border-indigo-400 bg-indigo-50" : "border-slate-300 bg-slate-50/60 hover:border-slate-400",
          )}
        >
          <input
            ref={inputRef}
            type="file"
            accept={accept}
            className="hidden"
            onChange={(e) => pick(e.target.files?.[0] ?? null)}
          />
          <span className="mb-2 flex h-10 w-10 items-center justify-center rounded-full bg-white text-indigo-600 shadow-sm ring-1 ring-slate-200">
            <Icon name="upload" className="h-5 w-5" />
          </span>
          {file ? (
            <>
              <div className="break-all text-sm font-medium text-slate-900">{file.name}</div>
              <div className="mt-0.5 text-xs text-slate-500">
                {(file.size / 1024 / 1024).toFixed(1)} MB
                {check?.duration != null && ` · ${fmtSec(check.duration, 1)} sn`}
                {check?.checking && " · süre okunuyor…"} · değiştirmek için tıklayın
              </div>
            </>
          ) : (
            <>
              <div className="text-sm font-medium text-slate-900">Dosyayı sürükleyin ya da seçmek için tıklayın</div>
              <div className="mt-0.5 text-xs text-slate-500">MP4, MOV, MKV · JPG, PNG, WEBP</div>
              {limits && (
                <div className="mt-0.5 text-xs text-slate-500">
                  <LimitsHint limits={limits} isVideo /> · <LimitsHint limits={limits} isVideo={false} />
                </div>
              )}
            </>
          )}
        </div>
        <div className="space-y-4">
          <div>
            <div className="mb-1.5 text-sm font-medium text-slate-700">Tür</div>
            <TypePicker value={type} onChange={setType} />
          </div>
          <RightsCheckbox checked={rights} onChange={setRights} />
          <FileCheckNotes check={check} />
          {progress !== null && (
            <div className="space-y-1">
              <ProgressBar value={progress} />
              <div className="text-xs text-slate-500">%{Math.round(progress * 100)} yüklendi</div>
            </div>
          )}
          <Button type="submit" className="w-full" icon="upload" loading={progress !== null} disabled={!file || blocked || !!check?.checking}>
            {progress !== null ? "Yükleniyor…" : "Yükle"}
          </Button>
        </div>
      </form>
      <Disclosure title="Büyük dosyalar: sunucu klasöründen içe aktar" className="mt-5 shadow-none">
        <ImportForm projectId={projectId} onAdded={onAdded} />
      </Disclosure>
    </Card>
  );
}

function ImportForm({ projectId, onAdded }: { projectId: number; onAdded: (m: Media) => void }) {
  const toast = useToast();
  const [path, setPath] = useState("");
  const [type, setType] = useState<MediaType>("video");
  const [rights, setRights] = useState(false);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      const m = await mediaApi.importFromInbox(projectId, { inbox_path: path.trim(), type, rights_cleared: rights });
      onAdded(m);
      setPath("");
      setRights(false);
    } catch (err) {
      toast.error("İçe aktarma başarısız", errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <p className="text-xs text-slate-500">
        Dosyayı sunucudaki <code className="rounded bg-slate-100 px-1">data/inbox</code> klasörüne kopyalayın ve bu
        klasöre göre yolunu girin (örn. <code className="rounded bg-slate-100 px-1">footage/demo.mp4</code>).
      </p>
      <div className="grid gap-4 sm:grid-cols-[1fr_auto]">
        <Field label="data/inbox içindeki yol" required>
          <Input value={path} onChange={(e) => setPath(e.target.value)} placeholder="footage/demo.mp4" required />
        </Field>
        <div>
          <div className="mb-1.5 text-sm font-medium text-slate-700">Tür</div>
          <TypePicker value={type} onChange={setType} />
        </div>
      </div>
      <RightsCheckbox checked={rights} onChange={setRights} />
      <Button type="submit" variant="secondary" icon="download" loading={busy} disabled={!path.trim()}>
        İçe aktar
      </Button>
    </form>
  );
}
