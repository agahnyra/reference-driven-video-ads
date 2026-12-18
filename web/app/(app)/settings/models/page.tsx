"use client";

// AI model selection per task. Defaults come from config/settings/llm.json; the user's choice
// is stored as a global (admin) or project (editor) override. The model id actually used is still recorded on every
// record (report §3.7, R8). Contract: backend/app/api/ai_routes.py. Key values are never shown, only set / empty.

import { useEffect, useMemo, useState } from "react";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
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
  cx,
} from "@/components/ui";
import { aiApi, refLabel, type AiTask, type AiTaskList, type ModelRef, type ProviderHealth, type SelectionHistoryEntry } from "@/lib/aiApi";
import { api, errorMessage, type Project } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, useLoad } from "@/lib/useLoad";

const SOURCE_META: Record<string, { label: string; tone: "neutral" | "info" | "accent" }> = {
  default: { label: "Varsayılan (llm.json)", tone: "neutral" },
  global: { label: "Genel seçim", tone: "info" },
  project: { label: "Proje seçimi", tone: "accent" },
};
const NEED_LABEL: Record<string, string> = { text: "metin", image: "görsel", video: "video", audio: "ses" };

export default function ModelSelectionPage() {
  const { isAdmin, canEdit } = useAuth();
  const projects = useLoad<Project[]>(() => api.listProjects(), []);
  const [scope, setScope] = useState<string>("");
  const projectId = scope ? Number(scope) : null;

  useEffect(() => {
    // Non-admins can only set project choices: start on the first project.
    if (!isAdmin && !scope && projects.data?.length) setScope(String(projects.data[0].project_id));
  }, [isAdmin, scope, projects.data]);

  const tasks = useLoad<AiTaskList>(() => aiApi.tasks(projectId), [projectId]);
  const history = useLoad<SelectionHistoryEntry[]>(() => aiApi.history(projectId, 20), [projectId]);
  const scopeEditable = projectId === null ? isAdmin : canEdit;

  function onTaskSaved(updated: AiTask) {
    const d = tasks.data;
    if (d) tasks.setData({ ...d, tasks: d.tasks.map((t) => (t.task === updated.task ? updated : t)) });
    void history.reload();
  }

  return (
    <div>
      <PageHeader
        breadcrumbs={[{ label: "Yönetim" }, { label: "AI modelleri" }]}
        title="AI modelleri"
        subtitle="Her yapay zekâ görevi için kullanılacak sağlayıcı ve model. Seçim yalnızca kimin gözlem yapacağını değiştirir; puanlama her zaman deterministik koddur."
        meta={
          tasks.data && (
            <span className="text-xs text-slate-500">
              llm.json sürümü {tasks.data.settings_version} · seçim revizyonu {tasks.data.revision}
            </span>
          )
        }
      />

      <div className="mb-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
        <Card title="Kapsam" icon="target" description="Proje seçimi genel seçimi, genel seçim de llm.json varsayılanını geçersiz kılar.">
          <div className="flex flex-wrap items-end gap-4">
            <Field label="Seçimin geçerli olacağı yer" className="min-w-[260px]">
              <Select value={scope} onChange={(e) => setScope(e.target.value)}>
                {isAdmin && <option value="">Genel (tüm projeler)</option>}
                {(projects.data ?? []).map((p) => (
                  <option key={p.project_id} value={p.project_id}>
                    Proje: {p.name}
                  </option>
                ))}
              </Select>
            </Field>
            {!scopeEditable && (
              <Callout tone="neutral" className="flex-1">
                {projectId === null ? "Genel seçimi yalnızca yönetici değiştirebilir." : "Bu rolde seçimleri yalnızca görüntüleyebilirsiniz."}
              </Callout>
            )}
          </div>
          <p className="mt-3 text-xs text-slate-500">
            Kullanılan model kimliği her kayıtta saklanır (R8). Değerlendirme çalışması sırasında model değiştirmek sonuçların karşılaştırılabilirliğini bozar (rapor §3.7).
          </p>
        </Card>
        <ProviderHealthCard />
      </div>

      <ErrorBox message={tasks.error} onRetry={() => void tasks.reload()} />
      {tasks.loading && !tasks.data ? (
        <Loading />
      ) : tasks.data && tasks.data.tasks.length === 0 ? (
        <EmptyState icon="cpu" title="Görev yok" description="llm.json içinde tanımlı yapay zekâ görevi bulunamadı." />
      ) : (
        <div className="space-y-4">
          {(tasks.data?.tasks ?? []).map((t) => (
            <TaskCard
              key={`${t.task}:${projectId ?? "global"}`}
              task={t}
              projectId={projectId}
              editable={scopeEditable}
              providers={tasks.data?.providers ?? {}}
              onSaved={onTaskSaved}
            />
          ))}
        </div>
      )}

      <Card title="Seçim geçmişi" icon="clock" className="mt-6" description="Her değişiklik eski ve yeni değeriyle kaydedilir.">
        <ErrorBox message={history.error} />
        {history.data && history.data.length === 0 ? (
          <p className="text-sm text-slate-500">Bu kapsamda henüz değişiklik yok.</p>
        ) : (
          <Table>
            <thead>
              <tr>
                <Th>Zaman</Th>
                <Th>Görev</Th>
                <Th>Kapsam</Th>
                <Th>Yeni seçim</Th>
                <Th>Kullanıcı</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(history.data ?? []).map((h) => (
                <tr key={h.revision}>
                  <Td className="whitespace-nowrap text-xs text-slate-500">{formatDate(new Date(h.ts * 1000).toISOString())}</Td>
                  <Td className="font-mono text-xs">{h.task}</Td>
                  <Td>{h.scope === "global" ? "Genel" : h.scope.replace("project:", "Proje #")}</Td>
                  <Td className="text-xs">{h.new ? describeOverride(h.new) : <span className="text-slate-500">Sıfırlandı (varsayılana dönüldü)</span>}</Td>
                  <Td className="text-xs text-slate-500">{h.user_id ? `#${h.user_id}` : "–"}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </div>
  );
}

function describeOverride(o: { mode?: string; chain?: ModelRef[]; ensemble?: { members?: ModelRef[]; tiebreak?: ModelRef | null } }) {
  const parts: string[] = [];
  if (o.mode) parts.push(o.mode === "ensemble" ? "Topluluk" : "Tek model");
  if (o.chain) parts.push(`Sıra: ${o.chain.map((c) => c.model ?? c.provider).join(" → ")}`);
  if (o.ensemble?.members) parts.push(`Üyeler: ${o.ensemble.members.map((c) => c.model ?? c.provider).join(", ")}`);
  if (o.ensemble?.tiebreak) parts.push(`Hakem: ${o.ensemble.tiebreak.model ?? o.ensemble.tiebreak.provider}`);
  return parts.join(" · ");
}

function ProviderHealthCard() {
  const [live, setLive] = useState(false);
  const health = useLoad<{ providers: ProviderHealth[] }>(() => aiApi.health(live), [live]);
  return (
    <Card
      title="Sağlayıcılar"
      icon="shield"
      description="Anahtar değerleri gösterilmez; yalnızca tanımlı olup olmadığı."
      actions={
        <Button
          size="xs"
          variant="secondary"
          icon="refresh"
          loading={health.loading && live}
          onClick={() => (live ? void health.reload() : setLive(true))}
        >
          Canlı kontrol
        </Button>
      }
    >
      <ErrorBox message={health.error} />
      {!health.data ? (
        <Loading />
      ) : (
        <ul className="divide-y divide-slate-100">
          {health.data.providers.map((p) => (
            <li key={p.provider} className="flex items-start justify-between gap-3 py-2.5">
              <div className="min-w-0">
                <div className="text-sm font-medium text-slate-800">{p.provider}</div>
                <div className="truncate text-xs text-slate-500">
                  {p.key === "empty" ? `Anahtar boş (${p.key_env ?? "env"}); görevler bu sağlayıcıyı atlar.` : p.detail || `${p.tasks.length} görevde kullanılabilir`}
                </div>
              </div>
              <div className="flex shrink-0 flex-col items-end gap-1">
                <Badge tone={p.key === "set" ? "success" : "warning"}>{p.key === "set" ? "Anahtar var" : "Anahtar yok"}</Badge>
                {p.reachable !== null && (
                  <Badge tone={p.reachable && p.key_valid !== false ? "success" : "danger"}>
                    {p.reachable ? (p.key_valid === false ? "Anahtar geçersiz" : "Erişilebilir") : "Erişilemiyor"}
                    {p.latency_ms !== undefined && ` · ${p.latency_ms} ms`}
                  </Badge>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

type Draft = { mode: "single" | "ensemble"; chain: ModelRef[]; members: ModelRef[]; tiebreak: ModelRef | null };

function draftOf(t: AiTask): Draft {
  return {
    mode: t.effective.mode === "ensemble" ? "ensemble" : "single",
    chain: t.effective.chain.map((c) => ({ ...c })),
    members: (t.effective.ensemble?.members ?? []).map((c) => ({ ...c })),
    tiebreak: t.effective.ensemble?.tiebreak ?? null,
  };
}

function TaskCard({
  task,
  projectId,
  editable,
  providers,
  onSaved,
}: {
  task: AiTask;
  projectId: number | null;
  editable: boolean;
  providers: Record<string, string>;
  onSaved: (t: AiTask) => void;
}) {
  const toast = useToast();
  const [draft, setDraft] = useState<Draft>(() => draftOf(task));
  const [busy, setBusy] = useState<"save" | "reset" | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setDraft(draftOf(task)), [task]);

  const initial = useMemo(() => JSON.stringify(draftOf(task)), [task]);
  const dirty = JSON.stringify(draft) !== initial;
  const ownOverride = projectId === null ? task.global_override : task.project_override;
  const source = SOURCE_META[task.effective.selection_source] ?? { label: task.effective.selection_source, tone: "neutral" as const };
  const providerNames = Object.keys(task.allowed);

  async function save() {
    setBusy("save");
    setError(null);
    try {
      const body =
        draft.mode === "ensemble"
          ? { project_id: projectId, mode: draft.mode, chain: draft.chain, ensemble: { members: draft.members, tiebreak: draft.tiebreak } }
          : { project_id: projectId, mode: draft.mode, chain: draft.chain };
      const out = await aiApi.putSelection(task.task, body);
      onSaved(out);
      toast.success("Model seçimi kaydedildi", task.label);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  async function reset() {
    setBusy("reset");
    setError(null);
    try {
      const out = await aiApi.clearSelection(task.task, projectId);
      onSaved(out);
      toast.info("Seçim kaldırıldı", "Bir alt katmandaki seçim (genel ya da varsayılan) geçerli.");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  const freeProviders = providerNames.filter((p) => !draft.chain.some((c) => c.provider === p));

  return (
    <Card
      title={task.label}
      icon="cpu"
      description={
        <span className="flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-xs text-slate-400">{task.task}</span>
          {task.needs.map((n) => (
            <Badge key={n}>{NEED_LABEL[n] ?? n}</Badge>
          ))}
        </span>
      }
      actions={<Badge tone={source.tone}>{source.label}</Badge>}
    >
      {task.effective.unavailable.length > 0 && (
        <Callout tone="warning" className="mb-4">
          Anahtarı boş olduğu için atlanacak sağlayıcı: {task.effective.unavailable.join(", ")}.
        </Callout>
      )}

      <fieldset disabled={!editable || busy !== null} className="space-y-4">
        {task.ensemble_capable && (
          <div className="flex flex-wrap items-center gap-3">
            <Segmented
              size="sm"
              value={draft.mode}
              onChange={(m) => setDraft((d) => ({ ...d, mode: m }))}
              options={[
                { value: "single", label: "Tek model (yedekli sıra)" },
                { value: "ensemble", label: "Topluluk (çoğunluk oyu)" },
              ]}
              disabled={!editable}
            />
            <span className="text-xs text-slate-500">Topluluk yalnızca sabit seçenekli gösterge soruları için sunulur.</span>
          </div>
        )}

        {draft.mode === "single" ? (
          <div>
            <div className="mb-2 text-sm font-medium text-slate-700">Sıra: ilk çalışan model kullanılır, hata olursa sıradakine geçilir.</div>
            <ol className="space-y-2">
              {draft.chain.map((ref, i) => (
                <li key={`${ref.provider}-${i}`} className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 ring-1 ring-slate-200">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-white text-xs font-semibold text-slate-600 ring-1 ring-slate-300">
                    {i + 1}
                  </span>
                  <span className={cx("w-24 text-sm font-medium", providers[ref.provider] === "empty" ? "text-amber-700" : "text-slate-800")}>
                    {ref.provider}
                  </span>
                  <ModelSelect task={task} value={ref} onChange={(m) => setDraft((d) => ({ ...d, chain: d.chain.map((c, j) => (j === i ? { ...c, model: m } : c)) }))} />
                  <div className="ml-auto flex gap-1">
                    <Button size="xs" variant="ghost" icon="arrowLeft" className="rotate-90" title="Yukarı" disabled={i === 0} onClick={() => setDraft((d) => ({ ...d, chain: move(d.chain, i, -1) }))}>
                      <span className="sr-only">Yukarı</span>
                    </Button>
                    <Button size="xs" variant="ghost" icon="arrowRight" className="rotate-90" title="Aşağı" disabled={i === draft.chain.length - 1} onClick={() => setDraft((d) => ({ ...d, chain: move(d.chain, i, 1) }))}>
                      <span className="sr-only">Aşağı</span>
                    </Button>
                    <Button size="xs" variant="ghost" icon="x" title="Kaldır" disabled={draft.chain.length <= 1} onClick={() => setDraft((d) => ({ ...d, chain: d.chain.filter((_, j) => j !== i) }))}>
                      <span className="sr-only">Kaldır</span>
                    </Button>
                  </div>
                </li>
              ))}
            </ol>
            {editable && freeProviders.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-2">
                {freeProviders.map((p) => (
                  <Button key={p} size="xs" variant="secondary" icon="plus" onClick={() => setDraft((d) => ({ ...d, chain: [...d.chain, { provider: p, model: task.allowed[p]?.[0]?.model }] }))}>
                    {p} ekle
                  </Button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <div className="mb-2 text-sm font-medium text-slate-700">Üyeler (en az iki farklı sağlayıcı)</div>
              <div className="space-y-2">
                {providerNames.map((p) => {
                  const member = draft.members.find((m) => m.provider === p);
                  return (
                    <div key={p} className="flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 ring-1 ring-slate-200">
                      <label className="flex w-28 items-center gap-2 text-sm font-medium text-slate-800">
                        <input
                          type="checkbox"
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                          checked={!!member}
                          onChange={(e) =>
                            setDraft((d) => ({
                              ...d,
                              members: e.target.checked ? [...d.members, { provider: p, model: task.allowed[p]?.[0]?.model }] : d.members.filter((m) => m.provider !== p),
                            }))
                          }
                        />
                        {p}
                      </label>
                      {member && (
                        <ModelSelect task={task} value={member} onChange={(m) => setDraft((d) => ({ ...d, members: d.members.map((x) => (x.provider === p ? { ...x, model: m } : x)) }))} />
                      )}
                    </div>
                  );
                })}
              </div>
              {draft.members.length < 2 && <p className="mt-2 text-xs text-amber-700">En az iki üye seçin.</p>}
            </div>
            <div>
              <Field label="Hakem (eşitlikte karar veren)" hint="Kural ve eşik ensemble_rule ayarından gelir; hakem yalnızca gözlem cevaplar.">
                <Select
                  value={draft.tiebreak?.provider ?? ""}
                  onChange={(e) => setDraft((d) => ({ ...d, tiebreak: e.target.value ? { provider: e.target.value, model: task.allowed[e.target.value]?.[0]?.model } : null }))}
                >
                  <option value="">Yok</option>
                  {providerNames.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </Select>
              </Field>
              {draft.tiebreak && (
                <div className="mt-2">
                  <ModelSelect task={task} value={draft.tiebreak} onChange={(m) => setDraft((d) => ({ ...d, tiebreak: d.tiebreak ? { ...d.tiebreak, model: m } : null }))} />
                </div>
              )}
            </div>
          </div>
        )}
      </fieldset>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
        <div className="text-xs text-slate-500">
          Varsayılan: {task.default.chain.map((c) => refLabel(c, task.allowed)).join(" → ")}
        </div>
        {editable && (
          <div className="flex gap-2">
            {ownOverride && (
              <Button size="sm" variant="ghost" loading={busy === "reset"} onClick={() => void reset()}>
                Bu kapsamdaki seçimi kaldır
              </Button>
            )}
            <Button
              size="sm"
              icon="check"
              loading={busy === "save"}
              disabled={!dirty || (draft.mode === "ensemble" && draft.members.length < 2) || draft.chain.length === 0}
              onClick={() => void save()}
            >
              Kaydet
            </Button>
          </div>
        )}
      </div>
      <ErrorBox message={error} />
    </Card>
  );
}

function ModelSelect({ task, value, onChange }: { task: AiTask; value: ModelRef; onChange: (model: string) => void }) {
  const models = task.allowed[value.provider] ?? [];
  return (
    <Select className="min-w-[220px] flex-1" value={value.model ?? ""} onChange={(e) => onChange(e.target.value)}>
      {!value.model && <option value="">Sağlayıcı varsayılanı</option>}
      {models.map((m) => (
        <option key={m.model} value={m.model}>
          {m.label}
          {m.usd_per_mtok?.input !== undefined ? ` · $${m.usd_per_mtok.input}/$${m.usd_per_mtok.output ?? "?"} per Mtok` : ""}
          {priceText(m.price)}
        </option>
      ))}
    </Select>
  );
}

function priceText(price: unknown): string {
  if (!price || typeof price !== "object" || !("usd" in price)) return "";
  const p = price as { usd: number; unit?: string };
  const unit: Record<string, string> = { request: "istek", minute: "dakika", "1k_chars": "1000 karakter" };
  return ` · ${"$"}${p.usd}/${unit[p.unit ?? ""] ?? p.unit ?? "birim"}`;
}

function move<T>(arr: T[], i: number, delta: number): T[] {
  const out = [...arr];
  const j = i + delta;
  if (j < 0 || j >= out.length) return out;
  [out[i], out[j]] = [out[j], out[i]];
  return out;
}
