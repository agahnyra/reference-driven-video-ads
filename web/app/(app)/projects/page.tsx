"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { Counter, FactsEditor, cleanFacts, useContextLimits } from "@/components/projectInfo";
import { useToast } from "@/components/toast";
import {
  Button,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  PageHeader,
  Select,
  Skeleton,
  Textarea,
} from "@/components/ui";
import { api, errorMessage, type Category, type Project } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CONVERSION_LABEL, label } from "@/lib/labels";
import { timeAgo, useLoad } from "@/lib/useLoad";

export default function ProjectsPage() {
  const { canEdit } = useAuth();
  const router = useRouter();
  const projects = useLoad<Project[]>(() => api.listProjects());
  const categories = useLoad<Category[]>(() => api.listCategories());
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");

  const list = (projects.data ?? []).filter((p) => !q || p.name.toLowerCase().includes(q.toLowerCase()));

  return (
    <div>
      <PageHeader
        title="Projeler"
        subtitle="Her proje bir ürün kategorisine bağlıdır; marka kiti, referanslar, medya ve brief'ler projede toplanır."
        actions={
          canEdit && (
            <Button icon="plus" onClick={() => setOpen(true)}>
              Yeni proje
            </Button>
          )
        }
      />

      <ErrorBox message={projects.error} onRetry={() => void projects.reload()} />

      {projects.loading && !projects.data ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-32 rounded-xl" />
          ))}
        </div>
      ) : (projects.data ?? []).length === 0 ? (
        <div className="rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
          <EmptyState
            icon="folder"
            title="Henüz proje yok"
            description="İlk projenizi oluşturun; ardından marka kiti, medya ve brief ekleyebilirsiniz."
            action={
              canEdit && (
                <Button icon="plus" onClick={() => setOpen(true)}>
                  Yeni proje
                </Button>
              )
            }
          />
        </div>
      ) : (
        <>
          {(projects.data ?? []).length > 6 && (
            <div className="mb-4 max-w-xs">
              <Input placeholder="Proje ara…" value={q} onChange={(e) => setQ(e.target.value)} />
            </div>
          )}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {list.map((p) => (
              <Link
                key={p.project_id}
                href={`/projects/${p.project_id}`}
                className="group flex flex-col rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200 transition hover:shadow-md hover:ring-indigo-300"
              >
                <div className="flex items-start justify-between gap-3">
                  <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-50 text-base font-semibold text-indigo-700">
                    {p.name.slice(0, 1).toUpperCase()}
                  </span>
                  <Icon
                    name="arrowRight"
                    className="h-4 w-4 text-slate-300 transition group-hover:translate-x-0.5 group-hover:text-indigo-600"
                  />
                </div>
                <div className="mt-4 text-base font-semibold text-slate-900">{p.name}</div>
                <div className="mt-1 text-sm text-slate-500">
                  {p.category?.name ?? `Kategori #${p.category_id}`}
                  {p.category && <> · {label(CONVERSION_LABEL, p.category.conversion_type)}</>}
                </div>
                <div className="mt-4 flex items-center gap-1.5 border-t border-slate-100 pt-3 text-xs text-slate-400">
                  <Icon name="clock" className="h-3.5 w-3.5" />
                  {timeAgo(p.created_at)} oluşturuldu
                </div>
              </Link>
            ))}
          </div>
        </>
      )}

      <CreateProjectDialog
        open={open}
        categories={categories.data ?? []}
        onClose={() => setOpen(false)}
        onCreated={(p) => {
          setOpen(false);
          router.push(`/projects/${p.project_id}`);
        }}
      />
    </div>
  );
}

function CreateProjectDialog({
  open,
  categories,
  onClose,
  onCreated,
}: {
  open: boolean;
  categories: Category[];
  onClose: () => void;
  onCreated: (p: Project) => void;
}) {
  const toast = useToast();
  const [name, setName] = useState("");
  const [categoryId, setCategoryId] = useState("");
  const [description, setDescription] = useState("");
  const [facts, setFacts] = useState<string[]>([]);
  const limits = useContextLimits();
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!name.trim()) return setError("Proje adı gerekli.");
    if (!categoryId) return setError("Bir kategori seçin.");
    setSaving(true);
    try {
      const p = await api.createProject({
        name: name.trim(),
        category_id: Number(categoryId),
        description: description.trim() || null,
        facts: cleanFacts(facts),
      });
      toast.success("Proje oluşturuldu", p.name);
      setName("");
      setCategoryId("");
      setDescription("");
      setFacts([]);
      onCreated(p);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Yeni proje"
      description="Kategori, puanlama terimlerini ve dönüşüm türünü belirler."
    >
      <form onSubmit={submit} className="space-y-4">
        <Field label="Proje adı" required>
          <Input value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        </Field>
        <Field
          label="Kategori"
          required
          hint={
            categories.length === 0 ? (
              <>
                Henüz kategori yok.{" "}
                <Link href="/categories" className="font-medium text-indigo-700 hover:underline">
                  Önce bir kategori oluşturun
                </Link>
                .
              </>
            ) : undefined
          }
        >
          <Select value={categoryId} onChange={(e) => setCategoryId(e.target.value)}>
            <option value="">Seçin…</option>
            {categories.map((c) => (
              <option key={c.category_id} value={c.category_id}>
                {c.name}
              </option>
            ))}
          </Select>
        </Field>
        <Field
          label={
            <span className="flex items-baseline justify-between gap-2">
              <span>
                Proje / ürün açıklaması <span className="font-normal text-slate-400">(isteğe bağlı)</span>
              </span>
              <Counter value={description} max={limits.project_description_max_chars} />
            </span>
          }
        >
          <Textarea
            rows={3}
            value={description}
            maxLength={limits.project_description_max_chars}
            placeholder="örn. Arkadaşlarla kısa turlarda oynanan, mobil çok oyunculu bir bulmaca oyunu."
            onChange={(e) => setDescription(e.target.value)}
          />
        </Field>
        <div>
          <span className="mb-1 block text-sm font-medium text-slate-700">
            Doğrulanmış bilgiler <span className="font-normal text-slate-400">(isteğe bağlı)</span>
          </span>
          <p className="mb-2 text-xs leading-relaxed text-slate-500">
            Reklamlar ürün iddiası olarak yalnızca bu bilgileri kullanır; yalnızca doğruluğundan emin olduklarınızı ekleyin.
            Sonradan proje sayfasındaki <span className="font-medium text-slate-700">Proje bilgisi</span> kartından da
            düzenlenir.
          </p>
          <FactsEditor rows={facts} onChange={setFacts} disabled={saving} />
        </div>
        <ErrorBox message={error} />
        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Vazgeç
          </Button>
          <Button type="submit" loading={saving}>
            Proje oluştur
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

