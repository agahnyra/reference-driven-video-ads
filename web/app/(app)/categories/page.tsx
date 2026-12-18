"use client";

// Category vocabulary (term mapping) and conversion type, used by projects (ERD CATEGORY).

import { useState, type FormEvent } from "react";
import KeyValueEditor, { mappingFromRows, rowsFromMapping, type KeyValueRow } from "@/components/KeyValueEditor";
import { Icon } from "@/components/icons";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  Select,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { api, CONVERSION_TYPES, errorMessage, type Category, type ConversionType } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { CONVERSION_LABEL, label } from "@/lib/labels";
import { useLoad } from "@/lib/useLoad";

type Editing = { mode: "create" } | { mode: "edit"; category: Category } | null;

export default function CategoriesPage() {
  const { canEdit } = useAuth();
  const categories = useLoad<Category[]>(() => api.listCategories());
  const [editing, setEditing] = useState<Editing>(null);
  const list = categories.data ?? [];

  return (
    <div>
      <PageHeader
        title="Kategoriler"
        subtitle="Kategori sözlüğü: genel terimleri kategoriye özgü terimlere eşler ve dönüşüm türünü belirler."
        actions={
          canEdit && (
            <Button icon="plus" onClick={() => setEditing({ mode: "create" })}>
              Yeni kategori
            </Button>
          )
        }
      />

      {categories.loading && !categories.data ? (
        <Loading />
      ) : categories.error && !categories.data ? (
        <ErrorBox message={categories.error} onRetry={() => void categories.reload()} />
      ) : list.length === 0 ? (
        <Card>
          <EmptyState
            icon="tags"
            title="Henüz kategori yok"
            description="Projeler bir kategoriye bağlanır; kategori, puanlamada kullanılan terimleri ve dönüşüm türünü belirler."
            action={
              canEdit && (
                <Button icon="plus" onClick={() => setEditing({ mode: "create" })}>
                  Yeni kategori
                </Button>
              )
            }
          />
        </Card>
      ) : (
        <>
          <ErrorBox message={categories.error} onRetry={() => void categories.reload()} />
          <Table>
            <thead>
              <tr>
                <Th className="w-16">No</Th>
                <Th>Ad</Th>
                <Th>Terim eşlemesi</Th>
                <Th>Dönüşüm türü</Th>
                {canEdit && <Th />}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((c) => (
                <tr key={c.category_id} className="hover:bg-slate-50">
                  <Td className="tabular-nums text-slate-500">{c.category_id}</Td>
                  <Td className="font-medium text-slate-900">{c.name}</Td>
                  <Td>
                    <div className="flex flex-wrap gap-1">
                      {Object.entries(c.term_mapping ?? {}).map(([k, v]) => (
                        <Badge key={k} title={`${k} → ${v}`}>
                          <span className="text-slate-500">{k}</span>
                          <Icon name="arrowRight" className="h-3 w-3 text-slate-400" />
                          {v}
                        </Badge>
                      ))}
                      {Object.keys(c.term_mapping ?? {}).length === 0 && <span className="text-slate-400">–</span>}
                    </div>
                  </Td>
                  <Td>
                    <Badge tone="accent" title={c.conversion_type}>
                      {label(CONVERSION_LABEL, c.conversion_type)}
                    </Badge>
                  </Td>
                  {canEdit && (
                    <Td className="text-right">
                      <Button
                        variant="secondary"
                        size="sm"
                        icon="edit"
                        onClick={() => setEditing({ mode: "edit", category: c })}
                      >
                        Düzenle
                      </Button>
                    </Td>
                  )}
                </tr>
              ))}
            </tbody>
          </Table>
        </>
      )}

      <CategoryDialog
        key={editing === null ? "closed" : editing.mode === "edit" ? editing.category.category_id : "new"}
        open={editing !== null}
        initial={editing?.mode === "edit" ? editing.category : null}
        onClose={() => setEditing(null)}
        onSaved={() => {
          setEditing(null);
          void categories.reload();
        }}
      />
    </div>
  );
}

function CategoryDialog({
  open,
  initial,
  onClose,
  onSaved,
}: {
  open: boolean;
  initial: Category | null;
  onClose: () => void;
  onSaved: (c: Category) => void;
}) {
  const toast = useToast();
  const [name, setName] = useState(initial?.name ?? "");
  const [rows, setRows] = useState<KeyValueRow[]>(() =>
    initial ? rowsFromMapping(initial.term_mapping) : [{ key: "product", value: "" }],
  );
  const [conversionType, setConversionType] = useState<ConversionType>(initial?.conversion_type ?? "install");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!name.trim()) return setError("Kategori adı gerekli.");
    const { mapping, error: mapError } = mappingFromRows(rows);
    if (mapError) return setError(mapError);
    const body = { name: name.trim(), term_mapping: mapping, conversion_type: conversionType };
    setSaving(true);
    try {
      const saved = initial ? await api.updateCategory(initial.category_id, body) : await api.createCategory(body);
      toast.success(initial ? "Kategori güncellendi" : "Kategori oluşturuldu", saved.name);
      onSaved(saved);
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
      size="lg"
      title={initial ? `Kategoriyi düzenle: ${initial.name}` : "Yeni kategori"}
      description="Terim eşlemesi, analiz ve planlamada genel terimlerin bu kategoride nasıl adlandırılacağını belirler."
    >
      <form onSubmit={submit} className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Ad" required>
            <Input value={name} placeholder="örn. Mobil oyunlar" onChange={(e) => setName(e.target.value)} autoFocus />
          </Field>
          <Field label="Dönüşüm türü" required>
            <Select value={conversionType} onChange={(e) => setConversionType(e.target.value as ConversionType)}>
              {CONVERSION_TYPES.map((t) => (
                <option key={t} value={t}>
                  {label(CONVERSION_LABEL, t)}
                </option>
              ))}
            </Select>
          </Field>
        </div>
        <Field label="Terim eşlemesi" hint='Genel terim → kategori terimi, örn. "product" → "gameplay".'>
          <KeyValueEditor rows={rows} onChange={setRows} keyPlaceholder="genel terim" valuePlaceholder="kategori terimi" />
        </Field>
        <ErrorBox message={error} />
        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Vazgeç
          </Button>
          <Button type="submit" loading={saving}>
            {initial ? "Değişiklikleri kaydet" : "Kategori oluştur"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
