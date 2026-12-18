"use client";

// Project info: a project / product description and the list of confirmed facts.
// The ads may state only these facts as product claims (features, modes, platforms, price…); a number in the
// copy that the brief / project text does not support is flagged by the code as a `fact_check` warning.
// Limits come from config/settings/brief_context.json -> limits (the API's 422 message stays authoritative).

import { useEffect, useRef, useState, type ReactNode } from "react";
import { DEFAULT_LANGUAGE, LANGUAGES, api, errorMessage, type Brief, type Project, type SettingsDocument } from "@/lib/api";
import { LANGUAGE_LABEL } from "@/lib/labels";
import { Icon } from "./icons";
import { useToast } from "./toast";
import { Button, Callout, EmptyState, ErrorBox, Field, Input, Textarea, cx } from "./ui";

/** brief_context.json -> limits. */
export interface ContextLimits {
  purpose_max_chars?: number;
  target_audience_max_chars?: number;
  avoid_max_chars?: number;
  project_description_max_chars?: number;
  project_facts_max?: number;
  project_fact_max_chars?: number;
}

let contextPromise: Promise<SettingsDocument | null> | null = null;

/** config/settings/brief_context.json, loaded once per page; null when unavailable. */
function useBriefContextSettings(): SettingsDocument | null {
  const [doc, setDoc] = useState<SettingsDocument | null>(null);
  useEffect(() => {
    contextPromise ??= api.getSettings("brief_context").catch(() => {
      contextPromise = null;
      return null;
    });
    let live = true;
    void contextPromise.then((d) => live && setDoc(d));
    return () => {
      live = false;
    };
  }, []);
  return doc;
}

/** Field limits from the settings; empty until loaded or when unavailable (no maxLength). */
export function useContextLimits(): ContextLimits {
  const doc = useBriefContextSettings();
  return (doc?.items?.limits?.value ?? {}) as ContextLimits;
}

/** Brief languages from brief_context.json -> language; the built-in pair until the settings load. */
export function useLanguageOptions(): { options: { code: string; label: string }[]; default: string } {
  const doc = useBriefContextSettings();
  const v = doc?.items?.language?.value as { options?: Record<string, { label?: string }>; default?: string } | undefined;
  if (!v?.options) return { options: LANGUAGES.map((code) => ({ code, label: LANGUAGE_LABEL[code] })), default: DEFAULT_LANGUAGE };
  return {
    options: Object.entries(v.options).map(([code, o]) => ({ code, label: o.label ?? LANGUAGE_LABEL[code] ?? code })),
    default: v.default ?? DEFAULT_LANGUAGE,
  };
}

/** Trim, drop empty rows and exact duplicates; null when nothing is left (empty = null, API contract). */
export function cleanFacts(rows: string[]): string[] | null {
  const out: string[] = [];
  for (const r of rows) {
    const t = r.trim();
    if (t && !out.includes(t)) out.push(t);
  }
  return out.length ? out : null;
}

export function Counter({ value, max }: { value: string; max?: number }) {
  const n = value.length;
  return (
    <span className={cx("tabular-nums font-normal", max && n > max * 0.9 ? "text-amber-700" : "text-slate-400")}>
      {max ? `${n}/${max}` : n}
    </span>
  );
}

const FACT_EXAMPLES = ["örn. iOS ve Android'de ücretsiz", "örn. 4 kişilik çevrimiçi mod", "örn. Aylık abonelik 49,99 TL"];

/** Editable list of confirmed facts: one row per fact, add / edit / remove; Enter on a row adds the next one. */
export function FactsEditor({
  rows,
  onChange,
  disabled,
}: {
  rows: string[];
  onChange: (rows: string[]) => void;
  disabled?: boolean;
}) {
  const listRef = useRef<HTMLOListElement>(null);
  const [focus, setFocus] = useState<number | null>(null);
  const limits = useContextLimits();
  const max = limits.project_facts_max ?? Infinity;
  const chars = limits.project_fact_max_chars;

  useEffect(() => {
    if (focus != null) {
      listRef.current?.querySelectorAll("input")[focus]?.focus();
      setFocus(null);
    }
  }, [focus, rows.length]);

  const set = (i: number, v: string) => onChange(rows.map((r, k) => (k === i ? v : r)));
  const remove = (i: number) => onChange(rows.filter((_, k) => k !== i));
  const add = (at = rows.length) => {
    if (rows.length >= max) return;
    onChange([...rows.slice(0, at), "", ...rows.slice(at)]);
    setFocus(at);
  };

  return (
    <div>
      {rows.length > 0 && (
        <ol ref={listRef} className="space-y-2">
          {rows.map((r, i) => (
            <li key={i} className="flex items-center gap-2">
              <span className="w-5 shrink-0 text-right text-xs tabular-nums text-slate-400">{i + 1}.</span>
              <Input
                value={r}
                maxLength={chars}
                placeholder={FACT_EXAMPLES[i % FACT_EXAMPLES.length]}
                disabled={disabled}
                aria-label={`Doğrulanmış bilgi ${i + 1}`}
                onChange={(e) => set(i, e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    if (r.trim()) add(i + 1);
                  } else if (e.key === "Backspace" && r === "" && rows.length > 0) {
                    e.preventDefault();
                    remove(i);
                    setFocus(Math.max(0, i - 1));
                  }
                }}
                className="py-1.5"
              />
              <button
                type="button"
                onClick={() => remove(i)}
                disabled={disabled}
                className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
                title="Bu bilgiyi kaldır"
                aria-label={`Bilgi ${i + 1}'i kaldır`}
              >
                <Icon name="trash" className="h-4 w-4" />
              </button>
            </li>
          ))}
        </ol>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <Button type="button" size="sm" variant="secondary" icon="plus" onClick={() => add()} disabled={disabled || rows.length >= max}>
          Bilgi ekle
        </Button>
        <span className="text-xs text-slate-500">
          Her satıra tek bir bilgi
          {Number.isFinite(max) && `; en fazla ${max} satır`}
          {chars && `, satır başına ${chars} karakter`}.
        </span>
      </div>
    </div>
  );
}

const FACTS_RULE =
  "Reklam metinleri ürün iddiası olarak (özellik, mod, platform, fiyat vb.) yalnızca bu listedeki bilgileri kullanır. " +
  "Her satırın doğru ve güncel olduğundan emin olun; doğrulanmamış bilgi eklemeyin.";

/** Project page card: view, then edit with PATCH /projects/{id}. */
export function ProjectInfoCard({
  project,
  canEdit,
  onSaved,
}: {
  project: Project;
  canEdit: boolean;
  onSaved: (p: Project) => void;
}) {
  const toast = useToast();
  const [editing, setEditing] = useState(false);
  const [description, setDescription] = useState(project.description ?? "");
  const [facts, setFacts] = useState<string[]>(project.facts ?? []);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const limits = useContextLimits();

  const reset = () => {
    setDescription(project.description ?? "");
    setFacts(project.facts ?? []);
    setError(null);
  };
  useEffect(reset, [project]); // eslint-disable-line react-hooks/exhaustive-deps

  const save = async () => {
    setError(null);
    setSaving(true);
    try {
      const updated = await api.updateProject(project.project_id, {
        description: description.trim() || null,
        facts: cleanFacts(facts),
      });
      onSaved(updated);
      setEditing(false);
      toast.success("Proje bilgisi kaydedildi");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const savedFacts = project.facts ?? [];
  const empty = !project.description && savedFacts.length === 0;

  return (
    <section id="project-info" className="scroll-mt-6 rounded-xl bg-white shadow-sm ring-1 ring-slate-200">
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 px-5 py-4">
        <div className="flex min-w-0 items-start gap-2.5">
          <Icon name="shield" className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
          <div className="min-w-0">
            <h2 className="text-[15px] font-semibold text-slate-900">Proje bilgisi</h2>
            <p className="mt-0.5 text-xs leading-relaxed text-slate-500">
              Ürünü tanıtan açıklama ve reklamlarda kullanılabilecek doğrulanmış bilgiler. Tüm brief&apos;ler bunu kullanır.
            </p>
          </div>
        </div>
        {canEdit && !editing && !empty && (
          <Button size="sm" variant="ghost" icon="edit" onClick={() => setEditing(true)}>
            Düzenle
          </Button>
        )}
      </header>

      <div className="px-5 py-4">
        {editing ? (
          <div className="space-y-5">
            <Field
              label={
                <span className="flex items-baseline justify-between gap-2">
                  Proje / ürün açıklaması <Counter value={description} max={limits.project_description_max_chars} />
                </span>
              }
              hint="Ürün ne, kimin için, neyi farklı yapıyor? Modele bağlam olur; ürün iddiası olarak kullanılmaz."
            >
              <Textarea
                rows={4}
                value={description}
                maxLength={limits.project_description_max_chars}
                placeholder="örn. Arkadaşlarla kısa turlarda oynanan, mobil çok oyunculu bir bulmaca oyunu."
                onChange={(e) => setDescription(e.target.value)}
                disabled={saving}
              />
            </Field>
            <div>
              <span className="mb-1.5 block text-sm font-medium text-slate-700">Doğrulanmış bilgiler</span>
              <Callout tone="warning" className="mb-3">
                {FACTS_RULE}
              </Callout>
              <FactsEditor rows={facts} onChange={setFacts} disabled={saving} />
            </div>
            <ErrorBox message={error} />
            <div className="flex gap-2 border-t border-slate-100 pt-4">
              <Button onClick={() => void save()} loading={saving}>
                Kaydet
              </Button>
              <Button
                variant="secondary"
                disabled={saving}
                onClick={() => {
                  reset();
                  setEditing(false);
                }}
              >
                Vazgeç
              </Button>
            </div>
          </div>
        ) : empty ? (
          <EmptyState
            className="py-6"
            icon="shield"
            title="Henüz proje bilgisi yok"
            description={
              <>
                Reklam metinleri ürün hakkında yalnızca burada doğruladığınız bilgileri (özellik, mod, platform, fiyat…)
                iddia olarak kullanır. Liste boşken metinler somut ürün iddiası içeremez; metinde dayanağı olmayan sayılar
                storyboard&apos;da uyarı olarak işaretlenir.
              </>
            }
            action={
              canEdit && (
                <Button icon="plus" onClick={() => setEditing(true)}>
                  Proje bilgisi ekle
                </Button>
              )
            }
          />
        ) : (
          <div className="space-y-4">
            <InfoBlock label="Proje / ürün açıklaması">
              {project.description ? (
                <p className="whitespace-pre-wrap text-sm text-slate-800">{project.description}</p>
              ) : (
                <p className="text-sm text-slate-400">Açıklama eklenmedi.</p>
              )}
            </InfoBlock>
            <InfoBlock label={`Doğrulanmış bilgiler (${savedFacts.length})`}>
              {savedFacts.length ? (
                <ul className="space-y-1.5">
                  {savedFacts.map((f, i) => (
                    <li key={i} className="flex gap-2 text-sm text-slate-800">
                      <Icon name="check" className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                      <span className="min-w-0 break-words">{f}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-amber-800">
                  Doğrulanmış bilgi yok: metinler somut ürün iddiası içeremez.
                </p>
              )}
              <p className="mt-2 text-xs text-slate-500">{FACTS_RULE}</p>
            </InfoBlock>
          </div>
        )}
      </div>
    </section>
  );
}

function InfoBlock({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1 text-xs font-medium text-slate-500">{label}</div>
      {children}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Brief purpose (read-only): brief page, brief list, plan page.

export const BRIEF_PURPOSE_FIELDS = [
  { key: "purpose", label: "Amaç / ana mesaj" },
  { key: "target_audience", label: "Hedef kitle" },
  { key: "avoid", label: "Kaçınılacaklar" },
] as const;

export function hasBriefPurpose(b: Pick<Brief, "purpose" | "target_audience" | "avoid">): boolean {
  return !!(b.purpose || b.target_audience || b.avoid);
}

/** The three brief purpose fields; `compact` hides empty ones (plan page). */
export function BriefPurposeSummary({ brief, compact = false }: { brief: Brief; compact?: boolean }) {
  const items = BRIEF_PURPOSE_FIELDS.filter((f) => !compact || brief[f.key]);
  return (
    <dl className={cx("grid gap-x-6 gap-y-3 text-sm", compact ? "sm:grid-cols-3" : "sm:grid-cols-3")}>
      {items.map((f) => (
        <div key={f.key} className="min-w-0">
          <dt className="text-xs font-medium text-slate-500">{f.label}</dt>
          <dd className={cx("mt-1 whitespace-pre-wrap break-words", brief[f.key] ? "text-slate-900" : "text-slate-400")}>
            {brief[f.key] || "Belirtilmedi"}
          </dd>
        </div>
      ))}
    </dl>
  );
}
