"use client";

import { useEffect, useState } from "react";
import { cleanKit, ColorPair, TextAndEndCardFields } from "@/components/brandStyle";
import { useToast } from "@/components/toast";
import { Button, Card, ErrorBox, Field, Loading, Select } from "@/components/ui";
import { CLIP_ROLE_LABEL, EDIT_PROFILE_LABEL, LOOK_LABEL, STYLE_PRESET_LABEL, humanizeKey, label } from "@/lib/labels";
import { api, errorMessage, mediaApi, type BrandKit, type BrandKitOut, type ClipSummary, type Media } from "@/lib/api";
import { useLoad } from "@/lib/useLoad";

const HEX = /^#[0-9A-Fa-f]{6}$/;

/** Project brand kit: style preset, brand colours, logo,
 * manual intro/outro clips pinned to the first hook / last closing slot, text style and modular end card. */
export function BrandKitCard({ projectId, canEdit }: { projectId: number; canEdit: boolean }) {
  const kit = useLoad<BrandKitOut>(() => api.getBrandKit(projectId), [projectId]);
  const library = useLoad(() => mediaApi.library(projectId, { status: "included" }), [projectId]);
  const media = useLoad<Media[]>(() => mediaApi.list(projectId), [projectId]);
  const token = useLoad(() => mediaApi.mediaToken(projectId), [projectId]);
  const toast = useToast();
  const [form, setForm] = useState<BrandKit>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    if (kit.data) setForm(kit.data.brand_kit);
  }, [kit.data]);

  if (!kit.data) return kit.error ? <ErrorBox message={kit.error} onRetry={() => void kit.reload()} /> : <Loading />;

  const d = kit.data.defaults;
  const clips = library.data?.clips ?? [];
  const logos = (media.data ?? []).filter((m) => m.type === "logo" || m.type === "photo");
  const photos = (media.data ?? []).filter((m) => m.type === "photo");
  const set = (patch: BrandKit) => {
    setDirty(true);
    setForm((f) => ({ ...f, ...patch }));
  };
  const colorOk = (c?: string | null) => !c || HEX.test(c);
  const valid = colorOk(form.primary_color) && colorOk(form.on_primary_color) && colorOk(form.secondary_color);

  async function save() {
    setSaving(true);
    setError(null);
    try {
      const out = await api.putBrandKit(projectId, cleanKit(form));
      setForm(out.brand_kit);
      setDirty(false);
      toast.success("Marka kiti kaydedildi", "Yeni planlar giriş/kapanış kliplerini sabitler; render'lar renkleri, metin stilini ve end card'ı kullanır.");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <Card title="Görünüm ve renkler" icon="palette" description="Bu projenin tüm planlarına ve render'larına uygulanır.">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Field label="Stil ön ayarı" hint={`Boş: hedef ve kanala göre (varsayılan: ${STYLE_PRESET_LABEL[d.default_preset] ?? d.default_preset}).`}>
            <Select value={form.style_preset ?? ""} disabled={!canEdit} onChange={(e) => set({ style_preset: e.target.value || null })}>
              <option value="">Otomatik</option>
              {kit.data.presets.map((p) => (
                <option key={p} value={p}>
                  {STYLE_PRESET_LABEL[p] ?? humanizeKey(p)}
                </option>
              ))}
            </Select>
          </Field>
          <ColorPair
            label="Ana renk (CTA düğmesi)"
            value={form.primary_color}
            fallback={d.primary_color}
            disabled={!canEdit}
            onChange={(v) => set({ primary_color: v })}
          />
          <ColorPair
            label="Ana renk üzerindeki metin"
            value={form.on_primary_color}
            fallback={d.on_primary_color}
            disabled={!canEdit}
            onChange={(v) => set({ on_primary_color: v })}
          />
          {(kit.data.options.edit_profiles?.length ?? 0) > 0 && (
            <Field
              label="Kurgu stili"
              hint={
                kit.data.options.edit_profiles!.find((p) => p.name === form.edit_profile)?.hint ??
                "Boş: hedefe göre. Plan kararı ve render seçeneği bunu geçersiz kılar."
              }
            >
              <Select value={form.edit_profile ?? ""} disabled={!canEdit} onChange={(e) => set({ edit_profile: e.target.value || null })}>
                <option value="">Otomatik (hedefe göre)</option>
                {kit.data.options.edit_profiles!.map((p) => (
                  <option key={p.name} value={p.name}>
                    {EDIT_PROFILE_LABEL[p.name] ?? p.label}
                  </option>
                ))}
              </Select>
            </Field>
          )}
          {(kit.data.options.looks?.length ?? 0) > 0 && (
            <Field label="Renk görünümü" hint="Videonun tamamına tek görünüm; slot renkleri kodla eşlenir. Önizleme için render gerekir.">
              <Select value={form.look ?? ""} disabled={!canEdit} onChange={(e) => set({ look: e.target.value || null })}>
                <option value="">Otomatik</option>
                {kit.data.options.looks!.map((l) => (
                  <option key={l.name} value={l.name}>
                    {LOOK_LABEL[l.name] ?? l.label}
                  </option>
                ))}
              </Select>
            </Field>
          )}
          <Field label="End card logosu" hint="Logoyu Medya'dan (tür: logo) yükleyin. Boş: marka adı yazılır.">
            <Select
              value={form.logo_media_id ?? ""}
              disabled={!canEdit}
              onChange={(e) => set({ logo_media_id: e.target.value ? Number(e.target.value) : null })}
            >
              <option value="">Marka adı (logo yok)</option>
              {logos.map((m) => (
                <option key={m.media_id} value={m.media_id}>
                  #{m.media_id} {m.original_filename ?? m.type}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      </Card>

      <Card
        title="Giriş ve kapanış klipleri"
        icon="film"
        description="Seçilen klip ilk hook / son kapanış slotuna sabitlenir ve kendi uzunluğunu korur. Yalnızca kütüphanedeki dahil kliplerden."
      >
        <div className="grid gap-4 sm:grid-cols-2">
          <ClipField
            label="Giriş klibi (ilk hook slotu)"
            clips={clips}
            value={form.intro_clip_id}
            token={token.data?.token}
            disabled={!canEdit}
            onChange={(v) => set({ intro_clip_id: v })}
          />
          <ClipField
            label="Kapanış klibi (son kapanış slotu)"
            clips={clips}
            value={form.outro_clip_id}
            token={token.data?.token}
            disabled={!canEdit}
            onChange={(v) => set({ outro_clip_id: v })}
          />
        </div>
        <ErrorBox message={library.error ?? media.error} />
      </Card>

      <TextAndEndCardFields
        projectId={projectId}
        form={form}
        options={kit.data.options}
        photos={photos}
        secondaryFallback={d.secondary_color ?? d.primary_color}
        canEdit={canEdit}
        onChange={set}
      />

      {canEdit && (
        <div className="sticky bottom-4 z-10 flex items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white/95 px-5 py-3 shadow-lg backdrop-blur">
          <div className="min-w-0 text-sm">
            {error ? (
              <span className="text-rose-600">{error}</span>
            ) : !valid ? (
              <span className="text-amber-700">Renkler #RRGGBB biçiminde olmalı.</span>
            ) : dirty ? (
              <span className="text-slate-600">Kaydedilmemiş değişiklikler var.</span>
            ) : (
              <span className="text-slate-500">Tüm değişiklikler kaydedildi.</span>
            )}
          </div>
          <Button icon="check" loading={saving} disabled={saving || !valid || !dirty} onClick={() => void save()}>
            Marka kitini kaydet
          </Button>
        </div>
      )}
    </div>
  );
}

function ClipField({
  label: fieldLabel,
  clips,
  value,
  token,
  disabled,
  onChange,
}: {
  label: string;
  clips: ClipSummary[];
  value?: number | null;
  token?: string;
  disabled: boolean;
  onChange: (v: number | null) => void;
}) {
  return (
    <Field label={fieldLabel} hint="Boş: planlayıcı seçer.">
      <div className="flex gap-3">
        <div className="flex h-20 w-14 shrink-0 items-center justify-center overflow-hidden rounded-md bg-slate-100 ring-1 ring-slate-200">
          {value && token ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={mediaApi.thumbUrl(value, token)} alt={`Klip ${value}`} className="h-full w-full object-cover" />
          ) : (
            <span className="text-[10px] text-slate-400">Otomatik</span>
          )}
        </div>
        <Select
          className="self-start"
          value={value ?? ""}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value ? Number(e.target.value) : null)}
        >
          <option value="">Planlayıcı seçsin</option>
          {value && !clips.some((c) => c.clip_id === value) && (
            // Pinned clip no longer in the included library (e.g. superseded by a re-analysis): keep it selectable.
            <option value={value}>#{value} · kütüphanede değil (yeniden analiz edilmiş olabilir)</option>
          )}
          {clips.map((c) => (
            <option key={c.clip_id} value={c.clip_id}>
              #{c.clip_id} · {c.best_role ? label(CLIP_ROLE_LABEL, c.best_role) : "–"} · {c.duration.toFixed(1)} sn ·{" "}
              {(c.description ?? "").slice(0, 50)}
            </option>
          ))}
        </Select>
      </div>
    </Field>
  );
}
