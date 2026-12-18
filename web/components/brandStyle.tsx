"use client";

import { useEffect, useRef, useState } from "react";
import { Button, Card, Checkbox, ErrorBox, Field, Input, Segmented, Select, Spinner, cx } from "@/components/ui";
import { previewBrandKit, type BrandKit, type BrandKitOptions, type EndCardKit, type Media } from "@/lib/api";

const PREVIEW_RATIOS = ["9:16", "4:5", "16:9"] as const;
const COMPONENT_LABELS: Record<string, string> = {
  media: "Ürün karesi",
  brand_mark: "Logo / ad",
  product_name: "Logonun altında ürün adı",
  tagline: "Slogan",
  cta: "CTA düğmesi",
  platforms: "Platformlar",
  brand_line: "Marka satırı",
};

/** End-card part of the brand kit as an object (an older bool value becomes { enabled }). */
export function endCardOf(kit: BrandKit): EndCardKit {
  if (kit.end_card && typeof kit.end_card === "object") return kit.end_card;
  return kit.end_card === false ? { enabled: false } : {};
}

/** Drops empty values (also inside end_card) before PUT/preview. */
export function cleanKit(kit: BrandKit): BrandKit {
  const keep = (v: unknown) => v !== null && v !== "" && v !== undefined && !(Array.isArray(v) && v.length === 0);
  const out = Object.fromEntries(Object.entries(kit).filter(([, v]) => keep(v))) as BrandKit;
  if (out.end_card && typeof out.end_card === "object") {
    const ec = Object.fromEntries(Object.entries(out.end_card).filter(([, v]) => keep(v))) as EndCardKit;
    if (ec.components && Object.keys(ec.components).length === 0) delete ec.components;
    out.end_card = Object.keys(ec).length ? ec : undefined;
    if (!out.end_card) delete out.end_card;
  }
  return out;
}

/**
 * Text style and modular end card with live previews drawn by the render code.
 * Rendered as three cards: text style, end card, and a sticky live preview.
 */
export function TextAndEndCardFields({
  projectId,
  form,
  options,
  photos,
  secondaryFallback,
  canEdit,
  onChange,
}: {
  projectId: number;
  form: BrandKit;
  options: BrandKitOptions;
  photos: Media[];
  secondaryFallback: string;
  canEdit: boolean;
  onChange: (patch: BrandKit) => void;
}) {
  const ec = endCardOf(form);
  const setEc = (patch: EndCardKit) => onChange({ end_card: { ...ec, ...patch } });
  const variant = ec.variant ?? options.defaults.end_card_variant;
  const comps = { ...(options.end_card.variant_components[variant] ?? {}), ...(ec.components ?? {}) };
  const [ratio, setRatio] = useState<string>("9:16");
  const [text, setText] = useState("Build your *kingdom*, hex by hex");
  const textPreview = usePreview(projectId, { brand_kit: cleanKit(form), kind: "text", aspect_ratio: ratio, text });
  const cardPreview = usePreview(projectId, { brand_kit: cleanKit(form), kind: "end_card", aspect_ratio: ratio });
  const [gallery, setGallery] = useState<{ kind: "text" | "end_card"; items: { name: string; label: string; url: string }[] } | null>(null);
  const [galleryBusy, setGalleryBusy] = useState<"text" | "end_card" | null>(null);
  const [galleryError, setGalleryError] = useState<string | null>(null);
  const galleryRef = useRef<HTMLDivElement>(null);
  const off = ec.enabled === false;
  const [platformsText, setPlatformsText] = useState((ec.platforms ?? []).join(", "));

  async function loadGallery(kind: "text" | "end_card") {
    setGalleryBusy(kind);
    setGalleryError(null);
    try {
      const names = kind === "text" ? options.text_styles : options.end_card.variants;
      const out = await Promise.all(
        names.map(async (n) => {
          const blob = await previewBrandKit(projectId, {
            brand_kit: cleanKit(form),
            kind,
            aspect_ratio: ratio,
            text,
            ...(kind === "text" ? { text_style: n.name } : { end_card_variant: n.name }),
          });
          return { name: n.name, label: n.label || n.name, url: URL.createObjectURL(blob) };
        }),
      );
      gallery?.items.forEach((g) => URL.revokeObjectURL(g.url));
      setGallery({ kind, items: out });
      setTimeout(() => galleryRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }), 50);
    } catch (e) {
      setGalleryError(e instanceof Error ? e.message : "Önizleme başarısız");
    } finally {
      setGalleryBusy(null);
    }
  }

  return (
    <>
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-6">
          <Card title="Metin stili" icon="edit" description="Videodaki ekran başlıklarının görünümü.">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Stil" hint={`Boş: hedefe göre seçilir (varsayılan ${options.defaults.text_style}).`}>
                <Select value={form.text_style ?? ""} disabled={!canEdit} onChange={(e) => onChange({ text_style: e.target.value || null })}>
                  <option value="">Otomatik</option>
                  {options.text_styles.map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.label}
                    </option>
                  ))}
                </Select>
              </Field>
              <ColorPair
                label="İkincil renk (geçiş sonu)"
                value={form.secondary_color}
                fallback={secondaryFallback}
                disabled={!canEdit}
                onChange={(v) => onChange({ secondary_color: v })}
              />
              <Field label="Önizleme metni" hint="Vurgulanacak sözcüğü *yıldız* içine alın; yoksa kod seçer." className="sm:col-span-2">
                <Input value={text} onChange={(e) => setText(e.target.value)} />
              </Field>
            </div>
          </Card>

          <Card
            title="End card"
            icon="clapper"
            description="Videonun son çekiminde marka, slogan ve CTA."
            actions={
              <Checkbox checked={!off} disabled={!canEdit} onChange={(v) => setEc({ enabled: v ? null : false })} label="Açık" />
            }
          >
            <fieldset disabled={!canEdit || off} className={cx("space-y-4", off && "opacity-50")}>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Field label="Varyant" hint={`Boş: hedefe göre (${options.defaults.end_card_variant}).`}>
                  <Select value={ec.variant ?? ""} onChange={(e) => setEc({ variant: e.target.value || null, components: null })}>
                    <option value="">Otomatik</option>
                    {options.end_card.variants.map((v) => (
                      <option key={v.name} value={v.name}>
                        {v.label}
                      </option>
                    ))}
                  </Select>
                </Field>
                <PartSelect label="Yerleşim" value={ec.layout} items={options.end_card.layouts} onChange={(v) => setEc({ layout: v })} />
                <PartSelect label="Arka plan" value={ec.background} items={options.end_card.backgrounds} onChange={(v) => setEc({ background: v })} />
                <PartSelect label="Animasyon" value={ec.animation} items={options.end_card.animations} onChange={(v) => setEc({ animation: v })} />
              </div>
              <div>
                <div className="mb-2 text-sm font-medium text-slate-700">Parçalar</div>
                <div className="flex flex-wrap gap-2">
                  {options.end_card.components.map((c) => {
                    const on = !!comps[c];
                    return (
                      <button
                        key={c}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setEc({ components: { ...(ec.components ?? {}), [c]: !on } })}
                        className={cx(
                          "rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset transition disabled:cursor-not-allowed",
                          on ? "bg-indigo-600 text-white ring-indigo-600" : "bg-white text-slate-600 ring-slate-300 hover:bg-slate-50",
                        )}
                      >
                        {COMPONENT_LABELS[c] ?? c}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <Field label="Slogan" hint={`En çok ${options.limits.tagline_max_chars} karakter; doğrulanmamış iddia yok.`}>
                  <Input value={ec.tagline ?? ""} maxLength={options.limits.tagline_max_chars} onChange={(e) => setEc({ tagline: e.target.value || null })} />
                </Field>
                <div className="grid grid-cols-2 gap-3">
                  <Field label="CTA metni" hint="Boş: brief'in CTA'sı.">
                    <Input
                      list="cta-suggestions"
                      value={ec.cta_text ?? ""}
                      maxLength={options.limits.cta_max_chars}
                      onChange={(e) => setEc({ cta_text: e.target.value || null })}
                    />
                    <datalist id="cta-suggestions">
                      {options.copy.cta_suggestions.map((c) => (
                        <option key={c} value={c} />
                      ))}
                    </datalist>
                  </Field>
                  <Field label="CTA stili">
                    <Select value={ec.cta_style ?? ""} onChange={(e) => setEc({ cta_style: e.target.value || null })}>
                      <option value="">Hedefe göre</option>
                      {options.end_card.cta_styles.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </Select>
                  </Field>
                </div>
                <Field
                  label="Platformlar (virgülle)"
                  hint={`En çok ${options.limits.platforms_max}, örn. ${options.copy.platform_suggestions.slice(0, 3).join(", ")}. Düz metin, mağaza rozeti yok.`}
                >
                  <Input
                    value={platformsText}
                    onChange={(e) => {
                      setPlatformsText(e.target.value);
                      setEc({ platforms: e.target.value.split(",").map((x) => x.trim()).filter(Boolean) });
                    }}
                  />
                </Field>
                <div className="grid grid-cols-2 gap-3">
                  <Field label="Süre (sn)" hint={`${options.limits.sec_min}–${options.limits.sec_max} sn; boş: hedefe göre.`}>
                    <Input
                      type="number"
                      step="0.1"
                      min={options.limits.sec_min}
                      max={options.limits.sec_max}
                      value={ec.sec ?? ""}
                      onChange={(e) => setEc({ sec: e.target.value ? Number(e.target.value) : null })}
                    />
                  </Field>
                  <Field label="Arka plan görseli">
                    <Select
                      value={ec.background_media_id ?? ""}
                      onChange={(e) => setEc({ background_media_id: e.target.value ? Number(e.target.value) : null })}
                    >
                      <option value="">Yok</option>
                      {photos.map((m) => (
                        <option key={m.media_id} value={m.media_id}>
                          #{m.media_id} {m.original_filename ?? m.type}
                        </option>
                      ))}
                    </Select>
                  </Field>
                </div>
              </div>
            </fieldset>
          </Card>
        </div>

        <aside className="xl:sticky xl:top-6 xl:self-start">
          <Card title="Canlı önizleme" icon="eye" description="Render koduyla, projenin bir karesi üzerine çizilir.">
            <div className="mb-4">
              <Segmented size="sm" value={ratio} onChange={setRatio} options={PREVIEW_RATIOS.map((r) => ({ value: r, label: r }))} />
            </div>
            <div className={cx("flex gap-3", ratio === "16:9" && "flex-col")}>
              <PreviewImage label="Başlık" state={textPreview} ratio={ratio} />
              <PreviewImage label="End card" state={cardPreview} ratio={ratio} />
            </div>
            <div className="mt-4 grid grid-cols-2 gap-2">
              <Button size="sm" variant="secondary" loading={galleryBusy === "text"} disabled={galleryBusy !== null} onClick={() => void loadGallery("text")}>
                Stilleri karşılaştır
              </Button>
              <Button size="sm" variant="secondary" loading={galleryBusy === "end_card"} disabled={galleryBusy !== null} onClick={() => void loadGallery("end_card")}>
                End card&apos;ları karşılaştır
              </Button>
            </div>
            {galleryError && <p className="mt-3 text-xs text-rose-600">{galleryError}</p>}
          </Card>
        </aside>
      </div>

      {gallery && (
        <div ref={galleryRef}>
          <Card
            title={gallery.kind === "text" ? "Metin stilleri" : "End card varyantları"}
            description={canEdit ? "Birine tıklayıp seçin, sonra marka kitini kaydedin." : "Yalnızca karşılaştırma; bu kiti düzenleyemezsiniz."}
            actions={
              <Button size="xs" variant="ghost" icon="x" onClick={() => setGallery(null)}>
                Kapat
              </Button>
            }
          >
            <div className="flex gap-3 overflow-x-auto pb-2">
              {gallery.items.map((g) => {
                const chosen = gallery.kind === "text" ? form.text_style === g.name : ec.variant === g.name;
                return (
                  <button
                    key={g.name}
                    type="button"
                    disabled={!canEdit}
                    onClick={() => (gallery.kind === "text" ? onChange({ text_style: g.name }) : setEc({ variant: g.name }))}
                    className={cx(
                      "shrink-0 rounded-lg p-1.5 text-center text-xs text-slate-600 transition",
                      chosen ? "bg-indigo-50 ring-2 ring-indigo-600" : "hover:bg-slate-100",
                    )}
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={g.url} alt={g.label} className={cx(ratio === "16:9" ? "h-28" : "h-56", "rounded-md ring-1 ring-slate-200")} />
                    <span className={cx("mt-1.5 block", chosen && "font-semibold text-indigo-700")}>{g.label}</span>
                  </button>
                );
              })}
            </div>
          </Card>
        </div>
      )}
    </>
  );
}

type PreviewState = { url: string | null; error: string | null; loading: boolean };

function usePreview(projectId: number, body: Parameters<typeof previewBrandKit>[1]): PreviewState {
  const key = JSON.stringify(body);
  const [state, setState] = useState<PreviewState>({ url: null, error: null, loading: false });
  const last = useRef<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setState((s) => ({ ...s, loading: true }));
      previewBrandKit(projectId, JSON.parse(key))
        .then((blob) => {
          if (cancelled) return;
          const url = URL.createObjectURL(blob);
          if (last.current) URL.revokeObjectURL(last.current);
          last.current = url;
          setState({ url, error: null, loading: false });
        })
        .catch((e: unknown) => {
          if (!cancelled) setState((s) => ({ ...s, error: e instanceof Error ? e.message : String(e), loading: false }));
        });
    }, 450);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [projectId, key]);
  return state;
}

function PreviewImage({ label, state, ratio }: { label: string; state: PreviewState; ratio: string }) {
  const [w, h] = ratio.split(":").map(Number);
  return (
    <figure className="min-w-0 flex-1 text-center text-xs text-slate-600">
      <div className="relative overflow-hidden rounded-lg bg-slate-900 ring-1 ring-slate-200" style={{ aspectRatio: `${w} / ${h}` }}>
        {state.url && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={state.url} alt={`${label} önizlemesi`} className={cx("h-full w-full object-contain transition", state.loading && "opacity-50")} />
        )}
        {state.loading && (
          <span className="absolute inset-0 flex items-center justify-center text-white">
            <Spinner />
          </span>
        )}
      </div>
      <figcaption className="mt-1.5">{label}</figcaption>
      {state.error && <ErrorBox message={state.error} />}
    </figure>
  );
}

function PartSelect({
  label,
  value,
  items,
  onChange,
}: {
  label: string;
  value?: string | null;
  items: { name: string; label: string }[];
  onChange: (v: string | null) => void;
}) {
  return (
    <Field label={label}>
      <Select value={value ?? ""} onChange={(e) => onChange(e.target.value || null)}>
        <option value="">Varyanttan</option>
        {items.map((i) => (
          <option key={i.name} value={i.name}>
            {i.label}
          </option>
        ))}
      </Select>
    </Field>
  );
}

export function ColorPair({
  label,
  value,
  fallback,
  disabled,
  onChange,
}: {
  label: string;
  value?: string | null;
  fallback: string;
  disabled: boolean;
  onChange: (v: string | null) => void;
}) {
  const ok = !value || /^#[0-9A-Fa-f]{6}$/.test(value);
  return (
    <Field label={label} hint={ok ? `Boş: varsayılan ${fallback}.` : "#RRGGBB biçiminde girin."}>
      <div className="flex gap-2">
        <input
          type="color"
          aria-label={`${label} seçici`}
          className="h-9 w-11 shrink-0 cursor-pointer rounded-lg border-0 bg-white p-1 ring-1 ring-inset ring-slate-300"
          value={value && ok ? value : fallback}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value.toUpperCase())}
        />
        <Input value={value ?? ""} placeholder={fallback} disabled={disabled} onChange={(e) => onChange(e.target.value || null)} />
      </div>
    </Field>
  );
}
