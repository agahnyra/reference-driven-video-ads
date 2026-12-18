"use client";

// Brief form (UC01, R1). Covers every BriefIn field of the API contract, plus the brief's music choice
// (Off / Library / AI; stored outside BRIEF via PUT /briefs/{id}/music-choice, so the caller saves it)
// and the optional brief purpose (purpose, target_audience, avoid; empty = null).

import Link from "next/link";
import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from "react";
import {
  AUDIO_MODES,
  CHANNELS,
  GOALS,
  errorMessage,
  refApi,
  type AudioMode,
  type Brief,
  type BriefIn,
  type BriefLanguage,
  type Goal,
  type Profile,
} from "@/lib/api";
import { AUDIO_MODE_LABEL, CHANNEL_LABEL, GOAL_HINT, GOAL_LABEL } from "@/lib/labels";
import { musicChoiceApi, type MusicChoice } from "@/lib/planApi";
import { useLoad } from "@/lib/useLoad";
import { MusicChoicePicker, musicLoadError, useMusicCost } from "./musicChoice";
import { Counter, useContextLimits, useLanguageOptions } from "./projectInfo";
import TagsInput from "./TagsInput";
import { VoiceoverPicker, type VoiceoverValue } from "./voiceover";
import { Button, Checkbox, ErrorBox, Field, Input, Select, Textarea, cx } from "./ui";

const AUDIO_HINT: Record<AudioMode, string> = {
  original: "Kaynak videonun sesi korunur",
  user: "Kendi yüklediğiniz müzik kullanılır",
  ai: "Ses planı (müzik, efekt, metin) sistemle hazırlanır",
};

interface FormState {
  product_name: string;
  brand_name: string;
  language: BriefLanguage;
  channels: string[];
  content_types: string[];
  goal: Goal;
  new_or_expensive: boolean;
  cta_text: string;
  logo_path: string;
  publish_preference: string;
  audio_mode: AudioMode;
  vo_on: boolean;
  vo_lang: string;
  vo_voice: string;
  target_sec: string;
  profile_id: string;
  purpose: string;
  target_audience: string;
  avoid: string;
}

type PurposeKey = "purpose" | "target_audience" | "avoid";

const PURPOSE_FIELDS: { key: PurposeKey; label: string; placeholder: string; hint: string }[] = [
  {
    key: "purpose",
    label: "Amaç / ana mesaj",
    placeholder: "örn. Yeni çok oyunculu modu tanıtmak; ana mesaj: arkadaşlarınla 5 dakikada bir maç.",
    hint: "İzleyicinin videodan aklında kalması gereken tek fikir.",
  },
  {
    key: "target_audience",
    label: "Hedef kitle",
    placeholder: "örn. 18–30 yaş, mobilde kısa ve rekabetçi maçlar oynayan oyuncular.",
    hint: "Kime konuşuyoruz: yaş, ilgi alanı, kullanım alışkanlığı.",
  },
  {
    key: "avoid",
    label: "Kaçınılacaklar",
    placeholder: "örn. Rakip oyun adları, şiddet vurgusu, “en iyi” gibi kanıtsız üstünlük iddiaları.",
    hint: "Metinde ve kurguda kullanılmaması gereken ifade, görüntü ya da ton.",
  },
];

function toState(b?: Brief | null): FormState {
  return {
    product_name: b?.product_name ?? "",
    brand_name: b?.brand_name ?? "",
    language: b?.language ?? "",
    channels: b?.channels ?? [],
    content_types: b?.content_types ?? [],
    goal: b?.goal ?? "awareness",
    new_or_expensive: b?.new_or_expensive ?? false,
    cta_text: b?.cta_text ?? "",
    logo_path: b?.logo_path ?? "",
    publish_preference: b?.publish_preference ?? "",
    audio_mode: b?.audio_mode ?? "original",
    // Every video has a voiceover, so a new brief starts with it on. vo_lang "" follows the
    // brief language; the picker fills the language's default preset voice once the catalog loads. An existing brief
    // keeps its stored value (null = off).
    vo_on: b ? !!b.voiceover : true,
    vo_lang: b?.voiceover?.lang ?? "",
    vo_voice: b?.voiceover?.voice ?? "",
    target_sec: b?.target_sec != null ? String(b.target_sec) : "",
    profile_id: b?.profile_id != null ? String(b.profile_id) : "",
    purpose: b?.purpose ?? "",
    target_audience: b?.target_audience ?? "",
    avoid: b?.avoid ?? "",
  };
}

const emptyToNull = (s: string): string | null => (s.trim() === "" ? null : s.trim());

/** Validate the form client-side and build the BriefIn payload. `vo` = the voiceover as the picker resolves it. */
function toPayload(s: FormState, vo: { lang: string; voice: string }): { body?: BriefIn; error?: string } {
  if (!s.product_name.trim()) return { error: "Ürün adı gerekli." };
  if (!s.brand_name.trim()) return { error: "Marka adı gerekli." };
  if (s.channels.length === 0) return { error: "En az bir kanal seçin." };
  if (!s.cta_text.trim()) return { error: "CTA metni gerekli." };
  if (!/^\d+$/.test(s.target_sec.trim()) || Number(s.target_sec) <= 0)
    return { error: "Hedef süre pozitif bir tam sayı (saniye) olmalı." };
  if (s.profile_id.trim() && !/^\d+$/.test(s.profile_id.trim())) return { error: "Profil kimliği tam sayı olmalı." };

  // null = voiceover off (the default); when on, both fields are required (independent of audio_mode).
  let voiceover: BriefIn["voiceover"] = null;
  if (s.vo_on) {
    if (!vo.lang || !vo.voice) return { error: "Seslendirme açıkken dil ve ses seçilmeli." };
    voiceover = { lang: vo.lang, voice: vo.voice };
  }

  return {
    body: {
      product_name: s.product_name.trim(),
      brand_name: s.brand_name.trim(),
      ...(s.language ? { language: s.language } : {}),
      channels: s.channels,
      content_types: s.content_types,
      goal: s.goal,
      new_or_expensive: s.new_or_expensive,
      cta_text: s.cta_text.trim(),
      logo_path: emptyToNull(s.logo_path),
      publish_preference: emptyToNull(s.publish_preference),
      audio_mode: s.audio_mode,
      voiceover,
      target_sec: Number(s.target_sec),
      profile_id: s.profile_id.trim() ? Number(s.profile_id) : null,
      purpose: emptyToNull(s.purpose),
      target_audience: emptyToNull(s.target_audience),
      avoid: emptyToNull(s.avoid),
    },
  };
}

/** The brief's own music choice from the form: `changed` false = leave as is; choice null = use the project default. */
export interface BriefMusicInput {
  changed: boolean;
  choice: MusicChoice | null;
}

export default function BriefForm({
  initial,
  projectId,
  submitLabel,
  readOnly = false,
  onSubmit,
  onCancel,
}: {
  initial?: Brief | null;
  /** Project of a new brief (an existing brief carries its own project_id). */
  projectId?: number;
  submitLabel: string;
  readOnly?: boolean;
  onSubmit: (body: BriefIn, music: BriefMusicInput) => Promise<void>;
  onCancel?: () => void;
}) {
  const [s, setS] = useState<FormState>(() => toState(initial));
  const pid = initial?.project_id ?? projectId ?? null;
  const projectMusic = useLoad(() => (pid ? musicChoiceApi.project(pid) : Promise.resolve(null)), [pid]);
  const briefMusic = useLoad(
    () => (initial ? musicChoiceApi.brief(initial.brief_id) : Promise.resolve(null)),
    [initial?.brief_id],
  );
  const [music, setMusic] = useState<BriefMusicInput>({ changed: false, choice: null });
  const musicOwn = music.changed ? music.choice : briefMusic.data?.own ?? null;
  const targetNum = Number(s.target_sec);
  const musicCost = useMusicCost(Number.isFinite(targetNum) && targetNum > 0 ? targetNum : null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const limits = useContextLimits();
  // Empty language on a new brief = not sent, so the API applies the settings default (shown in the select).
  const languages = useLanguageOptions();

  const set = <K extends keyof FormState>(key: K, value: FormState[K]) => setS((prev) => ({ ...prev, [key]: value }));
  const briefLanguage = s.language || languages.default;
  const setVoiceover = useCallback(
    (v: VoiceoverValue) => setS((prev) => ({ ...prev, vo_on: v.on, vo_lang: v.lang, vo_voice: v.voice })),
    [],
  );

  const toggleChannel = (ch: string) =>
    set("channels", s.channels.includes(ch) ? s.channels.filter((c) => c !== ch) : [...s.channels, ch]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    const { body, error: validation } = toPayload(s, { lang: s.vo_lang || briefLanguage, voice: s.vo_voice.trim() });
    if (!body) {
      setError(validation ?? "Form geçersiz.");
      return;
    }
    setSaving(true);
    try {
      await onSubmit(body, music);
      setMusic({ changed: false, choice: null });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-8">
      <fieldset disabled={readOnly || saving} className="space-y-8">
        <Section title="Ürün" description="Videoda ve ekran metinlerinde kullanılacak adlar.">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Ürün adı" required>
              <Input value={s.product_name} onChange={(e) => set("product_name", e.target.value)} />
            </Field>
            <Field label="Marka adı" required>
              <Input value={s.brand_name} onChange={(e) => set("brand_name", e.target.value)} />
            </Field>
            <Field label="Dil" required hint="Ekran yazıları, başlıklar, seslendirme ve altyazı bu dilde yazılır. CTA metnini de bu dilde girin.">
              <Select value={s.language || languages.default} onChange={(e) => set("language", e.target.value as BriefLanguage)}>
                {languages.options.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Checkbox
            checked={s.new_or_expensive}
            onChange={(v) => set("new_or_expensive", v)}
            disabled={readOnly}
            label="Ürün yeni ya da pahalı"
            hint="Plan daha çok bilgi ve kanıt klibi ister."
          />
        </Section>

        <Section
          title="Brief amacı"
          description="İsteğe bağlı. Storyboard ve ekran metinleri için bağlam olur; boş bırakılan alan kullanılmaz."
        >
          <div className="space-y-4">
            {PURPOSE_FIELDS.map((f) => (
              <Field
                key={f.key}
                label={
                  <span className="flex items-baseline justify-between gap-2">
                    {f.label} <Counter value={s[f.key]} max={limits[`${f.key}_max_chars`]} />
                  </span>
                }
                hint={f.hint}
              >
                <Textarea
                  rows={2}
                  value={s[f.key]}
                  maxLength={limits[`${f.key}_max_chars`]}
                  placeholder={f.placeholder}
                  onChange={(e) => set(f.key, e.target.value)}
                />
              </Field>
            ))}
          </div>
          <p className="text-xs text-slate-500">
            Ürün iddiaları (özellik, platform, fiyat…) buraya değil,{" "}
            {pid ? (
              <Link href={`/projects/${pid}#project-info`} className="font-medium text-indigo-700 hover:underline">
                proje bilgisindeki doğrulanmış bilgiler
              </Link>
            ) : (
              "proje bilgisindeki doğrulanmış bilgiler"
            )}{" "}
            listesine yazılır; reklamlar yalnızca o listeyi kullanır.
          </p>
        </Section>

        <Section title="Hedef ve kanal" description="Hedef kurgu kurallarını, kanal süre ve güvenli alanı belirler.">
          <div>
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Hedef<span className="ml-0.5 text-rose-600">*</span>
            </span>
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
              {GOALS.map((g) => (
                <ChoiceCard key={g} selected={s.goal === g} onClick={() => set("goal", g)} disabled={readOnly}>
                  <span className="block text-sm font-medium">{GOAL_LABEL[g]}</span>
                  <span className="mt-0.5 block text-xs text-slate-500">{GOAL_HINT[g]}</span>
                </ChoiceCard>
              ))}
            </div>
          </div>
          <div>
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Kanallar<span className="ml-0.5 text-rose-600">*</span>
            </span>
            <div className="flex flex-wrap gap-2">
              {CHANNELS.map((ch) => {
                const on = s.channels.includes(ch);
                return (
                  <button
                    type="button"
                    key={ch}
                    disabled={readOnly}
                    onClick={() => toggleChannel(ch)}
                    aria-pressed={on}
                    className={cx(
                      "rounded-full px-3.5 py-1.5 text-sm font-medium ring-1 ring-inset transition",
                      on
                        ? "bg-indigo-600 text-white ring-indigo-600"
                        : "bg-white text-slate-700 ring-slate-300 hover:bg-slate-50",
                    )}
                  >
                    {CHANNEL_LABEL[ch] ?? ch}
                  </button>
                );
              })}
            </div>
          </div>
          <div className="grid gap-4 sm:grid-cols-3">
            <Field label="CTA metni" required hint="Videonun sonundaki çağrı.">
              <Input value={s.cta_text} placeholder="örn. Hemen indir" onChange={(e) => set("cta_text", e.target.value)} />
            </Field>
            <Field label="Hedef süre (sn)" required>
              <Input
                type="number"
                min={1}
                step={1}
                value={s.target_sec}
                onChange={(e) => set("target_sec", e.target.value)}
              />
            </Field>
            <Field label="İçerik türleri" hint="Enter ya da virgülle ekleyin (örn. gameplay, ugc).">
              <TagsInput
                value={s.content_types}
                onChange={(tags) => set("content_types", tags)}
                disabled={readOnly}
                placeholder="İçerik türü ekle…"
              />
            </Field>
          </div>
        </Section>

        <Section title="Ses" description="Müzik ve seslendirme ayrıntıları storyboard sayfasındaki Ses bölümünden ayarlanır.">
          <div className="grid gap-2 sm:grid-cols-3">
            {AUDIO_MODES.map((m) => (
              <ChoiceCard key={m} selected={s.audio_mode === m} onClick={() => set("audio_mode", m)} disabled={readOnly}>
                <span className="block text-sm font-medium">{AUDIO_MODE_LABEL[m]}</span>
                <span className="mt-0.5 block text-xs text-slate-500">{AUDIO_HINT[m]}</span>
              </ChoiceCard>
            ))}
          </div>
          <div>
            <span className="mb-1.5 block text-sm font-medium text-slate-700">Müzik (plan onaylanınca)</span>
            {projectMusic.data || !pid ? (
              <MusicChoicePicker
                own={musicOwn}
                effective={musicOwn ?? projectMusic.data?.choice ?? "off"}
                inheritedFrom={projectMusic.data?.source ?? "default"}
                onChange={(c) => setMusic({ changed: true, choice: c })}
                onClear={() => setMusic({ changed: true, choice: null })}
                clearLabel="Proje varsayılanını kullan"
                disabled={readOnly || saving || (!!initial && !briefMusic.data && !briefMusic.error)}
                cost={musicCost}
              />
            ) : (
              <p className="text-sm text-slate-500">{musicLoadError(projectMusic.error) ?? "Yükleniyor…"}</p>
            )}
            <p className="mt-1.5 text-xs text-slate-500">
              Her plan ses panelinde kendi seçimiyle geçersiz kılabilir. Kaynak sesten (yukarıdaki seçim) bağımsızdır.
            </p>
          </div>
          <VoiceoverPicker
            value={{ on: s.vo_on, lang: s.vo_lang, voice: s.vo_voice }}
            onChange={setVoiceover}
            briefLanguage={briefLanguage}
            languages={languages.options}
            projectId={pid}
            disabled={readOnly || saving}
          />
        </Section>

        <Section title="Gelişmiş" description="İsteğe bağlı alanlar.">
          <div className="grid gap-4 sm:grid-cols-3">
            <ProfileField value={s.profile_id} onChange={(v) => set("profile_id", v)} />
            <Field label="Logo yolu" hint="Marka kitindeki logo tercih edilir.">
              <Input
                value={s.logo_path}
                placeholder="örn. brand/logo.png"
                onChange={(e) => set("logo_path", e.target.value)}
              />
            </Field>
            <Field label="Yayın tercihi">
              <Input
                value={s.publish_preference}
                placeholder="örn. hafta içi akşam"
                onChange={(e) => set("publish_preference", e.target.value)}
              />
            </Field>
          </div>
        </Section>
      </fieldset>

      <ErrorBox message={error} />

      {!readOnly && (
        <div className="flex gap-2 border-t border-slate-100 pt-5">
          <Button type="submit" loading={saving}>
            {submitLabel}
          </Button>
          {onCancel && (
            <Button variant="secondary" onClick={onCancel} disabled={saving}>
              Vazgeç
            </Button>
          )}
        </div>
      )}
    </form>
  );
}

function Section({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return (
    <div className="grid gap-4 lg:grid-cols-[200px_1fr] lg:gap-8">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {description && <p className="mt-1 text-xs leading-relaxed text-slate-500">{description}</p>}
      </div>
      <div className="min-w-0 space-y-4">{children}</div>
    </div>
  );
}

function ChoiceCard({
  selected,
  onClick,
  disabled,
  children,
}: {
  selected: boolean;
  onClick: () => void;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={selected}
      className={cx(
        "rounded-lg px-3 py-2.5 text-left transition disabled:cursor-not-allowed",
        selected
          ? "bg-indigo-50 text-indigo-900 ring-2 ring-inset ring-indigo-600"
          : "bg-white text-slate-800 ring-1 ring-inset ring-slate-300 hover:bg-slate-50",
      )}
    >
      {children}
    </button>
  );
}

/** Approved reference profile picker instead of a raw id; empty = chosen automatically by the planner. */
function ProfileField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const [profiles, setProfiles] = useState<Profile[] | null>(null);
  useEffect(() => {
    refApi
      .listProfiles({ status: "approved" })
      .then((ps) => setProfiles(ps as Profile[]))
      .catch(() => setProfiles([]));
  }, []);
  const known = !value || (profiles ?? []).some((p) => String(p.profile_id) === value);
  return (
    <Field label="Referans profili" hint="Boş: kategorinin onaylı profili ya da kanal şablonu kullanılır.">
      <Select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Otomatik</option>
        {!known && <option value={value}>Profil #{value}</option>}
        {(profiles ?? []).map((p) => (
          <option key={p.profile_id} value={p.profile_id}>
            {p.name ?? `Profil #${p.profile_id}`}
          </option>
        ))}
      </Select>
    </Field>
  );
}
