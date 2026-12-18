"use client";

// Voiceover: per-brief on/off with a preset voice, the plan's voiceover status with spend against the per-plan cap,
// and the AI-voice notice of the edit report (R8).
// Contract: GET /api/audio/models → tts; BRIEF.voiceover = {lang, voice} | null. null = off; the brief form starts a
// new brief with the voiceover on.
// The TTS model is chosen per project on /settings/models (task "tts"); the voice list follows its family.

import Link from "next/link";
import { useEffect } from "react";
import { aiApi } from "@/lib/aiApi";
import { LANGUAGE_LABEL } from "@/lib/labels";
import { audioApi, type VoiceoverDisclosure, type VoiceoverInfo } from "@/lib/planApi";
import { useLoad } from "@/lib/useLoad";
import { Badge, Callout, Checkbox, Field, Select, cx } from "./ui";

export interface TtsCatalog {
  model: string | null;
  modelLabel: string | null;
  /** True when the project overrides the default model on /settings/models. */
  projectModel: boolean;
  voices: string[];
  defaultVoices: Record<string, string>;
  pricePer1k: number | null;
  capUsd: number | null;
}

/** Preset voices, price and cap for the project's TTS model. */
export function useTtsCatalog(projectId: number | null) {
  return useLoad<TtsCatalog>(async () => {
    const [models, tasks] = await Promise.all([
      audioApi.models(),
      aiApi.tasks(projectId).catch(() => null), // the catalog still works with the settings default
    ]);
    const tts = models.tts;
    const task = tasks?.tasks.find((t) => t.task === "tts");
    const chosen = task?.effective.chain[0]?.model ?? null;
    const model = chosen && tts.models[chosen] ? chosen : tts.default;
    const family = model ? tts.models[model]?.family : undefined;
    const info = task
      ? Object.values(task.allowed)
          .flat()
          .find((m) => m.model === model)
      : undefined;
    return {
      model,
      modelLabel: info?.label ?? null,
      projectModel: !!task?.project_override,
      voices: (family && tts.voices?.[family]) || [],
      defaultVoices: tts.default_voices ?? {},
      pricePer1k: model ? tts.price_per_1k_chars?.[model] ?? null : null,
      capUsd: tts.max_usd_per_plan ?? null,
    };
  }, [projectId]);
}

/** "$0.0172", "$0.10", "$0.00": up to `digits` decimals, never fewer than two. */
export function usd(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined) return "–";
  let s = v.toFixed(Math.max(2, digits));
  while (/\.\d{3,}$/.test(s) && s.endsWith("0")) s = s.slice(0, -1);
  return `$${s}`;
}

/** The default preset for a language: the settings default if it is in this model's list, else the first preset. */
export function defaultVoice(cat: TtsCatalog | null, lang: string): string {
  if (!cat) return "";
  const d = cat.defaultVoices[lang];
  if (d && (cat.voices.length === 0 || cat.voices.includes(d))) return d;
  return cat.voices[0] ?? d ?? "";
}

export interface VoiceoverValue {
  on: boolean;
  lang: string;
  voice: string;
}

/** Brief form block: on/off, voiceover language (defaults to the brief language) and a preset voice. */
export function VoiceoverPicker({
  value,
  onChange,
  briefLanguage,
  languages,
  projectId,
  disabled,
}: {
  value: VoiceoverValue;
  onChange: (v: VoiceoverValue) => void;
  briefLanguage: string;
  languages: { code: string; label: string }[];
  projectId: number | null;
  disabled?: boolean;
}) {
  const cat = useTtsCatalog(projectId);
  const c = cat.data;
  const lang = value.lang || briefLanguage;
  const voice = value.voice || defaultVoice(c, lang);
  const offCatalog = !!c && c.voices.length > 0 && !!value.voice && !c.voices.includes(value.voice);
  const mismatch = value.on && lang !== briefLanguage;
  const langLabel = (code: string) => languages.find((l) => l.code === code)?.label ?? LANGUAGE_LABEL[code] ?? code;

  // Store the default preset once the catalog is in, so the saved brief names the voice it will get.
  useEffect(() => {
    if (value.on && !value.voice && c) {
      const v = defaultVoice(c, lang);
      if (v) onChange({ ...value, voice: v });
    }
  }, [value, c, lang, onChange]);

  return (
    <div className="space-y-3 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200">
      <Checkbox
        checked={value.on}
        disabled={disabled}
        onChange={(on) => onChange({ ...value, on, voice: on ? voice : value.voice })}
        label={
          <span className="inline-flex flex-wrap items-center gap-1.5">
            Seslendirme (AI ses)
            <Badge tone={value.on ? "info" : "neutral"}>{value.on ? "Açık" : "Kapalı"}</Badge>
          </span>
        }
        hint={
          value.on
            ? "AI ses planı oluşturulunca senaryo satırları seçilen hazır sesle seslendirilir. Ses yapay olarak üretilir ve edit report'ta belirtilir (R8)."
            : "Kapalıyken seslendirme metni yine yazılır ama ses üretilmez ve ücret çıkmaz."
        }
      />
      {value.on && (
        <>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field
              label="Seslendirme dili"
              hint={mismatch ? undefined : "Varsayılan: brief dili."}
            >
              <Select
                value={lang}
                disabled={disabled}
                onChange={(e) => {
                  const next = e.target.value;
                  // Keep a voice the user picked; otherwise follow the new language's default.
                  // "" = follow the brief language.
                  const keep = value.voice && value.voice !== defaultVoice(c, lang);
                  onChange({
                    ...value,
                    lang: next === briefLanguage ? "" : next,
                    voice: keep ? value.voice : defaultVoice(c, next),
                  });
                }}
              >
                {languages.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </Select>
            </Field>
            <Field
              label="Ses"
              hint={
                c
                  ? `Hazır sesler (${c.voices.length}); ses klonlama yok. Dil varsayılanı: ${defaultVoice(c, lang) || "–"}.`
                  : cat.error
                    ? undefined
                    : "Ses listesi yükleniyor…"
              }
            >
              <Select
                value={voice}
                disabled={disabled || !c}
                onChange={(e) => onChange({ ...value, voice: e.target.value })}
              >
                {offCatalog && <option value={value.voice}>{value.voice} (katalog dışı)</option>}
                {!c && voice && <option value={voice}>{voice}</option>}
                {(c?.voices ?? []).map((v) => (
                  <option key={v} value={v}>
                    {v}
                    {v === defaultVoice(c, lang) ? " · varsayılan" : ""}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          {mismatch && (
            <Callout tone="warning" title="Seslendirme dili brief dilinden farklı">
              Brief dili {langLabel(briefLanguage)}, seslendirme {langLabel(lang)}. Seslendirmede seçilen dil kullanılır ve plan
              bir uyarı (language_mismatch) taşır; ekran yazıları brief dilinde kalır.
            </Callout>
          )}
          {offCatalog && (
            <Callout tone="warning" title="Ses bu modelin hazır sesleri arasında yok">
              &ldquo;{value.voice}&rdquo; yerine dilin varsayılan sesi kullanılır (unknown_voice). Listeden bir ses seçin.
            </Callout>
          )}
          {cat.error && <p className="text-xs text-rose-600">Ses kataloğu yüklenemedi: {cat.error}</p>}
          {c && (
            <p className="text-xs leading-relaxed text-slate-500">
              Model: <span className="font-medium text-slate-700">{c.modelLabel ?? c.model ?? "–"}</span>
              {c.model && c.modelLabel ? <span className="font-mono"> ({c.model})</span> : null}
              {c.projectModel ? " · proje seçimi" : " · varsayılan"} ·{" "}
              <Link href="/settings/models" className="text-indigo-600 hover:underline">
                AI modelleri sayfasından değiştir (görev: seslendirme)
              </Link>
              <br />
              Fiyat: {c.pricePer1k !== null ? `${usd(c.pricePer1k, 2)} / 1000 karakter` : "fiyatsız (üretim engellenir)"} · plan
              başına üst sınır: {usd(c.capUsd, 2)}. Değişmeyen satırlar önbellekten gelir ve ücretsizdir.
            </p>
          )}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- plan status

/** Backend status text: "generated" | "off: …" | "script only: …" (cap / unpriced) | "slot N: …" | "failed: …". */
export function voiceoverStatusMeta(status: string | null | undefined): {
  label: string;
  tone: "success" | "neutral" | "warning" | "danger";
  explain?: string;
} {
  if (!status) return { label: "–", tone: "neutral" };
  if (status === "generated") return { label: "Üretildi", tone: "success" };
  if (status === "no lines") return { label: "Satır yok", tone: "neutral" };
  if (status.startsWith("off"))
    return {
      label: "Kapalı",
      tone: "neutral",
      explain: "Brief'te seslendirme kapalı: metin yazıldı, ses üretilmedi ve ücret çıkmadı. Açmak için brief'i düzenleyin.",
    };
  if (status.startsWith("script only"))
    return {
      label: "Yalnızca metin",
      tone: "warning",
      explain:
        "Ses üretilmedi: tahmini maliyet plan üst sınırını aşıyor, model fiyatsız ya da sağlayıcı anahtarı yok. Metin hazır.",
    };
  if (/^slot \d+/.test(status))
    return { label: "Satır hatası", tone: "danger", explain: "Bir ya da daha fazla satır yeniden denemeden sonra da üretilemedi." };
  if (status.startsWith("failed")) return { label: "Başarısız", tone: "danger" };
  return { label: status, tone: "neutral" };
}

/** Spend against the per-plan cap, cost of the last run and cache reuse. */
export function VoiceoverStatus({ vo, slotNumber }: { vo: VoiceoverInfo; slotNumber: (slotId: number) => string }) {
  const meta = voiceoverStatusMeta(vo.status);
  const spent = vo.spent_usd ?? 0;
  const cap = vo.cap_usd ?? null;
  const pct = cap ? Math.min(100, (spent / cap) * 100) : 0;
  const failed = Object.entries(vo.failed ?? {});
  const cached = vo.cached_slots ?? [];
  const warnings = vo.voice_warnings ?? [];
  const showCost = vo.generated || spent > 0 || vo.estimate_usd != null;

  return (
    <div className="space-y-3 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="font-medium text-slate-900">Seslendirme</span>
        <Badge tone={meta.tone} title={vo.status}>
          {meta.label}
        </Badge>
        {vo.synthetic && (
          <Badge tone="info" title="Ses yapay olarak üretildi; edit report'ta açıklanır (R8).">
            AI ses
          </Badge>
        )}
        {vo.voice && (
          <span className="text-xs text-slate-500">
            {vo.voice}
            {vo.language ? ` · ${LANGUAGE_LABEL[vo.language] ?? vo.language}` : ""}
            {vo.model ? <span className="font-mono"> · {vo.model.split("/").slice(-2).join("/")}</span> : null}
          </span>
        )}
      </div>
      {!vo.generated && (
        <p className="text-sm text-slate-600">
          {meta.explain ?? "Ses üretilmedi."}{" "}
          <span className="font-mono text-xs text-slate-500">({vo.status})</span>
        </p>
      )}
      {showCost && (
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-slate-600">
            <span>
              Plan harcaması <span className="font-medium tabular-nums text-slate-900">{usd(spent)}</span>
              {cap !== null && (
                <>
                  {" "}
                  / üst sınır <span className="tabular-nums">{usd(cap, 2)}</span>
                </>
              )}
            </span>
            <span className="tabular-nums">
              Son üretim: tahmin {usd(vo.estimate_usd)} · gerçek {usd(vo.cost_usd)}
              {cached.length > 0 && ` · ${cached.length} satır önbellekten ($0)`}
            </span>
          </div>
          {cap !== null && (
            <div
              className="h-1.5 overflow-hidden rounded-full bg-slate-200"
              role="meter"
              aria-valuemin={0}
              aria-valuemax={cap}
              aria-valuenow={spent}
              aria-label="Seslendirme harcaması / plan üst sınırı"
            >
              <div
                className={cx("h-full rounded-full", pct >= 90 ? "bg-rose-500" : pct >= 60 ? "bg-amber-500" : "bg-indigo-500")}
                style={{ width: `${pct}%` }}
              />
            </div>
          )}
          {cached.length > 0 && (
            <p className="text-xs text-slate-500">Önbellekten: {cached.map(slotNumber).join(", ")}.</p>
          )}
        </div>
      )}
      {failed.length > 0 && (
        <Callout tone="danger" title="Üretilemeyen satırlar">
          <ul className="list-disc space-y-0.5 pl-5">
            {failed.map(([sid, err]) => (
              <li key={sid}>
                {slotNumber(Number(sid))}: {err}
              </li>
            ))}
          </ul>
        </Callout>
      )}
      {warnings.length > 0 && (
        <Callout tone="warning" title="Ses seçimi uyarıları">
          <ul className="list-disc space-y-0.5 pl-5">
            {warnings.map((w, i) => (
              <li key={i}>
                {w.check === "language_mismatch"
                  ? "Seslendirme dili brief dilinden farklı; seslendirmede seçilen dil kullanıldı."
                  : w.check === "unknown_voice"
                    ? "Brief'teki ses bu modelin hazır sesleri arasında yok; dilin varsayılan sesi kullanıldı."
                    : w.message}{" "}
                <span className="font-mono text-xs text-slate-500">({w.check})</span>
              </li>
            ))}
          </ul>
        </Callout>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- edit report

/** R8: the edit report says the voice is synthetic, with model, preset voice, language and cost. */
export function VoiceoverDisclosureNote({ d, className }: { d: VoiceoverDisclosure; className?: string }) {
  return (
    <Callout tone="info" title="AI ses açıklaması" className={className}>
      <p>
        Bu videodaki seslendirme yapay zekâyla üretildi (hazır ses, klonlama yok).{" "}
        <span className="text-slate-600">&ldquo;{d.disclosure}&rdquo;</span>
      </p>
      <p className="mt-1 text-xs text-slate-600">
        Ses: {(d.voices ?? []).join(", ") || "–"}
        {d.language ? ` · dil: ${LANGUAGE_LABEL[d.language] ?? d.language}` : ""}
        {d.lines != null ? ` · ${d.lines} satır` : ""} · model:{" "}
        <span className="font-mono">{(d.models ?? []).join(", ") || "–"}</span>
        {d.cost_usd != null ? ` · maliyet ${usd(d.cost_usd)}` : ""}
        {d.plan_spent_usd != null && d.plan_spent_usd !== d.cost_usd ? ` (plan toplamı ${usd(d.plan_spent_usd)})` : ""}
      </p>
      {(d.attribution ?? []).length > 0 && (
        <p className="mt-1 text-xs text-slate-500">Atıf: {(d.attribution ?? []).join(" · ")}</p>
      )}
    </Callout>
  );
}
