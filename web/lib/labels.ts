// Turkish UI vocabulary (UI redesign §2). API values stay English (ERD names 1:1); only the label changes.

export type Tone = "neutral" | "success" | "warning" | "danger" | "info" | "accent";

export interface StatusMeta {
  label: string;
  tone: Tone;
  /** true while a background job is still running (spinner in the badge) */
  busy?: boolean;
}

const STATUS: Record<string, StatusMeta> = {
  // generic job states
  queued: { label: "Sırada", tone: "neutral", busy: true },
  processing: { label: "İşleniyor", tone: "info", busy: true },
  running: { label: "Çalışıyor", tone: "info", busy: true },
  planning: { label: "Planlanıyor", tone: "info", busy: true },
  rendering: { label: "Render ediliyor", tone: "info", busy: true },
  building: { label: "Hazırlanıyor", tone: "info", busy: true },
  uploaded: { label: "Yüklendi", tone: "warning" },
  ready: { label: "Hazır", tone: "success" },
  done: { label: "Tamamlandı", tone: "success" },
  failed: { label: "Başarısız", tone: "danger" },
  // approvals
  draft: { label: "Taslak", tone: "neutral" },
  pending: { label: "Onay bekliyor", tone: "warning" },
  candidate: { label: "Aday", tone: "warning" },
  approved: { label: "Onaylandı", tone: "success" },
  rejected: { label: "Reddedildi", tone: "danger" },
  // library
  included: { label: "Kütüphanede", tone: "success" },
  excluded: { label: "Elendi", tone: "danger" },
  // evaluation samples
  open: { label: "Açık", tone: "info" },
  closed: { label: "Kapalı", tone: "neutral" },
};

export function statusMeta(status: string | null | undefined): StatusMeta {
  if (!status) return { label: "–", tone: "neutral" };
  return STATUS[status] ?? { label: humanizeKey(status), tone: "neutral" };
}

export const CHANNEL_LABEL: Record<string, string> = {
  instagram_reels: "Instagram Reels",
  facebook_reels: "Facebook Reels",
  reddit: "Reddit",
  x: "X",
  meta_ads: "Meta Ads",
  meta_ad_library: "Meta Ad Library",
};

export const GOAL_LABEL: Record<string, string> = {
  sharing: "Paylaşım",
  skippable: "Atlanabilir reklam",
  awareness: "Bilinirlik",
  conversion: "Dönüşüm",
};

export const LANGUAGE_LABEL: Record<string, string> = {
  tr: "Türkçe",
  en: "English",
};

/** What each goal means for the edit (brief form, editor sheet). */
export const GOAL_HINT: Record<string, string> = {
  sharing: "Organik paylaşım; hikâye ve duygu öne çıkar",
  skippable: "İlk saniyeler kritik; güçlü hook",
  awareness: "Marka ve ürünü tanıtma",
  conversion: "Yükleme / satın alma; net CTA",
};

export const AUDIO_MODE_LABEL: Record<string, string> = {
  original: "Orijinal ses",
  user: "Kendi müziğim",
  ai: "AI ses planı",
  manual: "Elle",
};

export const CONVERSION_LABEL: Record<string, string> = {
  install: "Uygulama yükleme",
  purchase: "Satın alma",
  visit: "Ziyaret",
};

export const ROLE_LABEL: Record<string, string> = {
  admin: "Yönetici",
  creative: "Kreatif",
  media_buyer: "Media Buyer",
};

/** T3.4 clip roles (storyboard sequences). */
export const CLIP_ROLE_LABEL: Record<string, string> = {
  hook: "Hook",
  establishing: "Tanıtım",
  feature: "Özellik",
  usage: "Kullanım",
  climax: "Doruk",
  closing: "Kapanış",
};

/** T3.3 features. */
export const FEATURE_LABEL: Record<string, string> = {
  technical_quality: "Teknik kalite",
  aesthetics: "Estetik",
  product_clarity: "Ürün netliği",
  brand_visibility: "Marka görünürlüğü",
  attention: "Dikkat",
  emotion: "Duygu",
  human_presence: "İnsan varlığı",
  information_value: "Bilgi değeri",
};

export const MEDIA_TYPE_LABEL: Record<string, string> = {
  video: "Video",
  photo: "Fotoğraf",
  logo: "Logo",
};

export function humanizeKey(key: string): string {
  return key.replace(/_/g, " ");
}

export function label(map: Record<string, string>, key: string | null | undefined): string {
  if (!key) return "–";
  return map[key] ?? humanizeKey(key);
}

/** AUDIO_FILE.type (audio plan). */
export const AUDIO_TYPE_LABEL: Record<string, string> = {
  music: "Müzik",
  voiceover: "Seslendirme",
  sfx: "Ses efekti",
};

/** Subtitle source choice (C1); "auto" is only offered when the AI audio plan is created. */
export const SUBTITLE_SOURCE_LABEL: Record<string, string> = {
  auto: "Otomatik",
  voiceover: "Seslendirme",
  original: "Orijinal ses",
  none: "Altyazı yok",
};

/** Audio license records (R9). The code itself stays visible; this is the explanation. */
export const AUDIO_LICENSE_LABEL: Record<string, string> = {
  cc0: "CC0 – kamu malı, atıf gerekmez",
  by: "CC BY – atıf zorunlu",
  pdm: "Public Domain Mark – kamu malı",
  owned: "Haklar bize ait",
};

// Edit vocabulary (config/settings/edit_tools.json, clip_tags.json). Turkish display names only; ids stay
// visible in tooltips (R8). Unknown ids fall back to the API label or the humanized id.
export const LOOK_LABEL: Record<string, string> = {
  natural: "Doğal",
  vibrant_pop: "Canlı renkler",
  punchy_contrast: "Yüksek kontrast",
  warm_cinematic: "Sıcak sinematik",
  cool_tech: "Soğuk teknoloji",
  neon_night: "Neon gece",
  clean_bright: "Temiz ve aydınlık",
};

export const EDIT_PROFILE_LABEL: Record<string, string> = {
  classic: "Klasik (önceki kurgu)",
  calm: "Sakin, sinematik",
  standard: "Standart",
  punchy: "Vurucu performans",
  hype: "Coşkulu, hızlı",
};

export const PACING_LABEL: Record<string, string> = { punchy: "Vurucu", build: "Yükselen", steady: "Dengeli" };

export const STYLE_PRESET_LABEL: Record<string, string> = {
  clean_bold: "Sade ve kalın",
  gameplay_punchy: "Oyun içi, vurucu",
};

export const HOOK_TYPE_LABEL: Record<string, string> = {
  surprise: "Sürpriz",
  face_or_reaction: "Yüz / tepki",
  product_first: "Önce ürün",
  sudden_motion: "Ani hareket",
  curiosity_gap: "Merak boşluğu",
  challenge: "Meydan okuma",
  near_miss: "Kıl payı",
  humor: "Mizah",
};

/** Plan concepts (templates.json → concepts) and hook angles (selection.json → hook_angles); unknown keys fall back to humanizeKey. */
export const CONCEPT_LABEL: Record<string, string> = {
  challenge: "Meydan okuma",
  problem_solution: "Problem → çözüm",
  payoff_first: "Önce sonuç",
  three_reasons: "Üç neden",
  pov_story: "Bakış açısı hikâyesi",
};

export const HOOK_ANGLE_LABEL: Record<string, string> = {
  challenge: "Meydan okuma",
  curiosity: "Merak",
  problem: "Problem",
  list: "Liste",
  pov: "Bakış açısı",
};

export const LIBRARY_STATUS_LABEL: Record<string, string> = { included: "Kütüphanede", excluded: "Kütüphaneden elendi" };

/** Span exclusion reasons: config/settings/screen_content.json exclusion_reasons. */
export const EXCLUSION_REASON_LABEL: Record<string, string> = {
  third_party_content: "Üçüncü kişi içeriği",
  personal_data: "Kişisel veri",
  recording_artifact: "Kayıt artefaktı",
  other: "Diğer",
};

/** Library exclusion reasons are code-made strings (p3_analysis); show them in Turkish, keep the original as tooltip. */
export function exclusionReasonLabel(reason: string | null | undefined): string {
  if (!reason) return "";
  if (reason === "superseded by re-analysis") return "yeniden analizle yenilendi";
  const m = /^(\w+) score (\S+) <= (\S+)$/.exec(reason);
  if (m) return `${(FEATURE_LABEL[m[1]] ?? humanizeKey(m[1])).toLocaleLowerCase("tr")} puanı ${m[2]} ≤ ${m[3]}`;
  // Span exclusions: "<reason>: <note> (screen-content check, screen_content@1.2)".
  const s = /^([a-z_]+): ([\s\S]*)$/.exec(reason);
  if (s && EXCLUSION_REASON_LABEL[s[1]]) return `${EXCLUSION_REASON_LABEL[s[1]]}: ${s[2]}`;
  return humanizeKey(reason);
}
