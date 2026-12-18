// User-facing Turkish guide for plan rule issues (p4_planning/rules.py, claim_check, set checks).
// The code's English message, source and ref stay available behind a "Kaynak / ayrıntı" toggle (R8); this module only
// turns the message into one short Turkish line plus concrete actions on the slots the issue names.
// Parameters (category noun, brand, seconds, slot numbers) are read from the code message itself; nothing project
// specific is written here. Unknown rules return null and the UI falls back to the English message.

export type IssueField = "text" | "clip" | "trim" | "edit" | "audio";

export interface IssueAction {
  label: string;
  /** 0-based slot index (PlanSlot.index); null for plan-level actions such as the voiceover script */
  slot: number | null;
  field: IssueField;
}

export interface IssueGuide {
  title: string;
  /** optional second line: the measured state ("Şu an: …") */
  detail?: string;
  actions: IssueAction[];
}

export interface GuideInput {
  rule: string;
  message: string;
  /** 0-based slot indexes from the issue */
  slots: number[];
}

const FIELD_VERB: Record<IssueField, string> = {
  text: "ekran metnini düzenle",
  clip: "klibi değiştir",
  trim: "kırpmayı değiştir",
  edit: "kurgu kararı ekle",
  audio: "seslendirmeyi düzenle",
};

const MAX_ACTIONS = 3;

/** "3" / "0.5" → "3" / "0,5" (Turkish decimal comma). */
function sec(v: string | number | undefined): string {
  if (v === undefined) return "?";
  const n = typeof v === "number" ? v : Number(v);
  if (!Number.isFinite(n)) return String(v);
  return String(Math.round(n * 100) / 100).replace(".", ",");
}

function grab(message: string, re: RegExp): string[] | null {
  const m = re.exec(message);
  return m ? m.slice(1) : null;
}

function slotActions(slots: number[], field: IssueField, verb?: string): IssueAction[] {
  return slots.slice(0, MAX_ACTIONS).map((i) => ({ label: `Slot ${i + 1}: ${verb ?? FIELD_VERB[field]}`, slot: i, field }));
}

/** Pair rules: change the later slot of the pair. */
function laterSlot(slots: number[], field: IssueField, verb?: string): IssueAction[] {
  if (slots.length === 0) return [];
  return slotActions([Math.max(...slots)], field, verb);
}

/** Slots named in the message ("slot 3", "slots 3 and 4", "slots 1, 2, 6") as 1-based numbers. */
function namedSlots(message: string): number[] {
  const m = /slots? ((?:\d+)(?:(?:, | and )\d+)*)/.exec(message);
  return m ? m[1].split(/, | and /).map(Number) : [];
}

function slotList(nums: number[]): string {
  return nums.map((n) => `Slot ${n}`).join(", ");
}

type Template = (msg: string, slots: number[]) => IssueGuide;

const TEMPLATES: Record<string, Template> = {
  // render QA comprehension check at draft time (selection.json n13_comprehension)
  n13_category_by: (msg, slots) => {
    const [cat] = grab(msg, /the category '([^']+)'/) ?? ["?"];
    const [by] = grab(msg, /starts by ([\d.]+) s/) ?? ["?"];
    const first = grab(msg, /first headline naming it starts at ([\d.]+) s/);
    return {
      title: `İlk ${sec(by)} saniyede başlayan bir başlıkta kategori ('${cat}') geçmeli.`,
      detail: first ? `Şu an: kategoriyi geçiren ilk başlık ${sec(first[0])} sn'de başlıyor.` : "Şu an: hiçbir başlıkta geçmiyor.",
      actions: slotActions(slots, "text", "ekran metnine kategoriyi ekle"),
    };
  },
  n13_brand_by: (msg, slots) => {
    const [brand] = grab(msg, /the brand '([^']+)'/) ?? ["?"];
    const [by] = grab(msg, /headline by ([\d.]+) s/) ?? ["?"];
    const shown = grab(msg, /shown at ([\d.]+) s/);
    const spoken = grab(msg, /spoken at ([\d.]+) s/);
    const now = [shown && `başlıkta ${sec(shown[0])} sn'de`, spoken && `seslendirmede ${sec(spoken[0])} sn'de`].filter(Boolean);
    return {
      title: `Marka ('${brand}') ilk ${sec(by)} saniyede başlıkta ya da seslendirmede geçmeli.`,
      detail: now.length ? `Şu an: ${now.join(", ")} geçiyor.` : "Şu an: ne başlıkta ne seslendirmede geçiyor.",
      actions: [
        ...slotActions(slots, "text", "ekran metnine markayı ekle"),
        { label: "Seslendirme metnini düzenle", slot: null, field: "audio" },
      ],
    };
  },
  text_reading_time: (msg, slots) => {
    const t = grab(msg, /on-screen text '(.*?)' has (\d+) characters and needs ([\d.]+) s/);
    const shown = grab(msg, /fully readable ([\d.]+) s/);
    return {
      title: t
        ? `Ekran metni ('${t[0]}') okunacak kadar uzun kalmıyor: ${t[1]} karakter için ${sec(t[2])} sn gerekli.`
        : "Ekran metni okunacak kadar uzun ekranda kalmıyor.",
      detail: shown ? `Şu an: ${sec(shown[0])} sn okunabiliyor. Metni kısaltın ya da başlığı daha uzun bir slota taşıyın.` : undefined,
      actions: slotActions(slots, "text", "metni kısalt"),
    };
  },
  text_breath: (msg, slots) => {
    const g = grab(msg, /([\d.]+) s between their headlines \(at least ([\d.]+) s/);
    return {
      title: g
        ? `${slotList(namedSlots(msg))} başlıkları arasında ${sec(g[0])} sn var; her biri okunsun diye en az ${sec(g[1])} sn metinsiz ara gerekli.`
        : "Art arda iki başlık arasında yeterli metinsiz ara yok.",
      detail: "Birini boş bırakın ya da başlığı bölümün başka bir slotuna taşıyın.",
      actions: laterSlot(slots, "text", "metni boşalt ya da taşı"),
    };
  },
  text_coverage: (msg, slots) => {
    const gap = grab(msg, /no headline from ([\d.]+) to ([\d.]+) s/);
    return gap
      ? {
          title: `${sec(gap[0])}–${sec(gap[1])} sn arasında hiç başlık yok; bu slotlardan birine başlık koyun.`,
          actions: slotActions(slots, "text", "başlık ekle"),
        }
      : { title: "Başlıklar videonun çok büyük bölümünde ekranda; bazı slotları metinsiz bırakın.", actions: slotActions(slots, "text") };
  },
  text_on_word: (msg, slots) => {
    const w = grab(msg, /spoken keyword '([^']*)' comes at ([\d.]+) s/);
    return {
      title: w
        ? `Başlığın seslendirmedeki karşılığı ('${w[0]}') ${sec(w[1])} sn'de, okumak için çok geç geliyor.`
        : "Başlığın seslendirmedeki karşılığı okumak için çok geç geliyor.",
      detail: "Cümlenin daha önce söylediği bir sözcüğü başlık yapın ya da cümleyi anahtar sözcük önce gelecek şekilde değiştirin.",
      actions: [...slotActions(slots, "text"), { label: "Seslendirme metnini düzenle", slot: null, field: "audio" }],
    };
  },
  text_length: (_m, slots) => ({ title: "Ekran metni çok uzun.", actions: slotActions(slots, "text", "metni kısalt") }),
  headline_length: (msg, slots) => {
    const h = grab(msg, /at most (\d+) words and (\d+) characters/);
    return {
      title: h ? `Başlık en fazla ${h[0]} sözcük ve ${h[1]} karakterlik bir anahtar sözcük olmalı.` : "Başlık çok uzun.",
      actions: slotActions(slots, "text", "başlığı kısalt"),
    };
  },
  headline_counter: (_m, slots) => ({
    title: "Başlıktaki sayı, videodaki numaralı adım sayısıyla aynı olmalı.",
    actions: slotActions(slots, "text"),
  }),
  headline_ordinal: (_m, slots) => ({
    title: "Başlık sayı ya da sıra ve iki nokta ile başlamamalı; adım numarasını video kendisi gösterir, yalnızca anahtar sözcüğü yazın.",
    actions: slotActions(slots, "text"),
  }),
  headline_one_style: (_m, slots) => ({
    title: "Başlıklar birden fazla metin stili kullanıyor; bir reklam tek stil kullanır.",
    actions: slotActions(slots, "text"),
  }),
  hook_angle: (_m, slots) => ({
    title: "Açılış başlığı konseptin açılış açısına uymuyor.",
    detail: "Ayrıntıdaki beklenen açıya göre açılış başlığını yeniden yazın.",
    actions: slotActions(slots, "text", "açılış başlığını düzenle"),
  }),
  hook_definition: (_m, slots) => ({
    title: "Açılış başlığı ürünü tanımlıyor; açılış izleyiciyi durduracak bir merak ya da vaat söylemeli.",
    actions: slotActions(slots, "text", "açılış başlığını düzenle"),
  }),
  concept_beat_text: (msg, slots) => {
    const b = grab(msg, /sequence (\d+) \(([^)]+)\)/);
    return {
      title: b
        ? `Konseptin ${b[0]}. bölümünü ('${b[1]}') taşıyan bir başlık yok; bu bölümün slotlarından birine başlık koyun.`
        : "Konseptin bir bölümünü taşıyan başlık yok.",
      actions: slotActions(slots, "text", "başlık ekle"),
    };
  },
  concept_numbered: (msg, slots) => {
    const n = grab(msg, /must start with '([^']+)'/);
    return {
      title: n ? `Bu adımın başlığı '${n[0]}' ile başlamalı.` : "Numaralı adımlar için kısa bir anahtar sözcük başlığı gerekli.",
      actions: slotActions(slots, "text", "başlık ekle"),
    };
  },
  concept_text_roles: (_m, slots) => ({
    title: "Bu konseptte yalnızca belirli slotlar başlık taşır; bu slotları metinsiz bırakın.",
    actions: slotActions(slots, "text", "metni boşalt"),
  }),
  concept_role: (_m, slots) => ({ title: "Bu klip konseptin bu bölümüne uymuyor.", actions: slotActions(slots, "clip") }),
  concept_steps: (_m, slots) => ({
    title: "Adımlar çekimde gerçekleştikleri sırayla gösterilmeli.",
    detail: "Sırası ters olan slotlardan birinin klibini değiştirin.",
    actions: slotActions(slots, "clip"),
  }),
  concept_pair: (_m, slots) => ({
    title: "'Sonra' klibi 'önce' klibiyle aynı yeri, aynı çekimin daha ileri bir anından göstermeli.",
    actions: laterSlot(slots, "clip"),
  }),
  concept_options: (_m, slots) => ({
    title: "A ve B seçenekleri aynı şeyi gösteriyor; iki farklı ürün parçası seçin.",
    actions: laterSlot(slots, "clip"),
  }),
  hook_in_use: (msg, slots) => {
    const h = grab(msg, /the first ([\d.]+) s show the product in use for ([\d.]+) s \(at least ([\d.]+) s/);
    return {
      title: h
        ? `İlk ${sec(h[0])} saniyede ürün kullanımda ${sec(h[1])} sn görünüyor; en az ${sec(h[2])} sn olmalı.`
        : "Açılışta ürün kullanımda görünmüyor.",
      detail: "Açılışı, ürünün işini yaptığı bir klip ile yapın.",
      actions: slotActions(slots.length ? slots.slice(0, 1) : [0], "clip"),
    };
  },
  hook_payoff: (_m, slots) => ({
    title: "Açılışta gösterilen şey reklamın devamında karşılık bulmuyor; açılıştaki görüntüyü sonra yeniden gösterin.",
    actions: slotActions(slots, "clip"),
  }),
  still_window: (msg, slots) => {
    const s = grab(msg, /holds still for ([\d.]+) s \(at most ([\d.]+) s\)/);
    return {
      title: s ? `Görüntü ${sec(s[0])} sn hareketsiz kalıyor (en fazla ${sec(s[1])} sn).` : "Görüntü çok uzun hareketsiz kalıyor.",
      actions: slotActions(slots, "clip"),
    };
  },
  closing_action: (_m, slots) => ({
    title: "Kapanış klibi en güçlü hareketini bitişten çok önce yapıyor; son kareye kadar hareketli bir aday seçin.",
    actions: slotActions(slots, "clip"),
  }),
  check_clip_twice: (msg, slots) => {
    const c = grab(msg, /clip (\d+) is used (\d+) times/);
    return {
      title: c ? `Klip #${c[0]} videoda ${c[1]} kez kullanılıyor.` : "Aynı klip birden fazla kez kullanılıyor.",
      detail: "Tekrar eden slotlara başka bir klip seçin.",
      actions: slotActions(slots.slice(1), "clip"),
    };
  },
  check_role_score: (msg, slots) => {
    const r = grab(msg, /role score ([\d.]+) < ([\d.]+)/);
    return {
      title: r ? `Bu klip slotun rolü için zayıf (rol puanı ${sec(r[0])}, en az ${sec(r[1])}).` : "Bu klip slotun rolü için zayıf.",
      detail: /\(allowed/.test(msg) ? "Açılış ürünü kullanımda gösterdiği için izin verildi." : undefined,
      actions: slotActions(slots, "clip"),
    };
  },
  check_total: (msg) => {
    const t = grab(msg, /total ([\d.]+) s is outside ([\d.]+) s ± (\d+)%/);
    return {
      title: t ? `Toplam süre ${sec(t[0])} sn; hedef ${sec(t[1])} sn ± %${t[2]}.` : "Toplam süre hedefin dışında.",
      detail: "Slotları kırparak ya da klip değiştirerek süreyi hedefe yaklaştırın.",
      actions: [],
    };
  },
  check_slot_range: (msg, slots) => {
    const r = grab(msg, /lasts ([\d.]+) s, template range ([\d.]+)–([\d.]+) s/);
    return {
      title: r ? `Slot ${sec(r[0])} sn sürüyor; şablon aralığı ${sec(r[1])}–${sec(r[2])} sn.` : "Slot süresi şablon aralığının dışında.",
      actions: slotActions(slots, "clip"),
    };
  },
  check_near_duplicate: (_m, slots) => ({
    title: "Bu slotlar neredeyse aynı görüntüyü gösteriyor; birini tutup diğerlerine farklı bir an seçin.",
    actions: slotActions(slots.slice(1), "clip"),
  }),
  check_excluded_span: (_m, slots) => ({
    title: "Klip, medyanın dışlanmış bir aralığına (üçüncü kişi içeriği ya da elle dışlanan) denk geliyor.",
    actions: slotActions(slots, "clip"),
  }),
  check_speech_cut: (_m, slots) => ({
    title: "Konuşmacının sesi bir cümlenin ortasında kesiliyor; cümleler arasında başlayıp biten bir aralık seçin.",
    actions: slotActions(slots, "trim"),
  }),
  check_activity_stretch: (_m, slots) => ({
    title: "Bu slotlar aynı tekrar eden etkinliğin tek bir bölümünden geliyor; en fazla ikisini kullanın.",
    actions: slotActions(slots.slice(2), "clip"),
  }),
  callback_window: (_m, slots) => ({
    title: "Geri dönüş slotu, ilk gösterimle aynı klip aralığını gösteriyor; klibin başka bir bölümünü seçin.",
    actions: laterSlot(slots, "trim"),
  }),
  state_continuity: (_m, slots) => ({
    title: "Ürün, daha önce gösterilenden önceki bir aşamada görünüyor; nasıl yapılır videosu geriye dönmez.",
    detail: "Daha ileri aşamayı gösteren bir klip seçin ya da adımları yeniden sıralayın.",
    actions: laterSlot(slots, "clip"),
  }),
  editor_same_screen: (_m, slots) => ({
    title: "Kesmenin iki yanında aynı ekran görünüyor; birine farklı görünen bir klip seçin.",
    actions: laterSlot(slots, "clip"),
  }),
  editor_same_screen_again: (_m, slots) => ({
    title: "Aynı ekran videoda iki kez gösteriliyor; birine farklı bir ekran seçin.",
    actions: laterSlot(slots, "clip"),
  }),
  editor_same_place: (_m, slots) => ({
    title: "Aynı yer videoda iki kez gösteriliyor; birine farklı bir yer seçin.",
    actions: laterSlot(slots, "clip"),
  }),
  editor_hook_dark: (_m, slots) => ({ title: "Açılış karanlıktan açılıyor; ilk karede görüntü net olmalı.", actions: slotActions(slots, "clip") }),
  editor_hook_motion: (_m, slots) => ({
    title: "Açılışın ilk anlarında çok az hareket var; ilk kareler izleyiciyi durdurmalı.",
    actions: slotActions(slots, "clip"),
  }),
  editor_screen_hold: (msg, slots) => {
    const h = grab(msg, /unchanged screen for ([\d.]+) s \(> ([\d.]+) s\)/);
    return {
      title: h
        ? `Aynı ekran ${sec(h[0])} sn değişmeden kalıyor (en fazla ${sec(h[1])} sn).`
        : "Aynı ekran uzun süre değişmeden kalıyor.",
      detail: "Ekranda değişim olan bir aday ya da daha kısa bir süre seçin.",
      actions: slotActions(slots, "clip"),
    };
  },
  editor_dark_frames: (_m, slots) => ({ title: "Klibin içinde karanlık kareler (siyah geçiş) var.", actions: slotActions(slots, "trim") }),
  editor_pattern_interrupt: (_m, slots) => ({
    title: "Slot uzun süre kesintisiz akıyor; kısaltın ya da bir vurgu efekti ekleyin.",
    actions: slotActions(slots, "edit"),
  }),
  editor_repetition: (_m, slots) => ({ title: "İki slot aynı ürün parçasını gösteriyor.", actions: laterSlot(slots, "clip") }),
  editor_static_length: (_m, slots) => ({ title: "Sabit çekim çok uzun sürüyor.", actions: slotActions(slots, "trim") }),
  editor_static_pair: (_m, slots) => ({ title: "Art arda iki sabit çekim var.", actions: laterSlot(slots, "clip") }),
  editor_accent_budget: () => ({
    title: "Planda video başına izin verilenden çok vurgu efekti var; render en güçlü anlardakileri tutar, kalanını atar.",
    actions: [],
  }),
  editor_accent_purpose: (_m, slots) => ({
    title: "Vurgu efekti bu slotta bir hikâye anına denk gelmiyor; render bunu atabilir.",
    actions: slotActions(slots, "edit", "kurgu kararını düzenle"),
  }),
  edit_rationale_stale: (_m, slots) => ({
    title: "Kurgu gerekçesi eski klip için yazılmış; slot artık başka bir klip içeriyor.",
    actions: slotActions(slots, "edit", "kurgu kararını gözden geçir"),
  }),
  edit_coverage: (msg, slots) => {
    const c = grab(msg, /only (\d+)% of the slots .*\(at least (\d+)%\)/);
    return {
      title: c
        ? `Efekt, başlık ya da kesme dışı geçiş taşıyan slot oranı %${c[0]}; en az %${c[1]} olmalı.`
        : "Kurgu kararı taşıyan slot sayısı az.",
      actions: slotActions(slots, "edit"),
    };
  },
  long_shot_change: (_m, slots) => ({
    title: "Slot içinde hiçbir şey değişmeden uzun süre kalıyor; bir efekt ya da başlık ekleyin veya kısaltın.",
    actions: slotActions(slots, "edit"),
  }),
  ui_panel_max: (_m, slots) => ({
    title: "Çok fazla slot durağan arayüz ya da metin paneli gösteriyor; diğerlerine oyun anı seçin.",
    actions: slotActions(slots.slice(1), "clip"),
  }),
  dark_clip: (_m, slots) => ({ title: "Görüntü karanlık; daha aydınlık bir aday seçin.", actions: slotActions(slots, "clip") }),
  claim_check: (msg, slots) => {
    const h = grab(msg, /headline: '([^']*)'/);
    return {
      title: `${h ? `Başlık ('${h[0]}')` : "Başlık"} doğrulanmış bilgilerin söylemediği bir iddia içeriyor.`,
      detail: "Yalnızca doğrulanmış bilgilerin ve brief'in söylediğini yazın (R9).",
      actions: slotActions(slots, "text"),
    };
  },
  r9_claim: (msg, slots) => {
    const t = grab(msg, /claim term\(s\) \[([^\]]*)\]/);
    return {
      title: `Ekran metninde iddia sözcüğü var${t ? ` (${t[0].replace(/'/g, "")})` : ""}; iddianın doğrulandığından emin olun.`,
      actions: slotActions(slots, "text"),
    };
  },
  rule_1: (_m, slots) => ({ title: "Aynı bölümde zıt duygu tonları karışıyor.", actions: slotActions(slots.slice(1), "clip") }),
  rule_2: (_m, slots) => ({ title: "Giriş/çıkış noktası klibin sınırlarının dışında.", actions: slotActions(slots, "trim") }),
  rule_3: (_m, slots) => ({
    title: "Art arda iki slot aynı ölçek, kamera hareketi ve ürün parçasını gösteriyor; kesme atlama gibi görünür.",
    actions: laterSlot(slots, "clip"),
  }),
  rule_4: (_m, slots) => ({ title: "Doruk slotu yakın ya da detay çekim olmalı.", actions: slotActions(slots, "clip") }),
  rule_5: (_m, slots) => ({ title: "Art arda iki slot zıt yönlere hareket ediyor.", actions: laterSlot(slots, "clip") }),
  rule_6: (_m, slots) => ({
    title: "Art arda kısa slotlar ortak bir ürün parçası, mekân ya da duygu paylaşmıyor.",
    actions: laterSlot(slots, "clip"),
  }),
  priority_story_coherence: (_m, slots) => ({
    title: "Bu bölümdeki kliplerin yarısından azı ortak bir ürün parçası ya da mekân paylaşıyor.",
    actions: slotActions(slots, "clip"),
  }),
  set_variety: () => ({ title: "Bu plan, setteki kardeş planlardan birine fazla benziyor.", actions: [] }),
};

/** Turkish guide for a rule issue, or null when the rule has no template (UI shows the code message). */
export function guideIssue(issue: GuideInput): IssueGuide | null {
  const t = TEMPLATES[issue.rule];
  return t ? t(issue.message ?? "", [...(issue.slots ?? [])].sort((a, b) => a - b)) : null;
}

/** Rules that have a Turkish template (for tests and coverage checks). */
export const GUIDED_RULES: readonly string[] = Object.keys(TEMPLATES);
