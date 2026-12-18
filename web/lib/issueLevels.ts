// Issue level vocabulary from config/settings/selection.json `issue_levels`: which levels block approval and the
// Turkish label of each level. The panel decides nothing here; it only reads the settings document.

export interface IssueLevels {
  /** levels that stop approval (service.approve) */
  blocking: string[];
  /** level → Turkish label, e.g. {error: "hata", advisory_retry: "öneri", warning: "öneri", info: "bilgi"} */
  labels: Record<string, string>;
  /** false until the settings document is read (the fallback below applies) */
  fromSettings: boolean;
}

/** Used until the settings document is loaded, or when it has no issue_levels: only "error" blocks. */
export const FALLBACK_LEVELS: IssueLevels = {
  blocking: ["error"],
  labels: { error: "hata", warning: "uyarı", info: "bilgi" },
  fromSettings: false,
};

export function readIssueLevels(doc: { items?: Record<string, { value?: unknown }> } | null | undefined): IssueLevels {
  const v = doc?.items?.issue_levels?.value as { blocking?: unknown; labels?: unknown } | undefined;
  if (!v || !Array.isArray(v.blocking)) return FALLBACK_LEVELS;
  const labels: Record<string, string> = {};
  if (v.labels && typeof v.labels === "object") {
    for (const [k, l] of Object.entries(v.labels as Record<string, unknown>)) if (typeof l === "string") labels[k] = l;
  }
  return { blocking: v.blocking.filter((x): x is string => typeof x === "string"), labels, fromSettings: true };
}

export function isBlocking(level: string, lv: IssueLevels): boolean {
  return lv.blocking.includes(level);
}

/** "info" level issues are shown apart from recommendations. */
export function isInfo(level: string): boolean {
  return level === "info";
}

export function levelLabel(level: string, lv: IssueLevels): string {
  return lv.labels[level] ?? level.replace(/_/g, " ");
}

/** Turkish plural with vowel harmony: "hata" → "hatalar", "öneri" → "öneriler", "bilgi" → "bilgiler". */
export function plural(word: string): string {
  const vowels = word.toLocaleLowerCase("tr").match(/[aıoueiöü]/g);
  const last = vowels?.[vowels.length - 1];
  return word + (last && "aıou".includes(last) ? "lar" : "ler");
}

export function capitalize(word: string): string {
  return word ? word.charAt(0).toLocaleUpperCase("tr") + word.slice(1) : word;
}

export interface IssueSplit<T> {
  blocking: T[];
  advice: T[];
  info: T[];
}

/** Blocking issues, recommendations (advisory_retry, warning, …) and info, in that order of weight. */
export function splitIssues<T extends { level: string }>(issues: T[], lv: IssueLevels): IssueSplit<T> {
  const out: IssueSplit<T> = { blocking: [], advice: [], info: [] };
  for (const i of issues) (isBlocking(i.level, lv) ? out.blocking : isInfo(i.level) ? out.info : out.advice).push(i);
  return out;
}

/** Label of the recommendation group: the label shared by the non-blocking, non-info levels present ("öneri"). */
export function adviceLabel(levels: string[], lv: IssueLevels): string {
  const ls = [...new Set(levels.map((l) => levelLabel(l, lv)))];
  return ls.length === 1 ? ls[0] : levelLabel("warning", lv);
}
