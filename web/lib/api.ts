// Typed API client for the core API and the media library.
// All calls go to same-origin /api/* (proxied to FastAPI by next.config rewrites).

// ---------------------------------------------------------------------------
// Types (mirror the contract; ERD names are kept 1:1)
// ---------------------------------------------------------------------------

export const ROLES = ["admin", "creative", "media_buyer"] as const;
export type Role = (typeof ROLES)[number];

export const CHANNELS = ["instagram_reels", "facebook_reels", "reddit", "x", "meta_ads"] as const;
export type Channel = (typeof CHANNELS)[number];

export const GOALS = ["sharing", "skippable", "awareness", "conversion"] as const;
export type Goal = (typeof GOALS)[number];

/** BRIEF.language: the language of on-screen text, headlines, voiceover and subtitles. The allowed codes
 * and the default come from brief_context.json -> language; these are only the fallback before it loads. */
export const LANGUAGES = ["en", "tr"] as const;
export type BriefLanguage = string;
export const DEFAULT_LANGUAGE: BriefLanguage = "en";

export const AUDIO_MODES = ["original", "user", "ai"] as const;
export type AudioMode = (typeof AUDIO_MODES)[number];

export const CONVERSION_TYPES = ["install", "purchase", "visit"] as const;
export type ConversionType = (typeof CONVERSION_TYPES)[number];

export interface User {
  user_id: number;
  full_name: string;
  email: string;
  role: Role;
  is_active: boolean;
  created_at: string;
}

export interface UserCreate {
  full_name: string;
  email: string;
  role: Role;
  password: string;
}

export interface UserPatch {
  full_name?: string;
  role?: Role;
  password?: string;
  is_active?: boolean;
}

export interface LoginResponse {
  access_token: string;
  token_type: "bearer";
  user: User;
}

export type TermMapping = Record<string, string>;

export interface Category {
  category_id: number;
  name: string;
  term_mapping: TermMapping;
  conversion_type: ConversionType;
}

export interface CategoryIn {
  name: string;
  term_mapping: TermMapping;
  conversion_type: ConversionType;
}

export interface Project {
  project_id: number;
  user_id: number;
  category_id: number;
  name: string;
  created_at: string;
  /** Version stamp: changes with any project edit, project info included. */
  updated_at?: string;
  category: Category | null;
  /** Project / product description (project info; context for the model, not a product claim). */
  description?: string | null;
  /** Confirmed facts: the only product claims (features, modes, platforms, price…) the ads may state. */
  facts?: string[] | null;
}

/** PROJECT.brand_kit.end_card: variant + replacements + copy. */
export interface EndCardKit {
  enabled?: boolean | null;
  variant?: string | null;
  layout?: string | null;
  background?: string | null;
  animation?: string | null;
  cta_style?: string | null;
  components?: Record<string, boolean> | null;
  sec?: number | null;
  tagline?: string | null;
  cta_text?: string | null;
  platforms?: string[] | null;
  background_media_id?: number | null;
}

/** PROJECT.brand_kit: fixed look, text style, end card and manual intro/outro. */
export interface BrandKit {
  style_preset?: string | null;
  text_style?: string | null;
  primary_color?: string | null;
  on_primary_color?: string | null;
  secondary_color?: string | null;
  logo_media_id?: number | null;
  intro_clip_id?: number | null;
  outro_clip_id?: number | null;
  end_card?: boolean | EndCardKit | null;
  /** Project defaults (edit_tools.json -> profiles / looks). */
  edit_profile?: string | null;
  look?: string | null;
}

export interface NamedOption {
  name: string;
  label: string;
}

export interface BrandKitOptions {
  text_styles: NamedOption[];
  end_card: {
    variants: NamedOption[];
    layouts: NamedOption[];
    backgrounds: NamedOption[];
    animations: NamedOption[];
    cta_styles: string[];
    components: string[];
    variant_components: Record<string, Record<string, boolean>>;
  };
  copy: { cta_suggestions: string[]; platform_suggestions: string[] };
  limits: { sec_min: number; sec_max: number; tagline_max_chars: number; cta_max_chars: number; platforms_max: number };
  defaults: { text_style: string; end_card_variant: string };
  /** Edit profiles and colour looks offered by the render settings. */
  edit_profiles?: { name: string; label: string; hint?: string | null }[];
  looks?: NamedOption[];
  goal_profiles?: Record<string, string>;
}

export interface BrandKitOut {
  brand_kit: BrandKit;
  presets: string[];
  defaults: { primary_color: string; on_primary_color: string; secondary_color?: string; default_preset: string };
  options: BrandKitOptions;
}

export interface BrandKitPreviewIn {
  brand_kit: BrandKit;
  kind: "text" | "end_card";
  aspect_ratio?: string;
  channel?: string;
  text?: string | null;
  text_style?: string | null;
  end_card_variant?: string | null;
}

/** POST /projects/{id}/brand-kit/preview → PNG blob (drawn by the render code). */
export async function previewBrandKit(projectId: number, body: BrandKitPreviewIn): Promise<Blob> {
  const headers: Record<string, string> = { "Content-Type": "application/json", Accept: "image/png" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`/api/projects/${projectId}/brand-kit/preview`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `Preview failed (${res.status})`;
    try {
      const j = await res.json();
      if (typeof j?.detail === "string") msg = j.detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.blob();
}

export interface ProjectIn {
  name: string;
  category_id: number;
  description?: string | null;
  facts?: string[] | null;
}

/** PATCH /projects/{id}: only the sent fields change; null clears. */
export type ProjectPatch = Partial<ProjectIn>;

export interface Voiceover {
  lang: string;
  voice: string;
}

export interface BriefIn {
  product_name: string;
  brand_name: string;
  channels: string[];
  content_types: string[];
  goal: Goal;
  new_or_expensive: boolean;
  cta_text: string;
  logo_path?: string | null;
  publish_preference?: string | null;
  audio_mode: AudioMode;
  voiceover?: Voiceover | null;
  target_sec: number;
  profile_id?: number | null;
  /** Language of all generated copy (on-screen text, headlines, voiceover, subtitles); the API defaults to "en". */
  language?: BriefLanguage;
  /** Brief purpose (all optional, empty = null): the main message, who it is for, what to avoid. */
  purpose?: string | null;
  target_audience?: string | null;
  avoid?: string | null;
}

export interface Brief extends BriefIn {
  brief_id: number;
  project_id: number;
  created_at: string;
  /** Version stamp, e.g. on the printed editor brief sheet. */
  updated_at?: string;
}

export interface SettingsSummary {
  name: string;
  version: string;
  description: string;
  item_count: number;
}

export interface SettingsItem {
  value: unknown;
  source: string;
  ref: string;
}

export interface SettingsDocument {
  version: string;
  description: string;
  items: Record<string, SettingsItem>;
  // Some servers may echo the file name; not required by the contract.
  name?: string;
}

export interface Health {
  status: string;
  db: boolean;
  redis: boolean;
}

// ---------------------------------------------------------------------------
// Token storage
// ---------------------------------------------------------------------------

const TOKEN_KEY = "mis492.token";

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string): void {
  try {
    window.localStorage.setItem(TOKEN_KEY, token);
  } catch {
    /* storage unavailable: session will not persist */
  }
}

export function clearToken(): void {
  try {
    window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* ignore */
  }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

interface ValidationIssue {
  loc?: (string | number)[];
  msg?: string;
}

/** Turkish labels of the brief / project context fields, for their 422 limit messages. */
const FIELD_TR: Record<string, string> = {
  purpose: "Amaç / ana mesaj",
  target_audience: "Hedef kitle",
  avoid: "Kaçınılacaklar",
  description: "Proje / ürün açıklaması",
  facts: "Doğrulanmış bilgiler",
};

/** Limit messages of p1_brief/schemas.py (clean_text, clean_facts) in Turkish; anything else unchanged. */
function trValidation(field: string, msg: string): string {
  const m = msg.replace(/^Value error, /, "");
  let r: RegExpMatchArray | null;
  if ((r = m.match(/^at most (\d+) characters$/))) return `en fazla ${r[1]} karakter olabilir`;
  if ((r = m.match(/^at most (\d+) facts$/))) return `en fazla ${r[1]} bilgi girilebilir`;
  if ((r = m.match(/^a fact has at most (\d+) characters \(fact (\d+)\)$/)))
    return `${r[2]}. bilgi en fazla ${r[1]} karakter olabilir`;
  return FIELD_TR[field] ? m : msg;
}

/** Turn FastAPI's `detail` (string, or a list of validation issues) into readable text. */
function formatDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.length > 0) return detail;
  if (Array.isArray(detail)) {
    const parts = (detail as ValidationIssue[]).map((issue) => {
      const path = (issue.loc ?? []).filter((p) => p !== "body");
      const field = String(path[0] ?? "");
      if (path.length === 1 && FIELD_TR[field]) return `${FIELD_TR[field]}: ${trValidation(field, issue.msg ?? "")}`;
      const loc = path.join(".");
      return loc ? `${loc}: ${issue.msg ?? "invalid"}` : (issue.msg ?? "invalid");
    });
    if (parts.length > 0) return parts.join("; ");
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  return fallback;
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.detail;
  if (err instanceof Error) return err.message;
  return String(err);
}

// ---------------------------------------------------------------------------
// Core request
// ---------------------------------------------------------------------------

type Method = "GET" | "POST" | "PATCH" | "PUT" | "DELETE";

interface RequestOptions {
  /** Do not redirect to /login on 401 (used by the login call itself). */
  noAuthRedirect?: boolean;
}

export async function request<T>(method: Method, path: string, body?: unknown, opts: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";

  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, "Cannot reach the API server.");
  }

  if (res.status === 401 && !opts.noAuthRedirect) {
    clearToken();
    if (typeof window !== "undefined" && window.location.pathname !== "/login") {
      window.location.assign("/login");
    }
    throw new ApiError(401, "Session expired. Please sign in again.");
  }

  if (res.status === 204) return undefined as T;

  const text = await res.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!res.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data ? (data as { detail: unknown }).detail : data;
    throw new ApiError(res.status, formatDetail(detail, `${res.status} ${res.statusText}`));
  }
  return data as T;
}

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

export const api = {
  health: () => request<Health>("GET", "/health"),

  // auth (UC27)
  login: (email: string, password: string) =>
    request<LoginResponse>("POST", "/auth/login", { email, password }, { noAuthRedirect: true }),
  me: () => request<User>("GET", "/auth/me"),

  // users (UC27, admin)
  listUsers: () => request<User[]>("GET", "/users"),
  createUser: (body: UserCreate) => request<User>("POST", "/users", body),
  updateUser: (userId: number, body: UserPatch) => request<User>("PATCH", `/users/${userId}`, body),

  // categories
  listCategories: () => request<Category[]>("GET", "/categories"),
  createCategory: (body: CategoryIn) => request<Category>("POST", "/categories", body),
  updateCategory: (categoryId: number, body: Partial<CategoryIn>) =>
    request<Category>("PATCH", `/categories/${categoryId}`, body),

  // projects
  listProjects: () => request<Project[]>("GET", "/projects"),
  createProject: (body: ProjectIn) => request<Project>("POST", "/projects", body),
  getProject: (projectId: number) => request<Project>("GET", `/projects/${projectId}`),
  updateProject: (projectId: number, body: ProjectPatch) => request<Project>("PATCH", `/projects/${projectId}`, body),
  getBrandKit: (projectId: number) => request<BrandKitOut>("GET", `/projects/${projectId}/brand-kit`),
  putBrandKit: (projectId: number, body: BrandKit) =>
    request<BrandKitOut>("PUT", `/projects/${projectId}/brand-kit`, body),

  // briefs (UC01)
  listBriefs: (projectId: number) => request<Brief[]>("GET", `/projects/${projectId}/briefs`),
  createBrief: (projectId: number, body: BriefIn) => request<Brief>("POST", `/projects/${projectId}/briefs`, body),
  getBrief: (briefId: number) => request<Brief>("GET", `/briefs/${briefId}`),
  updateBrief: (briefId: number, body: Partial<BriefIn>) => request<Brief>("PATCH", `/briefs/${briefId}`, body),

  // settings (UC28, D8)
  listSettings: () => request<SettingsSummary[]>("GET", "/settings"),
  getSettings: (name: string) => request<SettingsDocument>("GET", `/settings/${encodeURIComponent(name)}`),
  putSettings: (name: string, doc: unknown) =>
    request<SettingsDocument>("PUT", `/settings/${encodeURIComponent(name)}`, doc),
};

// ---------------------------------------------------------------------------
// Media library (UC02 upload, UC03 rights, UC04 analysis, UC05 library report)
// ---------------------------------------------------------------------------

export const MEDIA_TYPES = ["video", "photo", "logo"] as const;
export type MediaType = (typeof MEDIA_TYPES)[number];

export type ProcessingStatus = "uploaded" | "processing" | "ready" | "failed";

export const FEATURES = [
  "technical_quality",
  "aesthetics",
  "product_clarity",
  "brand_visibility",
  "attention",
  "emotion",
  "human_presence",
  "information_value",
] as const;
export type Feature = (typeof FEATURES)[number];

export const CLIP_ROLES = ["hook", "establishing", "feature", "usage", "climax", "closing"] as const;
export type ClipRole = (typeof CLIP_ROLES)[number];

export interface Media {
  media_id: number;
  project_id: number;
  type: MediaType | string;
  original_filename: string | null;
  duration_sec: number | null;
  frame_rate: number | null;
  resolution: string | null;
  rights_cleared: boolean;
  processing_status: ProcessingStatus | string;
  processing_error: string | null;
  has_proxy: boolean;
  shot_count: number;
  clip_count: number;
  created_at: string;
  /** Stage progress and cost; absent until the backend writes them. */
  progress?: MediaProgress | null;
  /** absent (not just null) while the backend has no exclusion support */
  exclusions?: MediaExclusion[] | null;
  processing_progress?: ProcessingProgress | null;
  cost?: MediaCost | null;
}

export interface ShotRow {
  shot_id: number;
  order_index: number;
  start_time: number;
  end_time: number;
}

export interface AnalysisSegment {
  index: number;
  start: number;
  end: number;
  shots: number;
  provider: string;
  model: string;
  input_mode: string;
  correction_rounds: number;
  unresolved_errors: number;
  errors?: unknown;
}

export interface AnalysisSummary {
  segments: AnalysisSegment[];
  dropped: ({ reason: string } & Record<string, unknown>)[];
  included: number;
  excluded: number;
}

export interface MediaDetail extends Media {
  shots: ShotRow[];
  beats: number[];
  analysis_summary: AnalysisSummary | null;
}

// Upload limits, stage progress, rejection report, cost per media.
// Progress, report and cost are written by the analysis pipeline; every field is
// optional so the panel shows "not measured yet" until the backend provides it.

export interface UploadLimits {
  version: string;
  video_max_size_mb: number;
  video_max_duration_sec: number;
  video_long_warning_sec: number;
  image_max_size_mb: number;
  sources: Record<string, string>;
}

export type StageStatus = "pending" | "running" | "done" | "failed" | "skipped" | string;

export interface MediaStage {
  key: string;
  status: StageStatus;
  done?: number | null;
  total?: number | null;
  unit?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
}

export interface MediaProgress {
  stage?: string | null;
  updated_at?: string | null;
  stages?: MediaStage[];
}

/**
 * Exclusion span of a media (MEDIA.exclusions; R9, KVKK): footage that never reaches the library or
 * a plan. source "user" = entered in the panel (PUT replaces them all), "model" = found by the screen-content check
 * (read-only here).
 */
export interface MediaExclusion {
  start: number;
  end: number;
  reason: string;
  source?: "user" | "model" | string;
  note?: string | null;
  /** epoch seconds */
  at?: number | null;
  user_id?: number | null;
  rules?: string | null;
}

export interface MediaExclusionIn {
  start: number;
  end: number;
  reason: string;
  note?: string | null;
}

/** MEDIA.processing_progress as the backend writes it (p2_preprocess/progress.py). */
export interface ProgressSegment {
  index: number;
  start: number;
  end: number;
  windows?: number | null;
  /** "error": the model call failed; resume retries it */
  status: "pending" | "running" | "done" | "error" | "failed" | string;
  clips?: number | null;
  cost_usd?: number | null;
  attempts?: number | null;
  error?: string | null;
}

export interface ProcessingProgress {
  run_id?: string;
  stage?: "preprocess" | "analysis" | "finish" | "done" | "failed" | "paused" | "held" | string;
  segments?: ProgressSegment[];
  done?: number;
  total?: number;
  cost_usd?: number | null;
  cost_base_usd?: number | null;
  cost_cap_usd?: number | null;
  unpriced_calls?: number | null;
  /** stage that stopped a failed run */
  failed_stage?: string | null;
  /** cost per model pass of the run */
  cost_by_pass?: Record<string, number | null> | null;
  /** third-party screen-content check: requests, checked, found, failed (incomplete -> those clips stay excluded) */
  screen_check?: { segments?: number; checked?: number; yes?: number; failed?: number } | null;
  message?: string | null;
  started_at?: number | string | null;
  updated_at?: number | string | null;
}

export interface MediaCost {
  spent_usd?: number | null;
  estimate_usd?: number | null;
  cap_usd?: number | null;
  calls?: number | null;
  basis?: string | null;
}

export interface QualityCheck {
  measure: string;
  value: number | null;
  threshold: number | null;
  op?: string | null;
  unit?: string | null;
  source?: string | null;
}

/**
 * One rejected stretch of footage (p2_preprocess/quality.py). Their rows carry one measurement each
 * (measure/value/threshold/rule/source); a `checks` list is accepted too.
 */
export interface RejectedWindow {
  start: number;
  end: number;
  shot_index?: number | null;
  reason: string;
  stage?: string | null;
  measure?: string | null;
  value?: number | null;
  /** most extreme value inside the window, when it differs from the typical one */
  worst?: number | null;
  threshold?: number | null;
  /** human text, e.g. "jitter >= 0.03 for >= 1.5 s" */
  rule?: string | null;
  source?: string | null;
  settings?: string | null;
  /** set on manual exclusion rows */
  exclusion_id?: number | string | null;
  note?: string | null;
  /** other reasons that also hold for this window */
  also?: string[] | null;
  /** blur: absolute sharpness next to the relative measure */
  sharp?: number | null;
  checks?: QualityCheck[];
}

export interface QualityReport {
  media_id: number;
  settings?: string | null;
  duration_sec?: number | null;
  /** keys are optional: duration, rejected_sec, usable_sec, by_reason (seconds per reason), spans, leftovers_sec */
  summary?: {
    duration?: number;
    rejected_sec?: number;
    usable_sec?: number;
    leftovers_sec?: number;
    spans?: number;
    by_reason?: Record<string, number>;
    [key: string]: unknown;
  };
  rejected: RejectedWindow[];
  leftovers?: unknown[];
  usable_spans?: { shot?: number; start: number; end: number }[];
  detectors?: Record<string, [number, number][]>;
  sharp_media_median?: number | null;
}


export interface MediaImportIn {
  inbox_path: string;
  type: MediaType;
  rights_cleared: boolean;
}

export interface ClipTags {
  scale?: string;
  camera?: string;
  direction?: string;
  product_position?: string;
  product_part?: string;
  setting?: string;
  [key: string]: unknown;
}

export interface ClipSummary {
  clip_id: number;
  media_id: number;
  shot_id: number;
  start_time: number;
  end_time: number;
  duration: number;
  description: string | null;
  tags: ClipTags | null;
  hook_types: Record<string, string> | null;
  feature_scores: Partial<Record<Feature, number>> | null;
  role_scores: Record<string, number>;
  best_role: string | null;
  library_status: "included" | "excluded" | string;
  exclusion_reason: string | null;
  model_version: string | null;
}

export interface LibrarySummary {
  clips: number;
  included: number;
  excluded: number;
  excluded_by_reason: Record<string, number>;
  media: number;
}

export interface LibraryReport {
  summary: LibrarySummary;
  goal: string | null;
  brief_id: number | null;
  dominant_hook_type: string | null;
  clips: ClipSummary[];
}

export interface LibraryQuery {
  status?: "all" | "included" | "excluded";
  role?: string;
  min_role_score?: number;
}

export interface FeatureTrace {
  score: number;
  steps: string[];
  inputs: Record<string, unknown>;
  source: string;
  ref: string;
}

export interface RoleTerm {
  feature: string;
  weight: number;
  value: number;
  note?: string;
}

export interface RoleTrace {
  score: number;
  terms: RoleTerm[];
  steps: string[];
  sources: string[];
}

export interface ClipDetail extends ClipSummary {
  shot_order_index: number;
  indicator_responses: Record<string, string>;
  rationales: Record<string, { text: string; at_sec: number }>;
  feature_trace: Record<string, FeatureTrace>;
  quality_gate: { included: boolean; reason: string | null; source: unknown };
  role_trace: Record<string, RoleTrace>;
  analysis_meta: Record<string, unknown>;
  rules_now: Record<string, string | null>;
  rules_used: Record<string, string | null>;
  needs_rescore: boolean;
}

/** Multipart upload with progress (XHR: fetch has no upload progress). */
export function uploadMultipart<T>(path: string, form: FormData, onProgress?: (fraction: number) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api${path}`);
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.setRequestHeader("Accept", "application/json");
    if (onProgress) {
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(e.loaded / e.total);
      };
    }
    xhr.onerror = () => reject(new ApiError(0, "Cannot reach the API server."));
    xhr.onload = () => {
      let data: unknown = null;
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        data = xhr.responseText;
      }
      if (xhr.status === 401) {
        clearToken();
        window.location.assign("/login");
        reject(new ApiError(401, "Session expired. Please sign in again."));
        return;
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        const detail =
          data && typeof data === "object" && "detail" in data ? (data as { detail: unknown }).detail : data;
        reject(new ApiError(xhr.status, formatDetail(detail, `${xhr.status} ${xhr.statusText}`)));
        return;
      }
      resolve(data as T);
    };
    xhr.send(form);
  });
}

export function query(params: Record<string, string | number | undefined | null>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

export const mediaApi = {
  // UC02 / UC03
  upload: (
    projectId: number,
    file: File,
    type: MediaType,
    rightsCleared: boolean,
    onProgress?: (fraction: number) => void,
  ) => {
    const form = new FormData();
    form.append("file", file);
    form.append("type", type);
    form.append("rights_cleared", rightsCleared ? "true" : "false");
    return uploadMultipart<Media>(`/projects/${projectId}/media`, form, onProgress);
  },
  importFromInbox: (projectId: number, body: MediaImportIn) =>
    request<Media>("POST", `/projects/${projectId}/media/import`, body),
  list: (projectId: number) => request<Media[]>("GET", `/projects/${projectId}/media`),
  get: (mediaId: number) => request<MediaDetail>("GET", `/media/${mediaId}`),
  setRights: (mediaId: number, rightsCleared: boolean) =>
    request<Media>("PATCH", `/media/${mediaId}/rights`, { rights_cleared: rightsCleared }),
  analyze: (mediaId: number) => request<Media>("POST", `/media/${mediaId}/analyze`),
  /** Continue a paused/failed run where it stopped (finished requests are not repeated). */
  resume: (mediaId: number) => request<Media>("POST", `/media/${mediaId}/resume`),
  limits: () => request<UploadLimits>("GET", `/media-limits`),
  /** Replaces the user's exclusion spans (model spans stay); clips are re-gated at once. */
  setExclusions: (mediaId: number, spans: MediaExclusionIn[]) =>
    request<Media>("PUT", `/media/${mediaId}/exclusions`, spans),
  /** Rejection report; 404 until the analysis stores it for this media. */
  qualityReport: (mediaId: number) => request<QualityReport>("GET", `/media/${mediaId}/quality-report`),
  remove: (mediaId: number) => request<void>("DELETE", `/media/${mediaId}`),

  // Signed, project-scoped token for <video>/<img> URLs (they cannot send a Bearer header).
  mediaToken: (projectId: number) => request<{ token: string }>("GET", `/projects/${projectId}/media-token`),
  fileUrl: (mediaId: number, token: string, kind: "proxy" | "original" = "proxy") =>
    `/api/media/${mediaId}/file${query({ t: token, kind })}`,
  thumbUrl: (clipId: number, token: string) => `/api/clips/${clipId}/thumb${query({ t: token })}`,

  // UC05
  library: (projectId: number, q: LibraryQuery = {}) =>
    request<LibraryReport>(
      "GET",
      `/projects/${projectId}/library${query({ status: q.status, role: q.role, min_role_score: q.min_role_score })}`,
    ),
  clip: (clipId: number) => request<ClipDetail>("GET", `/clips/${clipId}`),
  rescore: (projectId: number) => request<{ rescored: number }>("POST", `/projects/${projectId}/library/rescore`),
};

// ---------------------------------------------------------------------------
// References (UC15 competitors/references, UC17 analysis + profiles, UC18 approval,
// UC19 own winners, UC20 metrics). DFD 7.0 / 9.0, store D6.
// ---------------------------------------------------------------------------

export const REF_PLATFORMS = ["reddit", "x", "meta_ad_library"] as const;
export type RefPlatform = (typeof REF_PLATFORMS)[number];

/** Signals the T3.5 success score reads per platform (mirrors config/settings/references.json). */
export const SUCCESS_SIGNALS: Record<string, string[]> = {
  reddit: ["score_growth_24h", "score_vs_subreddit_hour_median"],
  x: ["engagement_vs_account_median"],
  meta_ad_library: ["days_active"],
};
/** Separate labels: shown next to the score, not part of it. */
export const SEPARATE_LABELS: Record<string, string[]> = { meta_ad_library: ["same_creative_ads"] };

export interface CompetitorIn {
  brand_name: string;
  product_name?: string | null;
  meta_page_ids: string[];
  subreddits: string[];
  x_accounts: string[];
}

export interface Competitor extends CompetitorIn {
  competitor_id: number;
  project_id: number;
}

export interface CollectPlatformResult {
  status: "disabled" | "ok" | "error" | string;
  created?: number;
  updated?: number;
  message?: string;
}

export interface CollectResult {
  platforms: Record<string, CollectPlatformResult>;
}

export interface Rationale {
  text: string;
  at_sec: number;
}

export interface PerceptualSummary {
  summary?: string;
  dominant_hook_type?: string | null;
  slot_durations?: number[];
  rationales?: Record<string, Rationale>;
  shots?: { shot: number; start: number; end: number; role: string }[];
  duration_sec?: number;
  [key: string]: unknown;
}

export interface SuccessTerm {
  signal: string;
  weight: number;
  value?: number | null;
  percentile?: number | null;
  group?: unknown;
  group_size?: number | null;
  missing?: boolean;
}

export interface SuccessExplanation {
  score: number | null;
  is_successful: boolean;
  terms: SuccessTerm[];
  steps: string[];
  source: unknown;
  labels?: Record<string, unknown>;
  rules?: unknown;
}

export interface WinnerExplanation {
  post_id: string;
  type: string;
  metric: string;
  value: number | null;
  group: unknown;
  eligible: boolean;
  is_winner: boolean;
  reason: string;
  source: unknown;
  import?: unknown;
}

export type AnalysisStatus = "queued" | "processing" | "ready" | "failed";

export interface Reference {
  reference_id: number;
  project_id: number;
  competitor_id: number | null;
  competitor_brand: string | null;
  creative_id: number | null;
  profile_id: number | null;
  platform: string;
  source_type: "competitor" | "winner" | string;
  has_media: boolean;
  content_type: string | null;
  posted_at: string | null;
  external_id: string | null;
  source_url: string | null;
  success_score: number | null;
  is_successful: boolean;
  role_sequence: string[] | null;
  hook_types: Record<string, string> | null;
  dominant_emotion: string | null;
  cuts_per_10s: number | null;
  music_bpm: number | null;
  perceptual_summary: PerceptualSummary | null;
  model_version: string | null;
  analysis_status: AnalysisStatus | string | null;
  analysis_error: string | null;
  success: SuccessExplanation | null;
  winner: WinnerExplanation | null;
  created_at: string;
}

export interface ReferenceMetric {
  metric_id: number;
  timestamp: string;
  signal: string;
  value: number;
}

export interface ReferenceDetail extends Reference {
  metrics: ReferenceMetric[];
  analysis_meta: Record<string, unknown>;
}

export interface ReferenceCreate {
  competitor_id: number;
  platform: RefPlatform;
  content_type?: string;
  posted_at?: string;
  source_url?: string;
  internal_use_ack: boolean;
  file?: File | null;
}

export interface MetricIn {
  signal: string;
  value: number;
  timestamp?: string;
}

export interface OwnMetricsRow {
  post_id: string;
  type: string;
  metric: string;
  value: number | null;
  group: unknown;
  eligible: boolean;
  is_winner: boolean;
  reason: string;
}

export interface OwnMetricsResult {
  posts: number;
  winners: number;
  reference_ids: number[];
  rows: OwnMetricsRow[];
  raw_file: string;
}

export const APPROVAL_STATUSES = ["candidate", "approved", "rejected"] as const;
export type ApprovalStatus = (typeof APPROVAL_STATUSES)[number];

export interface Profile {
  profile_id: number;
  category_id: number;
  name: string | null;
  role_sequence: string[] | null;
  slot_durations: number[] | null;
  cut_frequency: number | null;
  dominant_hook_type: string | null;
  dominant_emotion: string | null;
  music_tempo: number | null;
  audio_profile: unknown;
  summary_sentence: string | null;
  approval_status: ApprovalStatus | string;
  model_version: string | null;
  updated_at: string | null;
}

export interface ProfileDetail extends Profile {
  references: Reference[];
}

export interface ProfileSuggestResult {
  category_id: number;
  candidates: Profile[];
  min_references: number;
}

function fileForm(file: File): FormData {
  const form = new FormData();
  form.append("file", file);
  return form;
}

export const refApi = {
  // UC15 competitors
  listCompetitors: (projectId: number) => request<Competitor[]>("GET", `/projects/${projectId}/competitors`),
  createCompetitor: (projectId: number, body: CompetitorIn) =>
    request<Competitor>("POST", `/projects/${projectId}/competitors`, body),
  updateCompetitor: (competitorId: number, body: Partial<CompetitorIn>) =>
    request<Competitor>("PATCH", `/competitors/${competitorId}`, body),
  deleteCompetitor: (competitorId: number) => request<void>("DELETE", `/competitors/${competitorId}`),
  collect: (competitorId: number) => request<CollectResult>("POST", `/competitors/${competitorId}/collect`),

  // UC15 references (added manually by the user; the system does not scrape)
  createReference: (projectId: number, body: ReferenceCreate, onProgress?: (fraction: number) => void) => {
    const form = new FormData();
    form.append("competitor_id", String(body.competitor_id));
    form.append("platform", body.platform);
    if (body.content_type) form.append("content_type", body.content_type);
    if (body.posted_at) form.append("posted_at", body.posted_at);
    if (body.source_url) form.append("source_url", body.source_url);
    form.append("internal_use_ack", body.internal_use_ack ? "true" : "false");
    if (body.file) form.append("file", body.file);
    return uploadMultipart<Reference>(`/projects/${projectId}/references`, form, onProgress);
  },
  uploadMedia: (referenceId: number, file: File, onProgress?: (fraction: number) => void) =>
    uploadMultipart<Reference>(`/references/${referenceId}/media`, fileForm(file), onProgress),
  list: (projectId: number, sourceType: "all" | "competitor" | "winner" = "all") =>
    request<Reference[]>("GET", `/projects/${projectId}/references${query({ source_type: sourceType })}`),
  get: (referenceId: number) => request<ReferenceDetail>("GET", `/references/${referenceId}`),
  remove: (referenceId: number) => request<void>("DELETE", `/references/${referenceId}`),
  analyze: (referenceId: number) => request<Reference>("POST", `/references/${referenceId}/analyze`),
  fileUrl: (referenceId: number, token: string) => `/api/references/${referenceId}/file${query({ t: token })}`,

  // UC20 metrics + T3.5 success score
  addMetrics: (referenceId: number, metrics: MetricIn[]) =>
    request<ReferenceDetail>("POST", `/references/${referenceId}/metrics`, metrics),
  importMetricsCsv: (projectId: number, file: File) =>
    uploadMultipart<{ imported: number }>(`/projects/${projectId}/references/metrics-csv`, fileForm(file)),
  score: () => request<{ scored: number; successful: number; threshold: number }>("POST", "/references/score"),

  // UC19 own winners
  importOwnMetrics: (projectId: number, file: File) =>
    uploadMultipart<OwnMetricsResult>(`/projects/${projectId}/own-metrics`, fileForm(file)),

  // UC17 / UC18 profiles
  suggestProfiles: (projectId: number) =>
    request<ProfileSuggestResult>("POST", `/projects/${projectId}/profiles/suggest`),
  listProfiles: (q: { category_id?: number; status?: string } = {}) =>
    request<Profile[]>("GET", `/profiles${query({ category_id: q.category_id, status: q.status })}`),
  getProfile: (profileId: number) => request<ProfileDetail>("GET", `/profiles/${profileId}`),
  setProfileStatus: (profileId: number, approval_status: ApprovalStatus) =>
    request<ProfileDetail>("PATCH", `/profiles/${profileId}`, { approval_status }),
};
