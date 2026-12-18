// Evaluation API client. Researcher screens use the app session
// (Bearer token); participant screens use only the signed link token in the URL and never the app session.

import { ApiError, clearToken, errorMessage, getToken } from "./api";

export { errorMessage };

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type SampleKind = "rq1" | "rq2";
export type SampleStatus = "draft" | "open" | "closed";
export type QuestionScale = "binary" | "ordinal3" | "nominal";

export interface SettingItem {
  value: unknown;
  source: string;
  ref: string;
}

export interface EvalSettings {
  version: string;
  items: Record<string, SettingItem>;
}

export interface Eligibility {
  clips: Record<string, Record<string, number>>;
  references: Record<string, Record<string, number>>;
  required: { clips: number; references: number };
  settings_version: string;
}

export interface SampleListRow {
  sample_id: number;
  kind: SampleKind;
  name: string;
  status: SampleStatus;
  seed: number;
  created_at: string;
  units: number;
  participants: number;
}

export interface ParticipantRow {
  participant_id: number;
  code: string;
  role: "coder" | "rater";
  active: boolean;
  consented_at: string | null;
  done: number;
  total: number;
}

export interface SampleItemRow {
  uid: string;
  item_type: "clip" | "reference";
  category: string;
  clip_id: number | null;
  reference_id: number | null;
  model_version: string | null;
  instruction_version: string | null;
}

export interface EditRow {
  edit_id: number;
  uid: string;
  brief_id: number;
  kind: "auto" | "manual";
  creative_id: number | null;
  category: string;
  production_seconds: number;
  timing_meta: Record<string, unknown>;
  editor_code: string | null;
  blind_status: "pending" | "processing" | "ready" | "failed";
  blind_error: string | null;
  notes: string | null;
}

export interface SampleDetail {
  sample_id: number;
  kind: SampleKind;
  name: string;
  status: SampleStatus;
  seed: number;
  settings_version: string;
  created_at: string;
  notes: string | null;
  participants: ParticipantRow[];
  items?: SampleItemRow[];
  edits?: EditRow[];
  config: Record<string, unknown>;
}

export interface Rq1Create {
  name: string;
  seed?: number | null;
  category_ids?: number[] | null;
  clip_model_version?: string | null;
  reference_model_version?: string | null;
  n_clips?: number | null;
  n_references?: number | null;
  notes?: string | null;
}

export interface ParticipantLink {
  participant_id: number;
  code: string;
  token: string;
  path: string;
}

export interface BriefOption {
  brief_id: number;
  project_id: number;
  project_name: string;
  category: string;
  product_name: string;
  brand_name: string;
  creatives: { creative_id: number; approval_status: string; has_file: boolean; created_at: string }[];
}

export interface Disagreement {
  indicator: string;
  unit: number;
  text: string | null;
  options: string[];
  answers: Record<string, string>;
  consensus: string | null;
  note: string | null;
}

export interface MediaWindow {
  path: string;
  start?: number | null;
  end?: number | null;
  shots?: { shot: number; start: number; end: number }[] | null;
}

export interface ConsensusItem {
  uid: string;
  item_type: "clip" | "reference";
  category: string;
  context: Record<string, unknown>;
  media: MediaWindow;
  disagreements: Disagreement[];
}

export interface ConsensusView {
  coders: string[];
  items: ConsensusItem[];
  summary: { items_coded_by_both: number; disagreements: number; resolved: number };
}

export interface Rq1Row {
  category: string;
  item_type: "clip" | "reference";
  indicator: string;
  group: string;
  scale: QuestionScale;
  measure: string;
  n_intercoder: number;
  agreement_intercoder: number | null;
  kappa_intercoder: number | null;
  n_model: number;
  agreement_model: number | null;
  kappa_model: number | null;
  kappa_model_ci_low: number | null;
  kappa_model_ci_high: number | null;
  majority_option?: string | null;
  prevalence_consensus?: number | null;
  prevalence_model?: number | null;
  pabak_intercoder?: number | null;
  pabak_model?: number | null;
  meets_target: boolean | null;
  band: string | null;
}

export interface Rq1Summary {
  category: string;
  indicators: number;
  evaluable: number;
  meeting_target: number;
  median_kappa_model: number | null;
  median_kappa_intercoder: number | null;
}

export interface Rq1Analysis {
  sample_id: number;
  kind: "rq1";
  target: number;
  coders: string[];
  items: number;
  coding_progress: Record<string, number>;
  pending_consensus_units: number;
  rows: Rq1Row[];
  summary: Rq1Summary[];
  meta: Record<string, unknown>;
  notes: string[];
}

export interface NonInferiority {
  n: number;
  mean_new: number;
  mean_ref: number;
  mean_diff: number;
  sd_diff: number;
  margin: number;
  alpha: number;
  t: number;
  df: number;
  p: number;
  ci_level: number;
  ci_low: number;
  ci_high: number;
  verdict: "non_inferior" | "inconclusive";
}

export interface Rq2Result {
  category: string;
  briefs: number;
  primary: boolean;
  mean_auto: number | null;
  mean_manual: number | null;
  noninferiority: NonInferiority | null;
  median_auto_seconds: number | null;
  median_manual_seconds: number | null;
  ratio_auto_to_manual: number | null;
}

export interface Rq2Pair {
  brief_id: number;
  category: string;
  auto_mean: number | null;
  manual_mean: number | null;
  diff: number | null;
  auto_n: number;
  manual_n: number;
  auto_seconds: number | null;
  manual_seconds: number | null;
}

export interface Rq2Analysis {
  sample_id: number;
  kind: "rq2";
  margin: number;
  alpha: number;
  pairs: Rq2Pair[];
  results: Rq2Result[];
  icc: { form: string; raters_complete: number; raters: number; edits: number; values: Record<string, number> | null };
  rating_progress: Record<string, number>;
  meta: Record<string, unknown>;
  notes: string[];
}

export type Analysis = Rq1Analysis | Rq2Analysis;

// participant side
export interface Question {
  key: string;
  group: string;
  text: string;
  options: string[];
  scale: QuestionScale;
  per_shot: boolean;
}

export interface RatingScale {
  min: number;
  max: number;
  question: string;
  anchors: Record<string, string>;
}

export interface ParticipantSession {
  code: string;
  role: "coder" | "rater";
  status: SampleStatus;
  consented: boolean;
  consent: { version: string; text: string; declaration: string };
  progress: { done: number; total: number };
  scale?: RatingScale;
}

export interface CodingItem {
  uid: string;
  position: number;
  total: number;
  item_type: "clip" | "reference";
  context: Record<string, unknown>;
  media: MediaWindow;
  questions: Question[];
  protocol: string;
  answers: Record<string, string>;
  shot_roles: Record<string, string>;
  done: boolean;
}

export interface RatingItem {
  uid: string;
  position: number;
  total: number;
  media: MediaWindow;
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

type Method = "GET" | "POST" | "PATCH" | "PUT" | "DELETE";

function detailText(data: unknown, fallback: string): string {
  const detail = data && typeof data === "object" && "detail" in data ? (data as { detail: unknown }).detail : data;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : JSON.stringify(d)))
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    const o = detail as Record<string, unknown>;
    const rest = Object.entries(o).filter(([k]) => k !== "message");
    const msg = typeof o.message === "string" ? o.message : "";
    return [msg, ...rest.map(([k, v]) => `${k}: ${JSON.stringify(v)}`)].filter(Boolean).join("\n") || fallback;
  }
  return fallback;
}

async function call<T>(method: Method, path: string, body: unknown, auth: boolean): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (auth) {
    const token = getToken();
    if (token) headers.Authorization = `Bearer ${token}`;
  }
  const isForm = typeof FormData !== "undefined" && body instanceof FormData;
  if (body !== undefined && !isForm) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : isForm ? (body as FormData) : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, "Cannot reach the API server.");
  }
  if (auth && res.status === 401) {
    clearToken();
    if (typeof window !== "undefined" && window.location.pathname !== "/login") window.location.assign("/login");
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
  if (!res.ok) throw new ApiError(res.status, detailText(data, `${res.status} ${res.statusText}`));
  return data as T;
}

const admin = <T>(method: Method, path: string, body?: unknown) => call<T>(method, path, body, true);
const open = <T>(method: Method, path: string, body?: unknown) => call<T>(method, path, body, false);

/** Download an authenticated CSV export as a file. */
async function downloadCsv(sampleId: number, table: string): Promise<void> {
  const token = getToken();
  const res = await fetch(`/api/evaluation/samples/${sampleId}/export/${table}.csv`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    cache: "no-store",
  });
  if (!res.ok) throw new ApiError(res.status, `export failed (${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `sample${sampleId}_${table}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export const evalApi = {
  settings: () => admin<EvalSettings>("GET", "/evaluation/settings"),
  eligibility: () => admin<Eligibility>("GET", "/evaluation/eligibility"),
  listSamples: () => admin<SampleListRow[]>("GET", "/evaluation/samples"),
  createRq1: (body: Rq1Create) => admin<SampleDetail>("POST", "/evaluation/samples/rq1", body),
  createRq2: (body: { name: string; seed?: number | null; notes?: string | null }) =>
    admin<SampleDetail>("POST", "/evaluation/samples/rq2", body),
  getSample: (id: number) => admin<SampleDetail>("GET", `/evaluation/samples/${id}`),
  setStatus: (id: number, status: "open" | "closed") =>
    admin<SampleDetail>("PATCH", `/evaluation/samples/${id}`, { status }),
  deleteSample: (id: number) => admin<void>("DELETE", `/evaluation/samples/${id}`),
  lock: (id: number, acceptSizeDeviation: boolean) =>
    admin<SampleDetail>("POST", `/evaluation/samples/${id}/lock`, { accept_size_deviation: acceptSizeDeviation }),
  mediaToken: (id: number) => admin<{ token: string }>("GET", `/evaluation/samples/${id}/media-token`),
  addParticipants: (id: number, count: number) =>
    admin<ParticipantLink[]>("POST", `/evaluation/samples/${id}/participants`, { count }),
  participantLink: (pid: number) => admin<ParticipantLink>("GET", `/evaluation/participants/${pid}/link`),
  setParticipantActive: (pid: number, active: boolean) =>
    admin<ParticipantLink | { participant_id: number; active: false }>(
      "POST",
      `/evaluation/participants/${pid}/active`,
      { active },
    ),
  briefs: () => admin<BriefOption[]>("GET", "/evaluation/briefs"),
  addAutoEdit: (
    id: number,
    body: { brief_id: number; creative_id: number; production_seconds?: number | null; timing_note?: string; notes?: string },
  ) => admin<{ edit_id: number }>("POST", `/evaluation/samples/${id}/edits/auto`, body),
  addManualEdit: (
    id: number,
    v: { brief_id: number; production_seconds: number; editor_code?: string; timing_note?: string; notes?: string; file: File },
  ) => {
    const form = new FormData();
    form.append("brief_id", String(v.brief_id));
    form.append("production_seconds", String(v.production_seconds));
    if (v.editor_code) form.append("editor_code", v.editor_code);
    if (v.timing_note) form.append("timing_note", v.timing_note);
    if (v.notes) form.append("notes", v.notes);
    form.append("file", v.file);
    return admin<{ edit_id: number }>("POST", `/evaluation/samples/${id}/edits/manual`, form);
  },
  deleteEdit: (editId: number) => admin<void>("DELETE", `/evaluation/edits/${editId}`),
  retryBlind: (editId: number) => admin<{ blind_status: string }>("POST", `/evaluation/edits/${editId}/blind`),
  consensus: (id: number) => admin<ConsensusView>("GET", `/evaluation/samples/${id}/consensus`),
  setConsensus: (id: number, body: { uid: string; indicator: string; unit: number; answer: string; note?: string }) =>
    admin<{ answer: string }>("PUT", `/evaluation/samples/${id}/consensus`, body),
  analysis: (id: number, ci = true) => admin<Analysis>("GET", `/evaluation/samples/${id}/analysis?ci=${ci}`),
  downloadCsv,
  mediaUrl: (path: string, token: string) => `${path}?t=${encodeURIComponent(token)}`,

  // participant (signed link; no app session)
  session: (token: string) => open<ParticipantSession>("GET", `/eval/p/${token}`),
  consent: (token: string, accept: boolean, declaration: boolean) =>
    open<ParticipantSession>("POST", `/eval/p/${token}/consent`, { accept, declaration }),
  next: <T extends CodingItem | RatingItem>(token: string) =>
    open<{ done: boolean; item: T | null }>("GET", `/eval/p/${token}/next`),
  coderItems: (token: string) => open<{ uid: string; position: number; done: boolean }[]>("GET", `/eval/p/${token}/items`),
  coderItem: (token: string, uid: string) => open<CodingItem>("GET", `/eval/p/${token}/items/${uid}`),
  saveCoding: (token: string, uid: string, answers: Record<string, string>, shotRoles: Record<string, string>) =>
    open<{ saved: number; done: number; total: number }>("PUT", `/eval/p/${token}/codings/${uid}`, {
      answers,
      shot_roles: shotRoles,
    }),
  rate: (token: string, uid: string, score: number) =>
    open<{ done: number; total: number }>("POST", `/eval/p/${token}/ratings`, { uid, score }),
};

export const fmt = (v: number | null | undefined, digits = 2): string =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits);

export const fmtSeconds = (s: number | null | undefined): string => {
  if (s === null || s === undefined) return "–";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min ${sec} s`;
};
