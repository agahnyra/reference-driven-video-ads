// API client: editing plan (UC06), audio plan core (UC07), storyboard (UC10–UC12),
// final video and edit report (UC13). DFD 4.0 / 5.0, stores D4 / D5.
// Contract: backend/app/api/planning_routes.py, p4_planning/service.py, p4_planning/rules.py, p5_render/service.py.

import { query, request, uploadMultipart, type ClipTags, type RoleTerm, type SettingsDocument } from "./api";

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

export type PlanStatus = "draft" | "approved" | string;
export type PlanningStatus = "queued" | "planning" | "ready" | "failed" | string;
export type RenderStatus = "queued" | "rendering" | "done" | "failed" | string;

/** Output formats (render.json -> formats). Fallback only; the UI prefers the settings file. */
export const DEFAULT_ASPECT_RATIOS = ["9:16", "4:5", "16:9"] as const;
export type AspectRatio = "9:16" | "4:5" | "16:9" | string;

/** Formats and default format from the render settings document (render.json -> formats, output.aspect_ratio). */
export function renderFormats(doc: SettingsDocument | null | undefined): { formats: string[]; defaultRatio: string } {
  const fmt = doc?.items?.formats?.value;
  const formats =
    fmt && typeof fmt === "object" && !Array.isArray(fmt) ? Object.keys(fmt) : [...DEFAULT_ASPECT_RATIOS];
  const out = doc?.items?.output?.value as { aspect_ratio?: string } | undefined;
  const defaultRatio = out?.aspect_ratio && formats.includes(out.aspect_ratio) ? out.aspect_ratio : formats[0];
  return { formats, defaultRatio };
}

export interface RenderState {
  status: RenderStatus;
  /** Step in progress while the video is produced (status "queued") */
  stage?: "audio" | "approval" | "music";
  /** Output format requested for this render */
  aspect_ratio?: AspectRatio;
  at?: string;
  creative_id?: number;
  error?: string;
}

/** `_plan_summary()` */
export interface PlanSummary {
  plan_id: number;
  brief_id: number;
  parent_plan_id: number | null;
  channel: string;
  content_type: string | null;
  total_sec: number | null;
  status: PlanStatus;
  approved_at: string | null;
  created_at: string | null;
  planning_status: PlanningStatus | null;
  error: string | null;
  /** "profile:<id>" or "channel:<name>" */
  template_source: string | null;
  errors: number;
  warnings: number;
  render: RenderState | null;
  /** Concept of the plan (templates.json concepts), its hook angle and the variation axis vs. the parent plan. */
  concept_name?: string | null;
  hook_angle?: string | null;
  variation_axis?: string | null;
}

/** Table 3.5 rule issue (p4_planning/rules.py `Issue`). `slots` are 0-based plan indices. */
export interface PlanIssue {
  rule: string;
  level: "error" | "warning" | string;
  slots: number[];
  message: string;
  source: string;
  ref: string;
}

/** `_clip_card()` */
export interface ClipCard {
  clip_id: number;
  media_id: number;
  source_file: string | null;
  shot_id: number;
  start_time: number;
  end_time: number;
  description: string | null;
  tags: ClipTags | null;
  feature_scores: Record<string, number> | null;
  /** role score of this clip for the slot's role */
  role_score: number | null;
  library_status: string;
}

export interface PlanSlot {
  slot_id: number;
  /** 0-based position in the whole plan (issue `slots` refer to this) */
  index: number;
  order_index: number;
  in_point: number;
  out_point: number;
  length: number;
  rationale: string | null;
  on_screen_text: string | null;
  model_version: string | null;
  suggested_clip_id: number | null;
  clip: ClipCard | null;
  alternatives: (ClipCard | null)[];
  issues: PlanIssue[];
  /** SLOT.edit (null = goal profile recipe). */
  edit?: SlotEdit | null;
}

export interface PlanSequence {
  sequence_id: number;
  role: string;
  order_index: number;
  purpose: string | null;
  slots: PlanSlot[];
}

export interface TemplateSlotSpec {
  sequence_index: number;
  role: string;
  order_index: number;
  duration: number;
  min_sec: number;
  max_sec: number;
}

export interface PlanTemplate {
  source: string;
  roles: string[];
  target_sec: number;
  total_sec: number;
  slots: TemplateSlotSpec[];
  notes: string[];
}

export interface PlanSelection {
  instruction?: string;
  provider?: string;
  model_version?: string;
  fallback_used?: boolean;
  correction_rounds?: number;
  llm_logs?: unknown;
  [key: string]: unknown;
}

export interface ChangeLogEntry {
  at: string;
  user_id: number | null;
  action: string;
  slot_id?: number;
  before?: unknown;
  after?: unknown;
  [key: string]: unknown;
}

export interface ProductionTiming {
  first_upload: string;
  approved_video: string;
  production_seconds: number;
  storyboard_review_seconds: number | null;
}

/** R10 timing points kept in plan_meta.timing */
export interface PlanTiming {
  plan_requested?: string;
  plan_created?: string;
  storyboard_opened?: string;
  plan_approved?: string;
  render_started?: string;
  render_finished?: string;
  creative_approved?: string;
  production?: ProductionTiming;
  [key: string]: unknown;
}

export interface AudioPlanOut {
  audio_plan_id: number;
  mode: string;
  /** "original" or the stored path of the user track */
  source_audio: string | null;
  lufs_target: number | null;
  subtitle_path?: string | null;
  voiceover_script?: string | null;
}

export type CreativeType = "video" | "visual" | string;

export interface CreativeOut {
  creative_id: number;
  brief_id: number;
  plan_id: number | null;
  /** "video" (UC13) or "visual" (UC14) */
  type: CreativeType;
  channel: string | null;
  aspect_ratio: AspectRatio | null;
  has_file: boolean;
  has_report: boolean;
  approval_status: string;
  created_at: string | null;
}

/** GET /plans/{id} */
export interface PlanDetail extends PlanSummary {
  project_id: number;
  target_sec: number;
  goal: string;
  cta_text: string | null;
  story: string | null;
  template: PlanTemplate | null;
  selection: PlanSelection | null;
  settings_versions: Record<string, string> | null;
  validation_errors: unknown[];
  issues: PlanIssue[];
  change_log: ChangeLogEntry[];
  timing: PlanTiming;
  sequences: PlanSequence[];
  audio_plan: AudioPlanOut | null;
  creatives: CreativeOut[];
  /** Code notes on the candidate lists (plan_meta.candidate_notes). */
  candidate_notes?: string[];
  /** Concept stage, pacing variant, whole-video edit and treatments dropped by validation. */
  concept?: PlanConcept | null;
  pacing?: { variant: string | null; template_source?: string } | null;
  edit?: PlanVideoEdit | null;
  dropped_edits?: string[];
  /** User choices at plan creation (plan_meta.requested); fixed in the concept stage. */
  requested?: { pacing?: string; edit_profile?: string } | null;
}

export interface FeedbackRow {
  feedback_id: number;
  slot_id: number;
  type: "replace_clip" | "edit_text" | "trim" | "accepted" | string;
  suggested_clip_id: number | null;
  selected_clip_id: number | null;
  created_at: string | null;
}

export interface SlotPatch {
  clip_id?: number;
  on_screen_text?: string;
  in_point?: number;
  /** Optional user reason sent with a clip_id change: stored in the replace_clip change log and the rewritten rationale. */
  reason?: string;
  /** Edit decisions; null = back to the goal profile recipe (code). A rationale-only change is an edit_treatment. */
  edit?: SlotEditInput | null;
}

export interface SlotEditInput {
  treatments: EditPick[];
  transition_out: EditPick | null;
  rationale?: string;
}

// ---------------------------------------------------------------------------
// Edit decisions (contract: planning_routes.py edit-options / PATCH slots, p4_planning/treatments.py,
// config/settings/edit_tools.json). The model picks among code-filtered catalog tools; code validates and times.
// ---------------------------------------------------------------------------

export type EditParamSpec =
  | { type: "number"; min?: number; max?: number; default?: number }
  | { type: "enum"; values: (string | number)[]; default?: string | number }
  | { type: "bool"; default?: boolean }
  | { type: "text"; max_chars?: number; default?: string };

export interface EditPick {
  tool: string;
  params: Record<string, unknown>;
}

export interface SlotEdit {
  treatments: EditPick[];
  transition_out: EditPick | null;
  rationale?: string;
  edit_note?: string;
  /** Clip the edit rationale was written for (stale when it differs from the slot's clip: edit_rationale_stale). */
  for_clip?: number | null;
  source?: "model" | "user" | "profile" | "code_default" | string;
  catalog_version?: string;
}

export interface EditTool {
  scope: "slot" | "boundary" | "video" | string;
  label: string | null;
  hint: string | null;
  params: Record<string, EditParamSpec>;
  max_per_video: number | null;
  conflicts: string[];
}

export interface EditOptions {
  catalog_version: string | null;
  goal?: string;
  max_treatments_per_slot?: number;
  profile?: string | null;
  profiles?: string[];
  tools: Record<string, EditTool>;
  video_tools?: string[];
  slots: { slot_id: number; index: number; role: string; treatments: string[]; transitions: string[] }[];
}

/** Plan-creation choices (GET /briefs/{id}/plan-options): goal structure, pacing variants, edit profiles. */
export interface PlanOptions {
  brief_id: number;
  goal: string;
  target_sec: number;
  template_source: string;
  profile_locked: string | null;
  structure: { role_sequence: string[]; role_share: number[]; arc: string; hook_types: string[] };
  pacing: {
    id: string;
    label?: string;
    slots?: number;
    mean_shot_sec?: number;
    default: boolean;
    slots_preview: { role: string; duration: number; min: number; max: number }[];
  }[];
  edit_profiles: { id: string; label: string; default: boolean }[];
  hook_types_in_library: string[];
  catalog_version: string | null;
}

export interface PlanConcept {
  pacing: string | null;
  edit_profile: string | null;
  message: string | null;
  hook_approach: string | null;
  arc: string | null;
  rationale: string | null;
  rounds: number;
  fallback: boolean;
  errors: string[];
  model_version: string | null;
}

export interface PlanVideoEdit {
  video?: { profile?: string | null; source?: string; rationale?: string | null; [k: string]: unknown };
  slots?: Record<string, SlotEdit>;
  catalog_version?: string;
}

export interface AudioIn {
  source: "original" | "user";
  rights_confirmed: boolean;
  lufs_target?: number | null;
  file?: File | null;
}

// ---------------------------------------------------------------------------
// Creatives / edit report (p5_render/service.py edit_report(), _slot_report())
// ---------------------------------------------------------------------------

export interface ReportFeatureTrace {
  score: number;
  steps: string[];
  inputs: Record<string, unknown>;
  source: string;
  ref: string;
}

export interface ReportRoleScore {
  score: number;
  terms: RoleTerm[];
  steps: string[];
  sources: string[];
}

export interface ReportSlot {
  slot_id: number;
  /** 1-based */
  sequence: number;
  role: string;
  output_in: number;
  output_out: number;
  clip_id: number;
  media_id: number;
  source_file: string | null;
  source_in: number;
  source_out: number;
  clip_bounds: [number, number];
  rationale: string | null;
  on_screen_text: string | null;
  model_version: string | null;
  tags: ClipTags | null;
  crop: { product_position: string; anchor: number };
  role_score: ReportRoleScore;
  feature_scores: Record<string, ReportFeatureTrace>;
  indicator_rationales: Record<string, { text: string; at_sec: number }> | null;
  /** Render trace per slot; `treatments` = what was actually applied. */
  render?: { treatments?: AppliedTreatment[]; [k: string]: unknown } | null;
  clip_model_version: string | null;
  clip_instruction: string | null;
}

export interface ReportOutput {
  file: string | null;
  duration_sec?: number;
  frame_rate?: number | null;
  width?: number;
  height?: number;
  resolution?: string;
  has_audio?: boolean;
  loudness: { integrated_lufs: number | null; true_peak_dbfs: number | null };
  loudness_target: number | null;
}

/** Applied edit plan in the render report. */
export interface AppliedTreatment {
  tool: string;
  params?: Record<string, unknown>;
  source?: string;
  notes?: string[];
  dropped?: boolean;
}

export interface EditingBlock {
  profile?: string;
  profile_source?: string;
  video?: Record<string, AppliedTreatment>;
  slots?: AppliedTreatment[][];
  boundaries?: (AppliedTreatment | null)[];
  dropped?: { tool: string; slot?: number; reason?: string }[];
  beats?: { source?: string; count?: number };
}

export interface EditReport {
  report: string;
  generated_at: string;
  creative_id: number;
  plan_id: number;
  brief_id: number;
  project: string;
  product: string;
  brand: string;
  goal: string;
  channel: string;
  target_sec: number;
  template: PlanTemplate | null;
  story: string | null;
  selection: PlanSelection | null;
  settings_versions: Record<string, string>;
  slots: ReportSlot[];
  warnings: PlanIssue[];
  change_log: ChangeLogEntry[];
  output: ReportOutput;
  audio?: ReportAudio;
  timing: PlanTiming;
  ethics: string;
  /** Render job trace; `edit` = applied edit plan (components/editingReport.tsx). */
  editing?: { edit?: EditingBlock | null; [k: string]: unknown } | null;
}

/** `audio_report()`, present when the plan had an audio plan at render time. */
export interface ReportAudio {
  mode?: string;
  source_audio?: string | null;
  lufs_target?: number | null;
  voiceover_script?: VoiceLine[] | null;
  subtitles?: { source: string; cues: number } | null;
  items?: {
    type: string;
    start: number;
    end: number;
    level_db: number | null;
    source: string | null;
    license: string | null;
    attribution: string | null;
  }[];
  /** Mix report from the audio service; only `voiceover` is read by the panel. */
  mix?: { voiceover?: VoiceoverDisclosure | null; [key: string]: unknown } | null;
}

export interface CreativeDetail extends CreativeOut {
  project_id: number;
  /** Edit report for a video; visual report (VisualReport) when `type === "visual"`. */
  edit_report: EditReport | VisualReport | null;
  timing: PlanTiming;
}

// ---------------------------------------------------------------------------
// Visual creatives (backend/app/api/visual_routes.py, p8_visual/service.py build_visuals()): UC14, DFD 8.0
// ---------------------------------------------------------------------------

export type VisualJobStatus = "queued" | "running" | "done" | "failed" | string;

export interface VisualJob {
  status: VisualJobStatus | null;
  error?: string;
  creative_ids?: number[];
  aspect_ratios?: string[];
  at?: string;
}

/** GET /briefs/{id}/visuals */
export interface BriefVisuals {
  job: VisualJob;
  /** visual.json -> aspect_ratios (default formats of one request) */
  formats: string[];
  creatives: CreativeOut[];
}

/** Code frame score (p8_visual/frames.py score_frame()). */
export interface FrameScore {
  total: number;
  terms: Record<string, number>;
}

/** One candidate frame (p8_visual/frames.py FrameCandidate.as_dict()). */
export interface VisualFrame {
  label: string;
  clip_id: number;
  shot_id?: number;
  media_id?: number;
  clip_bounds?: [number, number];
  role: string;
  role_score: number;
  time_sec: number;
  /** {basis: "evidence", feature, at_sec} or {basis: "clip_middle"} */
  time_basis: { basis: string; feature?: string; at_sec?: number; [key: string]: unknown };
  mean_luma?: number | null;
  /** The model's fixed-option observations (product_visible, sharp, text_free_area, ui_clutter) + rationale. */
  answers: Record<string, string>;
  frame_score: FrameScore | Record<string, never>;
  product_position?: string;
}

export interface VisualChosenFrame extends VisualFrame {
  source_file: string | null;
  clip_description: string | null;
}

/** Visual report JSON (p8_visual/service.py build_visuals()). */
export interface VisualReport {
  report: string;
  generated_at?: string;
  creative_id: number;
  brief_id: number;
  project?: string;
  product?: string;
  brand?: string;
  goal?: string;
  aspect_ratio: string;
  headline: string;
  cta: string;
  /** "brief" or "model" */
  cta_source: string;
  model_cta: string | null;
  chosen: VisualChosenFrame;
  candidates: VisualFrame[];
  candidate_notes: string[];
  selection_rule?: string;
  model: {
    task?: string;
    instruction?: string;
    provider?: string;
    model_version?: string;
    fallback_used?: boolean;
    fallback_reason?: string | null;
    correction_rounds?: number;
    [key: string]: unknown;
  };
  settings_versions?: Record<string, string>;
  output: {
    file?: string;
    resolution: string;
    width: number;
    height: number;
    layout: { headline_placed: string; headline_area_observed: string; [key: string]: unknown };
    [key: string]: unknown;
  };
  ethics: string;
}

export function isVisualReport(r: EditReport | VisualReport | null | undefined): r is VisualReport {
  return !!r && "chosen" in r && "headline" in r;
}

export function isVisualJobActive(j: VisualJob | null | undefined): boolean {
  return !!j && (j.status === "queued" || j.status === "running");
}

export interface CreativeApprovalResult extends CreativeOut {
  /** R10 production measurement; empty object unless approved */
  production: Partial<ProductionTiming>;
}

// ---------------------------------------------------------------------------
// Audio plan (backend/app/api/audio_routes.py, p4_planning/audio/service.py): UC07 full, UC08, UC09, UC12
// ---------------------------------------------------------------------------

export const AUDIO_LICENSES = ["cc0", "by", "pdm", "owned"] as const;
export type AudioLicense = (typeof AUDIO_LICENSES)[number];
export type SubtitleSource = "voiceover" | "original" | "none";

export interface VoiceLine {
  slot_id: number;
  /** 1-based slot number */
  slot: number;
  text: string;
}

export interface AudioScript {
  lines?: VoiceLine[];
  music_query?: string;
  tempo_bpm?: number[] | null;
  sfx?: { slot: number; query: string }[];
  model_version?: string;
  instruction?: string;
  correction_rounds?: number;
  remaining_errors?: string[];
  fallback_used?: boolean;
  llm_logs?: unknown;
}

export interface AudioFileOut {
  audio_file_id: number;
  type: "music" | "sfx" | "voiceover" | string;
  source: string | null;
  license: string | null;
  attribution_text: string | null;
  bpm: number | null;
}

export interface AudioItemRow {
  audio_item_id: number;
  start_time: number;
  end_time: number;
  level_db: number | null;
  file: AudioFileOut;
}

export interface TrackCandidate {
  provider: string;
  external_id: string;
  title: string;
  /** cc0 | by | pdm */
  license: string;
  license_url: string | null;
  attribution_text: string;
  download_url: string;
  duration_sec: number | null;
  landing_url: string | null;
  category?: string | null;
}

export interface TrackSearchResult {
  query: string;
  /** provider → "disabled" | "ok (n)" | "error: …" */
  status: Record<string, string>;
  candidates: TrackCandidate[];
}

export interface SfxSearch extends TrackSearchResult {
  /** 1-based slot number */
  slot: number;
}

export interface SubtitleCue {
  start: number;
  end: number;
  text: string;
}

export type AudioBuildStatus = "queued" | "building" | "ready" | "failed" | string;

/** GET /plans/{id}/audio */
export interface PlanAudio {
  audio_plan_id: number;
  mode: string;
  source_audio: string | null;
  lufs_target: number | null;
  subtitle_path: string | null;
  script: AudioScript;
  items: AudioItemRow[];
  status: AudioBuildStatus | null;
  error: string | null;
  voiceover: VoiceoverInfo | null;
  subtitle_source: SubtitleSource | null;
  subtitles: { source: string; cues: SubtitleCue[]; at?: string } | null;
  music_search: TrackSearchResult | null;
  sfx_search: SfxSearch[] | null;
  custom_search: TrackSearchResult | null;
  /** elevenlabs / fal / openverse / freesound → enabled (API key present); tts → provider name */
  providers: Record<string, boolean | string>;
  /** Code decision how the music track is cut to the video (read-only). */
  music_edit?: MusicEdit | null;
  /** AI music generation job (Fal.AI). */
  music_generation?: MusicGeneration | null;
  /** Resolved music choice, the after-approval music job and whether the user removed the music. */
  music_choice?: { choice: MusicChoice; source: MusicChoiceSource } | null;
  auto_music?: AutoMusicState | null;
  music_removed_by_user?: boolean;
}

// ---------------------------------------------------------------------------
// Music (library / upload / Fal.AI generation) and voiceover details.
// Contract: backend/app/api/audio_routes.py, p4_planning/audio/service.py.
// ---------------------------------------------------------------------------

export interface VoiceoverInfo {
  status: string;
  generated: boolean;
  words?: number;
  provider?: string;
  model?: string;
  voice?: string;
  language?: string;
  /** Per-line timing sources (a list, e.g. ["provider"]). */
  timing_source?: string | string[];
  /** Slot lengthening for speech: {cut, from, to} per lengthened slot, or {slot_id, kept} when the fit was
   *  reverted because the longer slot would break a blocking plan rule. */
  slot_fit?: { cut?: number; from?: number; to?: number; slot_id?: number; kept?: number; reason: string }[];
  overruns?: { slot_id: number; need: number; length: number }[];
  cost_usd?: number | null;
  /** Pre-call estimate, lines reused from the line cache ($0), plan spend and its cap. */
  estimate_usd?: number | null;
  cached_slots?: number[];
  spent_usd?: number | null;
  cap_usd?: number | null;
  /** Lines that still failed after the retry (slot_id → error). */
  failed?: Record<string, string>;
  fits?: boolean;
  shifted?: { slot_id: number; start: number; anchor: number }[];
  /** True when the voice is AI-generated (R8 disclosure). */
  synthetic?: boolean;
  voice_warnings?: VoiceWarning[];
}

/** Voice choice warnings (unknown_voice, language_mismatch); same shape as the rule results. */
export interface VoiceWarning {
  rule: string;
  check: string;
  level: string;
  message: string;
  source?: string;
}

/** Edit report `audio.mix.voiceover` (R8): the AI-voice notice; null when the render has no voiceover. */
export interface VoiceoverDisclosure {
  synthetic: boolean;
  disclosure: string;
  provider?: string | null;
  models?: string[];
  voices?: string[];
  language?: string | null;
  lines?: number;
  cost_usd?: number | null;
  plan_spent_usd?: number | null;
  attribution?: string[];
}

export interface MusicAnalysisSummary {
  tempo: number | null;
  duration: number | null;
  sections: number | { name?: string; start: number; end: number }[];
  peak?: { index: number; start: number; end: number } | null;
  decision?: { mood?: string; energy_shape?: string; has_vocals?: string | boolean; intro?: string; ending?: string; peak_section?: number } | null;
  observation_status?: string | null;
  model_version?: string | null;
  instruction?: string | null;
}

export interface MusicLibraryRow {
  audio_file_id: number;
  origin: "library" | "upload" | "generated" | string;
  source: string | null;
  license: string | null;
  attribution_text: string | null;
  bpm: number | null;
  duration: number | null;
  analysis: MusicAnalysisSummary | null;
}

export interface MusicEdit {
  audio_file_id: number;
  total: number;
  in_point: number;
  segments: { src_in: number; src_out: number; dst_start: number; length: number }[];
  loops: number;
  fade_in: number;
  fade_out: number;
  peak_target: number | null;
  peak_lands_at: number | null;
  notes: string[];
  analysis?: MusicAnalysisSummary | null;
}

export interface MusicGeneration {
  status: "queued" | "generating" | "done" | "failed" | string;
  model: string | null;
  description?: { summary?: string; global_styles?: string[]; negative_styles?: string[]; sections?: unknown[] } | null;
  targets?: { total?: number; duration?: number; bpm?: number; bpm_source?: string; bpm_range?: number[] } | null;
  sections?: { name: string; start: number; end: number; length: number; roles?: string[] }[];
  cost_estimate_usd?: number | null;
  error?: string | null;
}

export interface AudioModels {
  fal_enabled: boolean;
  music_sources: string[];
  music: { default: string | null; models: Record<string, { family?: string; min_sec?: number; max_sec?: number }> };
  tts: {
    provider: string;
    default: string | null;
    models: Record<string, { family?: string; timestamps?: boolean; language_param?: string | null; text_arg?: string }>;
    default_voices: Record<string, string>;
    /** Preset voices per model family (no cloning). Voice list = voices[models[model].family]. */
    voices?: Record<string, string[]>;
    /** USD per 1000 characters; null = unpriced, so the call is blocked. */
    price_per_1k_chars?: Record<string, number | null>;
    max_usd_per_plan?: number | null;
  };
}

export interface BeatNote {
  cut: number;
  from: number;
  to: number;
}

export interface TrackSelect {
  provider?: string;
  external_id?: string;
  audio_file_id?: number;
  kind: "music" | "sfx";
  slot_number?: number;
  beat_align?: boolean;
}

export interface AudioUpload {
  kind: "music" | "sfx";
  license: AudioLicense;
  attribution_text?: string;
  rights_confirmed: boolean;
  source?: string;
  file: File;
}

export function isAudioBuilding(s: AudioBuildStatus | null | undefined): boolean {
  return s === "queued" || s === "building";
}

// ---------------------------------------------------------------------------
// Music after plan approval: Off / Library / AI (contract: audio_routes.py music-choice, auto_music.py).
// Settings: audio.json `auto_music`. Levels: plan > brief > project > default.
// ---------------------------------------------------------------------------

export type MusicChoice = "off" | "library" | "ai";
export type MusicChoiceSource = "plan" | "brief" | "project" | "default";

export interface MusicChoiceState {
  /** This level's own choice; null = inherited from the next level. */
  own: MusicChoice | null;
  /** Effective choice after resolving the levels. */
  choice: MusicChoice;
  source: MusicChoiceSource;
  choices: MusicChoice[];
}

export interface AutoMusicRank {
  audio_file_id: number;
  score: number;
  parts?: Record<string, number>;
  bpm?: number | null;
  duration?: number | null;
  shape?: string | null;
  mood?: string | null;
  origin?: string | null;
}

export type AutoMusicStatus = "off" | "queued" | "running" | "done" | "skipped" | "failed";

/** plan_meta.audio.auto_music (code decision; the model never scores). */
export interface AutoMusicState {
  status: AutoMusicStatus | string;
  choice?: MusicChoice | null;
  choice_source?: MusicChoiceSource | null;
  route?: "library" | "ai" | null;
  /** English sentence from code (e.g. "music off", "over the per-plan cap …"). */
  reason?: string | null;
  audio_file_id?: number | null;
  spent_usd?: number | null;
  estimate_usd?: number | null;
  model?: string | null;
  ranking?: AutoMusicRank[] | null;
  query?: { text?: string; moods?: string[]; status?: string; target_bpm?: number | null; total?: number } | null;
  fingerprint?: string | null;
  job_id?: string | null;
  error?: string | null;
  at?: string | null;
}

export interface PlanMusicChoice extends MusicChoiceState {
  plan_id: number;
  auto_music: AutoMusicState | null;
  music_removed_by_user: boolean;
  max_usd_per_plan: number;
}

export function isAutoMusicBusy(s: AutoMusicState | null | undefined): boolean {
  return s?.status === "queued" || s?.status === "running";
}

export const musicChoiceApi = {
  project: (projectId: number) => request<MusicChoiceState & { project_id: number }>("GET", `/projects/${projectId}/music-choice`),
  setProject: (projectId: number, choice: MusicChoice | null) =>
    request<MusicChoiceState & { project_id: number }>("PUT", `/projects/${projectId}/music-choice`, { choice }),
  brief: (briefId: number) => request<MusicChoiceState & { brief_id: number }>("GET", `/briefs/${briefId}/music-choice`),
  setBrief: (briefId: number, choice: MusicChoice | null) =>
    request<MusicChoiceState & { brief_id: number }>("PUT", `/briefs/${briefId}/music-choice`, { choice }),
  plan: (planId: number) => request<PlanMusicChoice>("GET", `/plans/${planId}/audio/music-choice`),
  setPlan: (planId: number, choice: MusicChoice | null) =>
    request<PlanMusicChoice>("PUT", `/plans/${planId}/audio/music-choice`, { choice }),
  /** "Run now": also re-adds music the user removed. 409: storyboard not ready / AI without FAL_KEY. */
  runNow: (planId: number) => request<AutoMusicState>("POST", `/plans/${planId}/audio/music/auto`),
};

export const audioApi = {
  get: (planId: number) => request<PlanAudio>("GET", `/plans/${planId}/audio`),
  createAi: (planId: number, subtitle_source: "auto" | SubtitleSource = "auto") =>
    request<{ status: string }>("POST", `/plans/${planId}/audio/ai`, { subtitle_source }),
  setSubtitleSource: (planId: number, subtitle_source: SubtitleSource) =>
    request<{ subtitle_source: SubtitleSource }>("PUT", `/plans/${planId}/audio/subtitles`, { subtitle_source }),
  search: (planId: number, q: string, category: "music" | "sound_effect") =>
    request<TrackSearchResult>("POST", `/plans/${planId}/audio/search`, { query: q, category }),
  useTrack: (planId: number, body: TrackSelect) =>
    request<{ audio_file_id: number; beat_align: BeatNote[] }>("POST", `/plans/${planId}/audio/tracks`, body),
  removeItem: (planId: number, itemId: number) =>
    request<{ deleted: number }>("DELETE", `/plans/${planId}/audio/items/${itemId}`),
  editScript: (planId: number, lines: Record<number, string>) =>
    request<{ script: AudioScript; voiceover: PlanAudio["voiceover"] }>("PATCH", `/plans/${planId}/audio/script`, {
      lines,
    }),
  upload: (body: AudioUpload, onProgress?: (fraction: number) => void) => {
    const form = new FormData();
    form.append("kind", body.kind);
    form.append("license", body.license);
    if (body.attribution_text) form.append("attribution_text", body.attribution_text);
    form.append("rights_confirmed", body.rights_confirmed ? "true" : "false");
    if (body.source) form.append("source", body.source);
    form.append("file", body.file);
    return uploadMultipart<AudioFileOut>("/audio-files", form, onProgress);
  },
  files: () => request<AudioFileOut[]>("GET", "/audio-files"),
  musicLibrary: () => request<MusicLibraryRow[]>("GET", "/audio-files?type=music"),
  models: () => request<AudioModels>("GET", "/audio/models"),
  generateMusic: (planId: number, model?: string | null) =>
    request<{ status: string }>("POST", `/plans/${planId}/audio/music/generate`, model ? { model } : {}),
  analyze: (audioFileId: number, planId?: number) =>
    request<{ status: string }>("POST", `/audio-files/${audioFileId}/analyze`, planId ? { plan_id: planId } : {}),
  streamUrl: (planId: number, audioFileId: number, token: string) =>
    `/api/plans/${planId}/audio/files/${audioFileId}/stream${query({ t: token })}`,
  srtUrl: (planId: number, token: string) => `/api/plans/${planId}/audio/subtitles.srt${query({ t: token })}`,
};

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

export const planApi = {
  // UC06
  createPlan: (briefId: number, channel?: string | null, choice: { pacing?: string | null; edit_profile?: string | null } = {}) =>
    request<PlanSummary>("POST", `/briefs/${briefId}/plans`, {
      ...(channel ? { channel } : {}),
      ...(choice.pacing ? { pacing: choice.pacing } : {}),
      ...(choice.edit_profile ? { edit_profile: choice.edit_profile } : {}),
    }),
  planOptions: (briefId: number) => request<PlanOptions>("GET", `/briefs/${briefId}/plan-options`),
  briefPlans: (briefId: number) => request<PlanSummary[]>("GET", `/briefs/${briefId}/plans`),
  projectPlans: (projectId: number) => request<PlanSummary[]>("GET", `/projects/${projectId}/plans`),

  // UC10–UC12
  get: (planId: number) => request<PlanDetail>("GET", `/plans/${planId}`),
  patchSlot: (slotId: number, body: SlotPatch) => request<PlanDetail>("PATCH", `/slots/${slotId}`, body),
  editOptions: (planId: number) => request<EditOptions>("GET", `/plans/${planId}/edit-options`),
  approve: (planId: number) => request<PlanSummary>("POST", `/plans/${planId}/approve`),
  reopen: (planId: number) => request<PlanSummary>("POST", `/plans/${planId}/reopen`),
  feedback: (planId: number) => request<FeedbackRow[]>("GET", `/plans/${planId}/feedback`),

  // UC07 (core)
  setAudio: (planId: number, body: AudioIn, onProgress?: (fraction: number) => void) => {
    const form = new FormData();
    form.append("source", body.source);
    form.append("rights_confirmed", body.rights_confirmed ? "true" : "false");
    if (body.lufs_target !== undefined && body.lufs_target !== null) form.append("lufs_target", String(body.lufs_target));
    if (body.file) form.append("file", body.file);
    return uploadMultipart<AudioPlanOut>(`/plans/${planId}/audio`, form, onProgress);
  },

  // UC13
  render: (
    planId: number,
    aspectRatio?: AspectRatio,
    opts: { text_style?: string; end_card_variant?: string; edit_profile?: string; look?: string } = {},
  ) => {
    const body = { ...(aspectRatio ? { aspect_ratio: aspectRatio } : {}), ...opts };
    return request<PlanSummary>("POST", `/plans/${planId}/render`, Object.keys(body).length ? body : undefined);
  },
  creative: (creativeId: number) => request<CreativeDetail>("GET", `/creatives/${creativeId}`),
  briefCreatives: (briefId: number) => request<CreativeOut[]>("GET", `/briefs/${briefId}/creatives`),
  setApproval: (creativeId: number, approval_status: "approved" | "rejected" | "pending") =>
    request<CreativeApprovalResult>("PATCH", `/creatives/${creativeId}`, { approval_status }),
  creativeFileUrl: (creativeId: number, token: string) => `/api/creatives/${creativeId}/file${query({ t: token })}`,
  reportHtmlUrl: (creativeId: number, token: string) =>
    `/api/creatives/${creativeId}/report.html${query({ t: token })}`,

  // UC14
  requestVisuals: (briefId: number, aspectRatios?: string[]) =>
    request<{ status: string; aspect_ratios: string[] }>(
      "POST",
      `/briefs/${briefId}/visuals`,
      aspectRatios && aspectRatios.length > 0 ? { aspect_ratios: aspectRatios } : undefined,
    ),
  getVisuals: (briefId: number) => request<BriefVisuals>("GET", `/briefs/${briefId}/visuals`),
};

export function isPlanning(s: PlanningStatus | null | undefined): boolean {
  return s === "queued" || s === "planning";
}

export function isRendering(r: RenderState | null | undefined): boolean {
  return !!r && (r.status === "queued" || r.status === "rendering");
}

/** What the running production is doing now. */
export function renderStageLabel(r: RenderState | null | undefined): string {
  if (r?.status === "rendering") return "Video render ediliyor…";
  if (r?.stage === "audio") return "Seslendirme hazırlanıyor…";
  if (r?.stage === "approval") return "Storyboard onaylanıyor…";
  if (r?.stage === "music") return "Müzik hazırlanıyor…";
  return "Sırada…";
}
