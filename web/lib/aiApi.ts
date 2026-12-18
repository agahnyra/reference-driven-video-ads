// API client for the AI task catalog, user model selection and provider health.
// Contract: backend/app/api/ai_routes.py, app/core/llm/selection.py, app/core/llm/health.py.
// Defaults live in config/settings/llm.json; overrides are a D8 runtime layer (global = admin, project = editor).
// Key values are never returned by the API; only "set" / "empty".

import { query, request } from "./api";

export type ModelRef = { provider: string; model?: string | null };

export interface ModelInfo {
  provider: string;
  model: string;
  label: string;
  inputs: string[];
  usd_per_mtok?: { input?: number; output?: number } | null;
  price?: unknown;
}

export interface EnsembleRef {
  members: ModelRef[];
  tiebreak: ModelRef | null;
}

export interface SelectionOverride {
  mode?: "single" | "ensemble";
  chain?: ModelRef[];
  ensemble?: Partial<EnsembleRef>;
}

export interface AiTask {
  task: string;
  label: string;
  kind: string;
  needs: string[];
  ensemble_capable: boolean;
  allowed: Record<string, ModelInfo[]>;
  default: { mode: string; chain: ModelRef[]; ensemble: EnsembleRef | null };
  global_override: SelectionOverride | null;
  project_override: SelectionOverride | null;
  effective: {
    mode: string;
    chain: ModelRef[];
    ensemble: EnsembleRef | null;
    selection_source: "default" | "global" | "project" | string;
    unavailable: string[];
  };
}

export interface AiTaskList {
  settings_version: string;
  revision: number;
  providers: Record<string, "set" | "empty" | string>;
  tasks: AiTask[];
}

export interface ProviderHealth {
  provider: string;
  key_env?: string;
  key: "set" | "empty" | string;
  reachable: boolean | null;
  key_valid: boolean | null;
  detail: string;
  checked_at: number | null;
  latency_ms?: number;
  tasks: string[];
}

export interface SelectionHistoryEntry {
  ts: number;
  revision: number;
  user_id: number | null;
  scope: string;
  task: string;
  old: SelectionOverride | null;
  new: SelectionOverride | null;
  llm_settings_version: string;
}

export interface SelectionPut extends SelectionOverride {
  project_id?: number | null;
}

export const aiApi = {
  tasks: (projectId?: number | null) => request<AiTaskList>("GET", `/ai/tasks${query({ project_id: projectId ?? undefined })}`),
  putSelection: (task: string, body: SelectionPut) =>
    request<AiTask & { revision: number }>("PUT", `/ai/tasks/${encodeURIComponent(task)}/selection`, body),
  clearSelection: (task: string, projectId?: number | null) =>
    request<AiTask & { revision: number }>(
      "DELETE",
      `/ai/tasks/${encodeURIComponent(task)}/selection${query({ project_id: projectId ?? undefined })}`,
    ),
  history: (projectId?: number | null, limit = 50) =>
    request<SelectionHistoryEntry[]>("GET", `/ai/selection/history${query({ project_id: projectId ?? undefined, limit })}`),
  health: (live = false) => request<{ providers: ProviderHealth[] }>("GET", `/ai/providers/health${query({ live: live ? "true" : undefined })}`),
};

/** "provider · model" label using the catalog when available. */
export function refLabel(ref: ModelRef | null | undefined, allowed?: Record<string, ModelInfo[]>): string {
  if (!ref) return "–";
  const info = allowed?.[ref.provider]?.find((m) => m.model === ref.model);
  return `${ref.provider} · ${info?.label ?? ref.model ?? "varsayılan model"}`;
}
