// Plan concept as the storyboard shows it. plan_meta.concept is normally the model's concept-stage output
// (PlanConcept: rounds, fallback, errors, model_version), but a plan can also carry a concept written by hand from a
// creative review (e.g. {title, lead_idea, source, hook_angle, concept_name}) with none of the model
// fields. Reading `errors.length` on such a plan crashed the whole storyboard page ("Application error"), so every
// field is read defensively here and the card renders from this view only.

export interface ConceptView {
  pacing: string | null;
  edit_profile: string | null;
  message: string | null;
  hook_approach: string | null;
  arc: string | null;
  rationale: string | null;
  /** correction rounds of the model; null when not a model concept */
  rounds: number | null;
  fallback: boolean;
  errors: string[];
  model_version: string | null;
  /** concept written by hand (no model output): its title, idea and where it comes from */
  authored: { title: string | null; lead_idea: string | null; source: string | null } | null;
}

const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v : null);

export function readConcept(raw: unknown): ConceptView | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const c = raw as Record<string, unknown>;
  const errors = Array.isArray(c.errors) ? c.errors.map((e) => String(e)) : [];
  const fromModel = "rounds" in c || "model_version" in c || "fallback" in c || "errors" in c;
  const title = str(c.title);
  const lead = str(c.lead_idea);
  const source = str(c.source);
  return {
    pacing: str(c.pacing),
    edit_profile: str(c.edit_profile),
    message: str(c.message) ?? (fromModel ? null : lead),
    hook_approach: str(c.hook_approach) ?? str(c.hook_angle),
    arc: str(c.arc),
    rationale: str(c.rationale),
    rounds: typeof c.rounds === "number" ? c.rounds : null,
    fallback: c.fallback === true,
    errors,
    model_version: str(c.model_version),
    authored: !fromModel && (title || lead || source) ? { title, lead_idea: lead, source } : null,
  };
}
