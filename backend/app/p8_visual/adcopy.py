"""DFD 8.0 model request: frame observations (fixed options), headline and CTA. Code validates the answer (schema,
every frame answered once, headline limits, claim terms) and sends errors back at most twice (T3.5 rule).

Brief context (Ç-34, R9): when the user wrote brief/project text, the caller appends the brief_context.md
partial to the instruction and passes `fact_ctx`; the headline and the model's CTA then get the deterministic
fact check (every number must be supported by that text or the brief's CTA). Its issues go back as corrections in
the same rounds; issues left after the last round are warnings for the report, not errors. Without user text
`fact_ctx` is None and nothing changes (RQ2-frozen behaviour)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator

from app.core.llm.base import ImagePart, LLMProvider, Part, TextPart
from app.p1_brief.context import fact_check
from app.p8_visual.frames import FrameCandidate, headline_errors

TASK = "visual_frames"
FRAME_OPTIONS = {"product_visible": ["yes", "no"], "sharp": ["yes", "no"],
                 "text_free_area": ["top", "bottom", "none"], "ui_clutter": ["low", "medium", "high"]}


def frames_schema() -> dict:
    frame = {"type": "object", "additionalProperties": False,
             "required": ["label", *FRAME_OPTIONS, "rationale"],
             "properties": {"label": {"type": "string"},
                            **{k: {"type": "string", "enum": v} for k, v in FRAME_OPTIONS.items()},
                            "rationale": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["frames", "headline", "cta"],
            "properties": {"frames": {"type": "array", "items": frame}, "headline": {"type": "string"},
                           "cta": {"type": "string"}}}


def build_parts(cands: list[FrameCandidate], brief: dict, headline_cfg: dict) -> list[Part]:
    head = {
        "brief": brief,
        "limits": {"headline_max_words": headline_cfg["max_words"], "headline_max_chars": headline_cfg["max_chars"]},
        "frames": [{"label": c.label, "clip_description": c.clip.description} for c in cands],
    }
    parts: list[Part] = [TextPart("Answer the frame questions for every frame below and write the ad text.\n"
                                  + json.dumps(head, ensure_ascii=False, indent=1))]
    for c in cands:
        parts.append(ImagePart(c.model_image or c.image, label=c.label))
    return parts


COPY_FIELDS = ("headline", "cta")


def copy_fact_issues(answer: dict, fact_ctx: dict | None, brief_cta: str | None,
                     fields: tuple[str, ...] = COPY_FIELDS) -> list[dict]:
    """Fact-check issues of the model's copy (rule v1), each with its `field`. `fields` leaves out the
    model's CTA when the brief's own CTA is used (Ç-19). No fact_ctx (no user text) → []."""
    if fact_ctx is None:
        return []
    out = []
    for key in fields:
        text = answer.get(key)
        if isinstance(text, str) and text.strip():
            out += [{**i, "field": key} for i in fact_check(text, fact_ctx, extra=[brief_cta])]
    return out


def validate_answer(answer: dict, labels: list[str], headline_cfg: dict, claim_terms: list[str],
                    cta_max: int, brief_cta: str | None, fact_ctx: dict | None = None,
                    fact_fields: tuple[str, ...] = COPY_FIELDS) -> list[str]:
    """Errors to send back. With `fact_ctx` (user brief/project text) the fact-check issues are included."""
    errs = [f"schema: {e.message}" for e in Draft202012Validator(frames_schema()).iter_errors(answer)]
    if errs:
        return errs
    seen = [f["label"] for f in answer["frames"]]
    missing = [x for x in labels if x not in seen]
    extra = [x for x in seen if x not in labels]
    dup = sorted({x for x in seen if seen.count(x) > 1})
    if missing:
        errs.append(f"frames not answered: {', '.join(missing)}")
    if extra:
        errs.append(f"unknown frame labels: {', '.join(extra)}")
    if dup:
        errs.append(f"frames answered more than once: {', '.join(dup)}")
    errs += headline_errors(answer["headline"], headline_cfg, claim_terms)
    cta = answer["cta"].strip()
    if not cta and not (brief_cta or "").strip():
        errs.append("cta is empty")
    if len(cta) > cta_max:
        errs.append(f"cta has {len(cta)} characters; the limit is {cta_max}")
    errs += [f"{i['field']}: {i['message']}" for i in copy_fact_issues(answer, fact_ctx, brief_cta, fact_fields)]
    return errs


@dataclass
class CopyResult:
    answer: dict
    errors: list[str]
    rounds: int
    logs: list[str]
    model_version: str
    fact_issues: list[dict] = field(default_factory=list)  # left after the last round: report warnings (R9)


def request_copy(provider: LLMProvider, instruction: str, cands: list[FrameCandidate], brief: dict,
                 headline_cfg: dict, claim_terms: list[str], cta_max: int, max_tokens: int, rounds: int,
                 fact_ctx: dict | None = None, fact_fields: tuple[str, ...] = COPY_FIELDS) -> CopyResult:
    labels = [c.label for c in cands]
    parts = build_parts(cands, brief, headline_cfg)
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=instruction, parts=parts, schema=frames_schema(), max_tokens=max_tokens,
                                     task=TASK, history=history)
        if res.log_path:
            logs.append(res.log_path)
        errs = validate_answer(res.data, labels, headline_cfg, claim_terms, cta_max, brief.get("cta_text"),
                               fact_ctx, fact_fields)
        if not errs or attempt == rounds:
            hard = validate_answer(res.data, labels, headline_cfg, claim_terms, cta_max, brief.get("cta_text"))
            facts = copy_fact_issues(res.data, fact_ctx, brief.get("cta_text"), fact_fields) if not hard else []
            return CopyResult(res.data, hard, attempt, logs, res.model_version, facts)
        history.append((res.raw_text, "Your answer has errors. Fix them and return the complete JSON again:\n- "
                        + "\n- ".join(errs)))
    raise AssertionError("unreachable")  # pragma: no cover
