"""JSON schema of the clip-analysis answer, generated from the settings (fixed answer options, §3.3.1),
and the semantic validation whose errors are sent back to the model for correction (at most twice)."""
from __future__ import annotations

from dataclasses import dataclass, field

import jsonschema

from app.core.rules import load_settings
from app.p3_analysis.scoring import FEATURES

TAG_ENUMS = ("scale", "camera", "direction", "product_position")


def clip_schema() -> dict:
    ind = load_settings("feature_scoring").get("indicators")
    tags = load_settings("clip_tags")
    tag_props: dict = {k: {"type": "string", "enum": tags.get(k)} for k in TAG_ENUMS}
    tag_props.update({k: {"type": "string"} for k in tags.get("free_text_tags")})
    rationale = {"type": "object", "additionalProperties": False, "required": ["text", "at_sec"],
                 "properties": {"text": {"type": "string"}, "at_sec": {"type": "number"}}}
    clip = {
        "type": "object",
        "additionalProperties": False,
        "required": ["shot", "start_sec", "end_sec", "description", "tags", "indicators", "hook_types", "rationales"],
        "properties": {
            "shot": {"type": "integer"},
            "start_sec": {"type": "number"},
            "end_sec": {"type": "number"},
            "description": {"type": "string"},
            "tags": {"type": "object", "additionalProperties": False, "required": list(tag_props),
                     "properties": tag_props},
            "indicators": {"type": "object", "additionalProperties": False, "required": list(ind),
                           "properties": {k: {"type": "string", "enum": v["options"]} for k, v in ind.items()}},
            "hook_types": {"type": "object", "additionalProperties": False, "required": tags.get("hook_types"),
                           "properties": {h: {"type": "string", "enum": ["yes", "no"]}
                                          for h in tags.get("hook_types")}},
            "rationales": {"type": "object", "additionalProperties": False, "required": list(FEATURES),
                           "properties": dict.fromkeys(FEATURES, rationale)},
        },
    }
    return {"type": "object", "additionalProperties": False, "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": clip}}}


@dataclass
class SegmentShot:
    number: int          # 1-based shot number shown to the model (order_index + 1)
    start: float         # segment-relative seconds
    end: float


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)        # sent back to the model
    bad_clips: dict[int, list[str]] = field(default_factory=dict)  # clip index -> reasons

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_answer(data: dict, shots: list[SegmentShot], schema: dict | None = None) -> ValidationResult:
    res = ValidationResult()
    schema = schema or clip_schema()
    v = jsonschema.Draft202012Validator(schema)
    schema_errors = sorted(v.iter_errors(data), key=lambda e: list(e.path))
    if schema_errors:
        res.errors = [f"schema: {'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in schema_errors[:20]]
        return res
    rules = load_settings("clip_rules")
    dur, snap = rules.get("duration"), rules.get("snap_to_cut_sec")
    by_num = {s.number: s for s in shots}
    covered: set[int] = set()
    for i, c in enumerate(data["clips"]):
        errs: list[str] = []
        s = by_num.get(c["shot"])
        if s is None:
            errs.append(f"shot {c['shot']} is not in this segment (shots {sorted(by_num)})")
        elif c["end_sec"] <= c["start_sec"]:
            errs.append("end_sec must be greater than start_sec")
        else:
            if c["start_sec"] < s.start - snap or c["end_sec"] > s.end + snap:
                errs.append(f"must lie inside shot {s.number} ({s.start:.2f}-{s.end:.2f} s)")
            length = min(c["end_sec"], s.end) - max(c["start_sec"], s.start)
            if length > dur["max_sec"]:
                errs.append(f"lasts {length:.2f} s; a clip lasts at most {dur['max_sec']:.0f} s")
            covered.add(s.number)
        ind = c["indicators"]
        if ind["human_present"] == "no" and "yes" in (ind["face_visible"], ind["clear_facial_expression"],
                                                      ind["interacts_with_product"]):
            errs.append("face_visible, clear_facial_expression and interacts_with_product must be 'no' "
                        "when human_present is 'no'")
        if errs:
            res.bad_clips[i] = errs
            res.errors += [f"clips[{i}] (shot {c['shot']}, {c['start_sec']}-{c['end_sec']} s): {e}" for e in errs]
    min_shot = rules.get("every_shot_covered")["min_shot_sec"]
    for s in shots:
        if s.end - s.start >= min_shot and s.number not in covered:
            res.errors.append(f"shot {s.number} ({s.start:.2f}-{s.end:.2f} s) has no candidate clip")
    return res


def correction_message(errors: list[str]) -> str:
    return ("Your answer has these errors:\n- " + "\n- ".join(errors)
            + "\nReturn the complete corrected JSON object (all clips), with no other text.")


# ----------------------------------------------------------------------------- ensemble stage B
def clip_indicators_schema() -> dict:
    """Second opinion on fixed candidate clips: only the indicator answers and hook types per clip index."""
    full = clip_schema()["properties"]["clips"]["items"]["properties"]
    item = {"type": "object", "additionalProperties": False, "required": ["index", "indicators", "hook_types"],
            "properties": {"index": {"type": "integer"}, "indicators": full["indicators"],
                           "hook_types": full["hook_types"]}}
    return {"type": "object", "additionalProperties": False, "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": item}}}


def validate_indicator_answer(data: dict, n_clips: int) -> list[str]:
    """Semantic errors of a stage-B answer (the schema is checked before)."""
    errs: list[str] = []
    idx = [c["index"] for c in data["clips"]]
    if sorted(idx) != list(range(n_clips)):
        errs.append(f"answer every clip index 0-{n_clips - 1} exactly once (got {sorted(idx)})")
    for c in data["clips"]:
        ind = c["indicators"]
        if ind["human_present"] == "no" and "yes" in (ind["face_visible"], ind["clear_facial_expression"],
                                                      ind["interacts_with_product"]):
            errs.append(f"clip {c['index']}: face_visible, clear_facial_expression and interacts_with_product "
                        "must be 'no' when human_present is 'no'")
    return errs
