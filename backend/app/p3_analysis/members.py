"""Helpers shared by the analysis tasks that run through the provider router (`app.core.llm.router`).

- `ask_validated`: one provider, schema + semantic validation by code, errors returned to the model at
  most `rounds` times (T3.5); raises LLMInvalidOutput so the router skips the provider.
- `indicator_conservative_orders`: for the ensemble merge, the option order "least credit first" of every
  T3.3 indicator, derived from the scoring points in feature_scoring.json, so a disagreement between
  providers never raises a score (llm.json ensemble_rule).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jsonschema

from app.core.llm.base import LLMInvalidOutput, LLMProvider, Part
from app.core.rules import load_settings


@dataclass
class MemberAnswer:
    provider: str
    model_version: str
    data: dict
    input_mode: str
    correction_rounds: int
    unresolved_errors: list[str]
    logs: list[str]

    def meta(self) -> dict:
        return {"provider": self.provider, "model_version": self.model_version, "input_mode": self.input_mode,
                "correction_rounds": self.correction_rounds, "unresolved_errors": self.unresolved_errors,
                "llm_logs": self.logs}


def ask_validated(provider: LLMProvider, *, system: str, parts: list[Part], schema: dict, task: str,
                  validate: Callable[[dict], list[str]], correction: Callable[[list[str]], str], max_tokens: int,
                  rounds: int) -> tuple[dict, list[str], int, list[str]]:
    """Returns (answer, remaining semantic errors, rounds used, llm log paths)."""
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    validator = jsonschema.Draft202012Validator(schema)
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=system, parts=parts, schema=schema, max_tokens=max_tokens, task=task,
                                     history=history)
        if res.log_path:
            logs.append(res.log_path)
        errs = [f"schema: {'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
                for e in sorted(validator.iter_errors(res.data), key=lambda e: list(e.path))][:20]
        if not errs:
            errs = validate(res.data)
        if not errs or attempt == rounds:
            if any(e.startswith("schema:") for e in errs):
                raise LLMInvalidOutput(f"answer still invalid after {rounds} corrections: {errs[:3]}")
            return res.data, errs, attempt, logs
        history.append((res.raw_text, correction(errs)))
    raise AssertionError("unreachable")  # pragma: no cover


PENALTY_FEATURES = ("technical_quality",)  # T3.3: score = 5 - sum of the answers' points


def _points(feature_cfg: dict) -> dict[str, dict[str, float]]:
    """indicator -> {option: points} found in one feature's scoring config."""
    out: dict[str, dict[str, float]] = {}
    for k, v in feature_cfg.items():
        if not isinstance(v, dict):
            continue
        if k == "inputs":
            out.update({ind: m for ind, m in v.items() if isinstance(m, dict)})
        elif "indicator" in v and isinstance(v.get("values"), dict):
            out[v["indicator"]] = v["values"]
        elif "indicator" in v and "absent" in v:  # presence gate: "absent" gives the least credit
            out.setdefault(v["indicator"], {v["absent"]: 0, "__present__": 1})
    return out


def indicator_conservative_orders() -> dict[str, list[str]]:
    """T3.3 indicator -> options ordered from least to most credit (ties: settings order reversed)."""
    fs = load_settings("feature_scoring")
    inds = fs.get("indicators")
    pts: dict[str, dict[str, float]] = {}
    for f in {x.strip() for v in inds.values() for x in v["feature"].split(",")}:
        for ind, m in _points(fs.get(f)).items():
            if f in PENALTY_FEATURES:
                m = {o: -v for o, v in m.items()}
            pts.setdefault(ind, m)
    out: dict[str, list[str]] = {}
    for ind, v in inds.items():
        opts = list(v["options"])
        m = pts.get(ind)
        if m and all(o in m for o in opts):
            rank = {o: i for i, o in enumerate(reversed(opts))}
            out[ind] = sorted(opts, key=lambda o: (m[o], rank[o]))
        elif m and set(m) - {"__present__"} <= set(opts):  # presence gate
            absent = next(o for o in m if o != "__present__")
            out[ind] = [absent] + [o for o in reversed(opts) if o != absent]
        else:
            out[ind] = list(reversed(opts))  # settings list options from most to least credit
    return out


def abstain_keyframe_votes(flats: dict[str, dict[str, str]], modes: dict[str, str],
                           temporal: set[str]) -> dict[str, dict[str, str]]:
    """Drop the answers of keyframe-mode providers to temporal questions (a question key ends with
    '.<name>' or equals '<name>' for a name in `temporal`) when a video-mode provider answered them.
    Pure; clip_rules.json keyframe_abstain / final_video_review.json keyframe_abstain_output."""
    def is_temporal(q: str) -> bool:
        return q.rsplit(".", 1)[-1] in temporal

    video = [p for p, m in modes.items() if m == "video" and p in flats]
    out: dict[str, dict[str, str]] = {}
    for p, ans in flats.items():
        if modes.get(p) == "video" or not video:
            out[p] = dict(ans)
            continue
        out[p] = {q: v for q, v in ans.items()
                  if not (is_temporal(q) and any(q in flats[vp] for vp in video))}
    return out
