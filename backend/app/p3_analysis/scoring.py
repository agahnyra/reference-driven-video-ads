"""DFD 3.0 scoring engine: indicator answers -> feature scores (T3.3) -> role scores (T3.4, §3.3.3).

Pure, deterministic functions. The model never scores (report §3.3.1); every number here comes from
config/settings (feature_scoring.json, role_weights.json) and every result carries a step-by-step
trace and the source of the rule (R8, report §3.1.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.rules import Settings, load_settings

FEATURES = ("technical_quality", "aesthetics", "product_clarity", "brand_visibility", "attention", "emotion",
            "human_presence", "information_value")


@dataclass
class FeatureResult:
    feature: str
    score: int
    steps: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    ref: str = ""

    def as_dict(self) -> dict:
        return {"score": self.score, "steps": self.steps, "inputs": self.inputs, "source": self.source,
                "ref": self.ref}


@dataclass
class RoleResult:
    role: str
    score: float
    terms: list[dict] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"score": self.score, "terms": self.terms, "steps": self.steps, "sources": self.sources}


class ScoringError(ValueError):
    pass


def _ans(answers: dict, key: str) -> str:
    if key not in answers:
        raise ScoringError(f"missing indicator answer '{key}'")
    return answers[key]


def _mapped(answers: dict, key: str, mapping: dict) -> int:
    a = _ans(answers, key)
    if a not in mapping:
        raise ScoringError(f"indicator '{key}': answer '{a}' not in {sorted(mapping)}")
    return int(mapping[a])


# --------------------------------------------------------------------------- feature rules (T3.3)
def technical_quality(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
    total = sum(vals.values())
    score = max(c["min"], c["base"] - total)
    steps = [f"sum = {' + '.join(f'{k} {v}' for k, v in vals.items())} = {total}",
             f"score = max({c['min']}, {c['base']} - {total}) = {score}"]
    triggered = [k for k, bad in c["cap_if"].items() if ans.get(k) == bad]
    if triggered and score > c["cap"]:
        score = c["cap"]
        steps.append(f"cap {c['cap']} because {', '.join(f'{k}={c['cap_if'][k]}' for k in triggered)} -> {score}")
    elif triggered:
        steps.append(f"cap {c['cap']} applies ({', '.join(triggered)}); score already <= cap")
    return score, steps, vals


def aesthetics(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
    yes = sum(vals.values())
    score = max(c["min"], yes)
    return score, [f"yes answers = {yes}", f"score = max({c['min']}, {yes}) = {score}"], vals


def product_clarity(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    g = c["gate"]
    if _ans(ans, g["indicator"]) == g["absent"]:
        vals = dict.fromkeys(c["inputs"], 0)
        steps = [f"{g['indicator']} = {g['absent']} -> all values 0"]
    else:
        vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
        steps = []
    total = sum(vals.values())
    score = c["base"] + total // c["divisor"]
    steps += [f"sum = {total}", f"score = {c['base']} + floor({total} / {c['divisor']}) = {score}"]
    return score, steps, vals


def brand_visibility(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    g = c["gate"]
    if _ans(ans, g["indicator"]) == g["absent"]:
        return c["absent_score"], [f"{g['indicator']} = {g['absent']} -> score {c['absent_score']}"], {}
    vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
    total = sum(vals.values())
    score = c["base"] + total // c["divisor"]
    steps = [f"sum = {total}", f"score = {c['base']} + floor({total} / {c['divisor']}) = {score}"]
    cz = c["cap_if_zero"]
    if vals[cz["indicator"]] == 0 and score > cz["cap"]:
        score = cz["cap"]
        steps.append(f"{cz['indicator']} = 0 -> at most {cz['cap']} -> {score}")
    return score, steps, vals


def attention(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
    raw = c["base"] + sum(vals.values())
    score = min(c["max"], max(c["min"], raw))
    terms = " ".join(f"{'+' if v >= 0 else '-'} {abs(v)} ({k})" for k, v in vals.items())
    return score, [f"raw = {c['base']} {terms} = {raw}", f"limited to {c['min']}-{c['max']} -> {score}"], vals


def emotion(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    v, d, a = c["valence"], c["dominant"], c["arousal"]
    valence = _ans(ans, v["indicator"])
    val = _mapped(ans, v["indicator"], v["values"])
    dom = _mapped(ans, d["indicator"], d["values"])
    cues = {k: 1 if _ans(ans, k) == "yes" else 0 for k in a["indicators"]}
    counted = min(a["max"], sum(cues.values())) if valence == a["requires_valence"] else 0
    score = c["base"] + val + dom + counted
    steps = [f"valence {valence} -> {val}; dominant emotion {_ans(ans, d['indicator'])} -> {dom}",
             f"arousal cues {sum(cues.values())}, counted {counted}"
             + ("" if valence == a["requires_valence"] else f" (valence not {a['requires_valence']})"),
             f"score = {c['base']} + {val} + {dom} + {counted} = {score}"]
    if valence == "negative" and score > v["negative_cap"]:
        score = v["negative_cap"]
        steps.append(f"negative valence -> at most {v['negative_cap']} -> {score}")
    return score, steps, {"valence": val, "dominant_emotion": dom, **{f"arousal:{k}": x for k, x in cues.items()}}


def human_presence(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    g = c["gate"]
    if _ans(ans, g["indicator"]) == g["absent"]:
        return c["absent_score"], [f"{g['indicator']} = {g['absent']} -> score {c['absent_score']}"], {}
    vals = {k: _mapped(ans, k, m) for k, m in c["inputs"].items()}
    raw = c["base"] + sum(vals.values())
    score = min(c["max"], raw)
    return score, [f"score = min({c['max']}, {c['base']} + {sum(vals.values())}) = {score}"], vals


def information_value(ans: dict, c: dict) -> tuple[int, list[str], dict]:
    cues = {k: 1 if _ans(ans, k) == "yes" else 0 for k in c["cues"]}
    fn = 1 if _ans(ans, c["function"]) == "yes" else 0
    n = sum(cues.values())
    score = c["base"] + min(c["cues_max"], n) + fn
    return score, [f"visual cues {n}, counted {min(c['cues_max'], n)}; function {fn}",
                   f"score = {c['base']} + {min(c['cues_max'], n)} + {fn} = {score}"], {**cues, c["function"]: fn}


RULES = {
    "technical_quality": technical_quality,
    "aesthetics": aesthetics,
    "product_clarity": product_clarity,
    "brand_visibility": brand_visibility,
    "attention": attention,
    "emotion": emotion,
    "human_presence": human_presence,
    "information_value": information_value,
}


def feature_scores(answers: dict, cfg: Settings | None = None) -> dict[str, FeatureResult]:
    cfg = cfg or load_settings("feature_scoring")
    out = {}
    for f in FEATURES:
        score, steps, inputs = RULES[f](answers, cfg.get(f))
        if not 1 <= score <= 5:
            raise ScoringError(f"{f}: score {score} outside 1-5")
        out[f] = FeatureResult(f, score, steps, inputs, cfg.source(f), cfg.ref(f))
    return out


def quality_gate(scores: dict[str, int], cfg: Settings | None = None) -> tuple[bool, str | None]:
    """§3.3.2: technical quality <= 2 -> excluded, with the reason shown to the user."""
    cfg = cfg or load_settings("feature_scoring")
    g = cfg.get("quality_gate")
    s = scores[g["feature"]]
    if s <= g["exclude_at_or_below"]:
        return False, (f"{g['feature']} score {s} <= {g['exclude_at_or_below']} "
                       f"(quality gate, {cfg.source('quality_gate')})")
    return True, None


# --------------------------------------------------------------------------- role scores (T3.4)
def scale_fit(scale: str, preferred: str, cfg: Settings | None = None) -> int:
    c = (cfg or load_settings("role_weights")).get("scale_fit")
    order = c["order"]
    if scale not in order or preferred not in order:
        raise ScoringError(f"unknown scale '{scale}' / '{preferred}'")
    dist = abs(order.index(scale) - order.index(preferred))
    return c["preferred"] if dist == 0 else c["one_step"] if dist == 1 else c["other"]


def role_score(role: str, scores: dict[str, int], scale: str, goal: str, cfg: Settings | None = None,
               hook_types: dict[str, str] | None = None, dominant_hook_type: str | None = None) -> RoleResult:
    """RS(c, r) = sum w(r, f) * s(c, f) / sum w(r, f), brand weight by goal, scale fit 5/3/1.

    The +0.5 hook bonus (T3.5) applies only when an approved reference profile names a dominant hook
    type and the clip shows it.
    """
    cfg = cfg or load_settings("role_weights")
    if role not in cfg.get("roles"):
        raise ScoringError(f"unknown role '{role}'")
    brand_key = f"brand_weight_{goal}"
    if brand_key not in cfg.items:
        raise ScoringError(f"no brand weights for goal '{goal}'")
    terms: list[dict] = []
    for f, w in cfg.get("weights")[role].items():
        if f == "scale_fit":
            pref = cfg.get("preferred_scale")[role]
            s = scale_fit(scale, pref, cfg)
            terms.append({"feature": "scale_fit", "weight": w, "value": s, "note": f"{scale} vs preferred {pref}"})
        else:
            terms.append({"feature": f, "weight": w, "value": scores[f]})
    b = cfg.get(brand_key).get(role)
    if b:
        s = scores["brand_visibility"]
        if b.get("inverse"):
            terms.append({"feature": "brand_visibility", "weight": b["weight"], "value": b["inverse_base"] - s,
                          "note": f"{b['inverse_base']} - brand {s} ({goal})"})
        else:
            terms.append({"feature": "brand_visibility", "weight": b["weight"], "value": s, "note": goal})
    num = sum(t["weight"] * t["value"] for t in terms)
    den = sum(t["weight"] for t in terms)
    score = num / den
    steps = [f"({' + '.join(f'{t['weight']}*{t['value']}' for t in terms)}) / {den} = {num}/{den} = {score:.4f}"]
    sources = [cfg.source("weights"), cfg.source(brand_key)]
    if any(t["feature"] == "scale_fit" for t in terms):
        sources.append(cfg.source("scale_fit"))
    if role == "hook" and dominant_hook_type and (hook_types or {}).get(dominant_hook_type) == "yes":
        bonus = cfg.get("hook_profile_bonus")
        new = min(bonus["max"], score + bonus["bonus"])
        steps.append(f"profile dominant hook type '{dominant_hook_type}' matched: +{bonus['bonus']} "
                     f"(max {bonus['max']}) -> {new:.4f}")
        sources.append(cfg.source("hook_profile_bonus"))
        score = new
    return RoleResult(role, round(score, 4), terms, steps, sources)


def all_role_scores(scores: dict[str, int], scale: str, goal: str, cfg: Settings | None = None,
                    hook_types: dict | None = None, dominant_hook_type: str | None = None) -> dict[str, RoleResult]:
    cfg = cfg or load_settings("role_weights")
    return {r: role_score(r, scores, scale, goal, cfg, hook_types, dominant_hook_type) for r in cfg.get("roles")}
