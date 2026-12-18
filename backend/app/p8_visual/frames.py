"""DFD 8.0 pure rules: frame candidates from library clips, frame time, dark-frame filter and the code frame score.

The model only answers fixed-option questions about each frame (copy.py); this module turns those answers into a
frame score and picks the frame. All thresholds and weights come from config/settings/visual.json.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.rules import load_settings
from app.p4_planning.selection import ClipInfo
from app.p5_render.overlays import lower_for


@dataclass
class FrameCandidate:
    label: str  # F1, F2, ... (what the model sees)
    clip: ClipInfo
    role: str  # role whose score ranked the clip
    role_score: float
    time_sec: float
    time_basis: dict
    luma: float | None = None
    image: Path | None = None  # full-resolution frame (layout)
    model_image: Path | None = None  # downscaled copy sent to the model
    answers: dict = field(default_factory=dict)
    score: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"label": self.label, "clip_id": self.clip.clip_id, "shot_id": self.clip.shot_id,
                "media_id": self.clip.media_id, "clip_bounds": [self.clip.start, self.clip.end], "role": self.role,
                "role_score": round(self.role_score, 4), "time_sec": self.time_sec, "time_basis": self.time_basis,
                "mean_luma": self.luma, "answers": self.answers, "frame_score": self.score,
                "product_position": self.clip.tags.get("product_position", "center")}


def best_role(clip: ClipInfo, roles: list[str]) -> tuple[str, float] | None:
    scored = [(r, clip.role_scores[r]) for r in roles if r in clip.role_scores]
    return max(scored, key=lambda x: x[1]) if scored else None


def rank_candidates(clips: list[ClipInfo], cand_cfg: dict) -> list[tuple[ClipInfo, str, float]]:
    """Clips whose best candidate-role score reaches the threshold, best first, one per source shot, top_k."""
    ranked = []
    for c in clips:
        br = best_role(c, cand_cfg["roles"])
        if br is not None and br[1] >= cand_cfg["min_role_score"]:
            ranked.append((c, br[0], br[1]))
    ranked.sort(key=lambda x: (-x[2], x[0].clip_id))
    out, shots = [], set()
    for c, r, s in ranked:
        if cand_cfg.get("one_per_source_shot") and c.shot_id in shots:
            continue
        shots.add(c.shot_id)
        out.append((c, r, s))
        if len(out) == cand_cfg["top_k"]:
            break
    return out


def frame_time(clip: ClipInfo, role: str, time_cfg: dict,
               evidence_features: dict[str, list[str]]) -> tuple[float, dict]:
    """The observed moment of the role's first listed evidence feature (R8 at_sec) inside the clip, else the middle."""
    if time_cfg.get("mode") == "evidence":
        for f in evidence_features.get(role, []):
            t = clip.anchors.get(f)
            if t is not None and clip.start <= t <= clip.end:
                return round(t, 3), {"basis": "evidence", "feature": f, "at_sec": t}
    return round((clip.start + clip.end) / 2, 3), {"basis": time_cfg.get("fallback", "clip_middle")}


def drop_dark(cands: list[FrameCandidate], min_luma: float) -> tuple[list[FrameCandidate], list[str]]:
    """Drop frames darker than min_luma; if that would drop every frame, keep them all."""
    keep = [c for c in cands if c.luma is None or c.luma >= min_luma]
    if not keep:
        return cands, ["every candidate frame is darker than min_mean_luma; none dropped"]
    return keep, [f"{c.label} (clip {c.clip.clip_id}) dropped: mean luma {c.luma:.1f} < {min_luma}"
                  for c in cands if c not in keep]


def score_frame(answers: dict, weights: dict) -> dict:
    terms = {k: float(weights[k].get(str(answers.get(k)), 0.0)) for k in weights if k != "tie_break"}
    return {"total": round(sum(terms.values()), 4), "terms": terms}


def pick_frame(cands: list[FrameCandidate], weights: dict) -> FrameCandidate:
    """Highest frame score; ties broken by the clip's role score, then by order (best-ranked clip first)."""
    for c in cands:
        c.score = score_frame(c.answers, weights)
    return max(enumerate(cands), key=lambda ic: (ic[1].score["total"], ic[1].role_score, -ic[0]))[1]


def choose_cta(brief_cta: str | None, model_cta: str | None, source: str) -> tuple[str, str]:
    """Ç-19: the brief's CTA wins when it is set (brief_first); otherwise the model's."""
    if source == "brief_first" and brief_cta and brief_cta.strip():
        return brief_cta.strip(), "brief"
    return (model_cta or "").strip(), "model"


def claim_terms_by_language(value: list[str] | dict) -> dict[str, list[str]]:
    """selection.json claim_terms: a list (English terms, the older form) or {language: [terms]}."""
    return {"en": list(value)} if isinstance(value, list) else {k: list(v) for k, v in value.items()}


def claim_hits(text: str, claim_terms: list[str] | dict, match: dict | None = None) -> list[str]:
    """Claim terms (R9) in the text, every language's terms checked (a Turkish ad may still carry an English claim).
    Language-aware lower case; Unicode word boundaries; `stem` languages (visual.json claim_match) match a term
    followed by suffixes (Turkish: kalıcı → kalıcıdır), `word` languages only the whole word."""
    match = match if match is not None else load_settings("visual").get("claim_match")
    hits = []
    for lang, terms in claim_terms_by_language(claim_terms).items():
        low = lower_for(text, lang)
        tail = "" if match.get(lang, "word") == "stem" else r"(?!\w)"
        hits += [w for w in terms if re.search(rf"(?<!\w){re.escape(lower_for(w, lang))}{tail}", low)]
    return list(dict.fromkeys(hits))


def headline_errors(text: str, cfg: dict, claim_terms: list[str] | dict) -> list[str]:
    errs = []
    t = (text or "").strip()
    if not t:
        errs.append("headline is empty")
    if len(t) > cfg["max_chars"]:
        errs.append(f"headline has {len(t)} characters; the limit is {cfg['max_chars']}")
    if len(t.split()) > cfg["max_words"]:
        errs.append(f"headline has {len(t.split())} words; the limit is {cfg['max_words']}")
    hits = claim_hits(t, claim_terms)
    if hits:
        errs.append(f"headline contains claim terms not allowed (R9): {', '.join(hits)}")
    return errs
