"""Headline subject observation: does the picture show what the headline names (check N-9, planning side).

The model only observes (config/instructions/plan_headline_subject.md): for each slot with a headline it answers
whether the slot's window shows what the headline keyword names, with a fixed answer (yes / no / unclear), one
moment and a short reason. Code validates the answer (errors are sent back at most twice, T3.5) and turns ``no``
into a plan issue (selection.json headline_subject.levels), which the selection rounds send back to the planning
model with the observed reason. Nothing is scored. The pass runs through the clip-analysis provider chain
(selection.json headline_subject.route_task), as clip_state does, so llm.json stays unchanged and the model
configuration evaluated in RQ1 stays fixed (report §3.7).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.llm.base import ImagePart, LLMProvider, Part, TextPart
from app.core.rules import Settings, load_instruction, load_settings
from app.p4_planning.rules import Issue, PlannedSlot

log = logging.getLogger(__name__)
TASK = "plan_headline_subject"
KEY = "headline_subject"


# ----------------------------------------------------------------------------- pure
def keyword_of(text: str | None, hr: dict | None) -> str:
    """The headline keyword: the on-screen text without its ordinal prefix ("Birinci:") and its outer
    punctuation (the counter chips are drawn by code, selection.json headline_rules)."""
    t = (text or "").strip()
    if hr and hr.get("ordinal_prefix"):
        t = re.sub(hr["ordinal_prefix"], "", t, count=1, flags=re.IGNORECASE)
    return t.strip(" \t\n:;,.!?-–—\"'")


@dataclass
class Item:
    slot: int  # PlannedSlot.index
    clip_id: int
    media_id: int | None
    start: float  # media seconds
    end: float
    keyword: str
    description: str

    @property
    def key(self) -> tuple:
        return (self.clip_id, round(self.start, 2), round(self.end, 2), self.keyword.casefold())


def items_of(planned: list[PlannedSlot], cfg: dict, hr: dict | None) -> list[Item]:
    out = []
    for s in planned:
        k = keyword_of(s.on_screen_text, hr)
        if not k or s.role in cfg.get("exempt_roles", []) or s.pinned:
            continue
        out.append(Item(s.index, s.clip_id, s.media_id, s.in_point, s.out_point, k, s.description or ""))
    return out


def frame_times(start: float, end: float, n: int) -> list[float]:
    """``n`` stills spread inside the window (the middle of n equal parts)."""
    return [round(start + (end - start) * (k + 0.5) / n, 3) for k in range(n)]


def schema(cfg: dict) -> dict:
    item = {"type": "object", "additionalProperties": False, "required": ["index", "answer", "at_sec", "reason"],
            "properties": {"index": {"type": "integer"}, "answer": {"type": "string", "enum": cfg["options"]},
                           "at_sec": {"type": "array", "items": {"type": "number"}, "maxItems": 1},
                           "reason": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["slots"],
            "properties": {"slots": {"type": "array", "items": item}}}


def validate(data: dict, items: list[Item], cfg: dict) -> list[str]:
    """Semantic errors (sent back to the model); ``items[k]`` is index k."""
    tol, unclear = cfg["time_tolerance_sec"], cfg["options"][-1]
    errs: list[str] = []
    seen: dict[int, int] = {}
    for a in data.get("slots", []):
        seen[a["index"]] = seen.get(a["index"], 0) + 1
    errs += [f"slot {k}: answered {n} times (answer every slot once)" for k, n in seen.items() if n > 1]
    errs += [f"slot {k}: no such slot index (valid: 0-{len(items) - 1})" for k in seen if not 0 <= k < len(items)]
    errs += [f"slot {k}: missing (answer every listed slot)" for k in range(len(items)) if k not in seen]
    for a in data.get("slots", []):
        k = a["index"]
        if not 0 <= k < len(items):
            continue
        span = items[k].end - items[k].start
        if not (a.get("reason") or "").strip():
            errs.append(f"slot {k}: give a short reason naming what is visible")
        if a["answer"] != unclear and not a.get("at_sec"):
            errs.append(f"slot {k}: give the second where you saw it (at_sec), or answer {unclear}")
        for t in a.get("at_sec") or []:
            if not -tol <= t <= span + tol:
                errs.append(f"slot {k}: at_sec {t:g} is outside the part (0-{span:.2f} s)")
    return errs


def request_text(items: list[Item]) -> str:
    lines = ["Slots to check (answer every one by its index):"]
    lines += [f"  slot {k}: {it.end - it.start:.2f} s, headline keyword: {it.keyword!r}; clip: {it.description}"
              for k, it in enumerate(items)]
    return "\n".join(lines)


def issues_of(answers: dict[tuple, dict], items: list[Item], cfg: dict, settings: Settings) -> list[Issue]:
    out = []
    for it in items:
        a = answers.get(it.key)
        level = cfg["levels"].get(a["answer"]) if a else None
        if not level:
            continue
        if a["answer"] == cfg["options"][-1]:
            msg = (f"slot {it.slot + 1}: the picture may not show '{it.keyword}' (observed: {a['reason']}); "
                   "use a headline that names what this clip shows")
        else:
            msg = (f"slot {it.slot + 1}: the picture does not show '{it.keyword}' (observed: {a['reason']}); "
                   "write a headline that names what this clip shows, or pick a clip that shows it")
        out.append(Issue("headline_subject", level, [it.slot], msg, settings.source(KEY), settings.ref(KEY)))
    return out


# ----------------------------------------------------------------------------- model
@dataclass
class SubjectCheck:
    """``text_check`` of the selection rounds: observes the new (clip, window, keyword) items of each round once
    and returns the issues of every headline slot; ``records`` keeps the answers for plan_meta (R8)."""
    db: Any  # the build's session (frames read MEDIA.proxy_path)
    project_id: int | None
    hr: dict | None = None
    answers: dict[tuple, dict] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.settings = load_settings("selection")
        self.cfg = self.settings.get(KEY) if KEY in self.settings.items else {"enabled": False}

    def __call__(self, planned: list[PlannedSlot]) -> list[Issue]:
        if not self.cfg.get("enabled"):
            return []
        items = items_of(planned, self.cfg, self.hr)
        new = list({it.key: it for it in items if it.key not in self.answers}.values())
        if new:
            self.observe(new)
        return issues_of(self.answers, items, self.cfg, self.settings)

    def observe(self, items: list[Item]) -> None:
        from app.core.llm.router import NoProviderAvailable, run_task
        from app.p3_analysis.members import ask_validated

        ins = load_instruction(TASK)
        sch = schema(self.cfg)
        rounds = load_settings("llm").get("max_correction_rounds")
        try:
            parts = self.parts(items)
        except Exception as e:  # a missing proxy or frame leaves the slots unobserved
            log.warning("headline subject frames: %s", str(e))  # a string: no traceback kept alive
            self.failed.append(str(e)[:300])
            return

        def attempt(provider: LLMProvider, pcfg: dict):
            data, left, used, logs = ask_validated(
                provider, system=ins.text, parts=parts, schema=sch, task=TASK,
                validate=lambda d: validate(d, items, self.cfg),
                correction=lambda errs: "Your answer has these errors; return the corrected full JSON:\n- "
                                        + "\n- ".join(errs),
                max_tokens=pcfg.get("max_tokens", 4000), rounds=rounds)
            return data, left, used, provider.model_id()

        try:
            out = run_task(self.cfg["route_task"], attempt, project_id=self.project_id)
        except (NoProviderAvailable, Exception) as e:  # nothing is gated on a missing answer
            log.warning("headline subject observation: %s", str(e))
            self.failed.append(str(e)[:300])
            return
        data, left, used, model = out.result
        bad = {int(m.group(1)) for e in left if (m := re.match(r"slot (\d+):", e))}
        for a in data.get("slots", []):
            k = a["index"]
            if not 0 <= k < len(items) or k in bad:
                continue
            it = items[k]
            self.answers[it.key] = {"keyword": it.keyword, "answer": a["answer"], "reason": a["reason"].strip(),
                                    "at_sec": [round(it.start + t, 3) for t in a.get("at_sec") or []],
                                    "model_version": model, "instruction": f"{TASK}@{ins.version}",
                                    "rules": f"selection@{self.settings.version}", "correction_rounds": used}

    def parts(self, items: list[Item]) -> list[Part]:
        from app.core import storage
        from app.models import Media
        from app.p2_preprocess.media_io import extract_frame

        parts: list[Part] = []
        for k, it in enumerate(items):
            media = self.db.get(Media, it.media_id)
            src = storage.abspath(media.proxy_path or media.file_path)
            for t in frame_times(it.start, it.end, self.cfg["frames"]):
                rel = f"cache/headline_frames/{it.media_id}/{round(t * 1000)}_{self.cfg['frame_width']}.jpg"
                dst = storage.abspath(rel)
                if not dst.is_file():
                    extract_frame(src, t, dst, self.cfg["frame_width"])
                parts.append(ImagePart(dst, label=f"Slot {k}, {t - it.start:.2f} s"))
        parts.append(TextPart(request_text(items)))
        return parts

    def record(self, planned: list[PlannedSlot], slot_ids: list[int]) -> dict:
        """plan_meta.headline_subject {slot_id: answer} for the final slots (R8)."""
        out = {str(sid): self.answers[it.key] for it in items_of(planned, self.cfg, self.hr)
               for s, sid in zip(planned, slot_ids, strict=True) if s.index == it.slot and it.key in self.answers}
        return {"slots": out, "failed": self.failed[:3]} if (out or self.failed) else {}
