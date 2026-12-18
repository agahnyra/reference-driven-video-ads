"""Claims beyond the verified facts (R9).

The other copy checks miss a claim such as "it never breaks" when no verified fact states it: fact_check reads
numbers only, claim_terms is a fixed word list and say_show only knows the listed facts. The model only observes
(config/instructions/plan_claim_check.md): for each line (a voiceover sentence or an on-screen headline) it answers
whether the line claims more about the product than the verified information (PROJECT.facts, the brief, the offers
and the call to action), with a fixed answer (yes / no / unclear), the quoted span and a short reason.

Code validates the answer (every line once, the span copied from the line; errors back at most twice, T3.5) and
decides the level by who wrote the line (selection.json claim_check.levels): the model's copy blocks (sent back to
its correction rounds, then a remaining error), the editor's copy (UC12) warns. Nothing is scored. Text only; the
pass runs through route_task, as headline_subject does, so llm.json stays unchanged and the model configuration
evaluated in RQ1 stays fixed (report §3.7). A failed observation gates nothing; it is recorded.

The end-card copy (the brand kit's tagline and the offer chips) is checked too: the render module calls
end_card_record with the copy it draws. The author is the brand kit, whose claims block, because the card text is
shown in every ad and nobody re-reads it per plan. A single call can answer differently on identical text, so the
end-card copy is observed end_card.repeats times and each line takes the answer of at least min_answer_votes calls
(else unclear, a warning), like the N-11 listening gate. The question is asked against the project-level part of
the brief context (end_card.context_keys), since the card is the same in every brief, and the verdict is stored
once per (project, card text, facts, instruction) under end_card.cache_dir, so every render of a set reads the
same answers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import load_instruction, load_settings
from app.p4_planning.rules import Issue

log = logging.getLogger(__name__)
TASK = "plan_claim_check"
KEY = "claim_check"
KINDS = {"voiceover": "voiceover sentence", "headline": "on-screen headline", "end_card": "end-card text"}


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "").replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", t).strip(" \t\n\"'“”‘’.,;:!?")


@dataclass(frozen=True)
class Line:
    kind: str  # voiceover | headline
    ref: int  # sentence number (1-based), slot number, or end-card line number
    text: str
    field: str = ""  # end_card: the copy field (tagline | offers)

    @property
    def key(self) -> tuple:
        return (self.kind, _norm(self.text))

    def where(self) -> str:
        if self.kind == "end_card":
            return f"end-card {self.field or 'text'}"
        return f"sentence {self.ref}" if self.kind == "voiceover" else f"slot {self.ref} headline"


def schema(cfg: dict) -> dict:
    item = {"type": "object", "additionalProperties": False, "required": ["index", "answer", "span", "reason"],
            "properties": {"index": {"type": "integer"}, "answer": {"type": "string", "enum": cfg["options"]},
                           "span": {"type": "string"}, "reason": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["lines"],
            "properties": {"lines": {"type": "array", "items": item}}}


def validate(data: dict, lines: list[Line], cfg: dict) -> list[str]:
    """Semantic errors (sent back to the model); ``lines[k]`` is index k."""
    no = cfg["options"][1]
    errs: list[str] = []
    seen: dict[int, int] = {}
    for a in data.get("lines", []):
        seen[a["index"]] = seen.get(a["index"], 0) + 1
    errs += [f"line {k}: answered {n} times (answer every line once)" for k, n in seen.items() if n > 1]
    errs += [f"line {k}: no such line index (valid: 0-{len(lines) - 1})" for k in seen if not 0 <= k < len(lines)]
    errs += [f"line {k}: missing (answer every listed line)" for k in range(len(lines)) if k not in seen]
    for a in data.get("lines", []):
        k = a["index"]
        if not 0 <= k < len(lines):
            continue
        if not (a.get("reason") or "").strip():
            errs.append(f"line {k}: give a short reason")
        if a["answer"] != no and not (sp := _norm(a.get("span") or "")):
            errs.append(f"line {k}: copy the words that make the claim into span")
        elif a["answer"] != no and sp not in _norm(lines[k].text):
            errs.append(f"line {k}: span '{a.get('span')}' is not in the line; copy it character for character")
    return errs


def request_text(lines: list[Line], verified: str, offers: list[str], cta: str | None) -> str:
    out = [verified, "", "Verified offers and call to action (always allowed): "
           + "; ".join([*offers, *([cta] if cta else [])] or ["none"]), "", "Lines to check (answer every one by "
           "its index):"]
    out += [f"  line {k} ({KINDS[ln.kind]}): {ln.text!r}" for k, ln in enumerate(lines)]
    return "\n".join(out)


def findings(answers: dict[tuple, dict], lines: list[Line], cfg: dict, author: str) -> list[dict]:
    """The lines whose answer has a level for this author (model | editor): {line, level, message, answer}."""
    out = []
    for ln in lines:
        a = answers.get(ln.key)
        level = (cfg["levels"].get(author) or {}).get(a["answer"]) if a else None
        if not level:
            continue
        say = "claims" if a["answer"] == cfg["options"][0] else "may claim"
        out.append({"kind": ln.kind, "ref": ln.ref, "level": level, "answer": a["answer"], "span": a["span"],
                    "message": f"{ln.where()}: '{a['span']}' {say} more than the verified facts state "
                               f"(observed: {a['reason']}); say only what the facts and the brief state (R9)"})
    return out


@dataclass
class ClaimCheck:
    """Observes each new line text once (cached by kind and text) and keeps the answers for plan_meta (R8)."""
    project_id: int | None
    verified: str  # the brief context block with the verified facts
    offers: list[str] = field(default_factory=list)
    cta: str | None = None
    answers: dict[tuple, dict] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.settings = load_settings("selection")
        self.cfg = self.settings.get(KEY) if KEY in self.settings.items else {"enabled": False}

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    def check(self, lines: list[Line], author: str) -> list[dict]:
        if not self.enabled:
            return []
        new = list({ln.key: ln for ln in lines if ln.key not in self.answers and _norm(ln.text)}.values())
        if new and _may_call():
            self.observe(new)
        return findings(self.answers, lines, self.cfg, author)

    def headline_issues(self, planned: list, author: str) -> list[Issue]:
        """``text_check`` of the selection rounds: the model's headlines with a claim beyond the facts go back to
        it with the observed reason (levels.model)."""
        f = self.check(headline_lines(planned), author)
        return [Issue(KEY, x["level"], [x["ref"] - 1], x["message"], self.settings.source(KEY), self.settings.ref(KEY))
                for x in f]

    def headline_records(self, planned: list, slot_ids: list[int], author: str) -> dict:
        """plan_meta.claim_check.headlines {slot_id: answer + author} for the final slots (R8)."""
        out = {}
        for s, sid in zip(planned, slot_ids, strict=True):
            ln = Line("headline", s.index + 1, s.on_screen_text or "")
            if ln.key in self.answers:
                out[str(sid)] = {**self.answers[ln.key], "author": author}
        return out

    def observe(self, lines: list[Line]) -> None:
        from app.core.llm.router import NoProviderAvailable, run_task
        from app.p3_analysis.members import ask_validated

        ins = load_instruction(TASK)
        sch = schema(self.cfg)
        rounds = load_settings("llm").get("max_correction_rounds")
        parts = [TextPart(request_text(lines, self.verified, self.offers, self.cta))]

        def attempt(provider: LLMProvider, pcfg: dict):
            data, left, used, logs = ask_validated(
                provider, system=ins.text, parts=parts, schema=sch, task=TASK,
                validate=lambda d: validate(d, lines, self.cfg),
                correction=lambda errs: "Your answer has these errors; return the corrected full JSON:\n- "
                                        + "\n- ".join(errs),
                max_tokens=pcfg.get("max_tokens", 4000), rounds=rounds)
            return data, left, used, provider.model_id()

        try:
            out = run_task(self.cfg["route_task"], attempt, project_id=self.project_id)
        except (NoProviderAvailable, Exception) as e:  # recorded; nothing is gated on it
            log.warning("claim check: %s", str(e))
            self.failed.append(str(e)[:300])
            return
        data, left, used, model = out.result
        bad = {int(m.group(1)) for e in left if (m := re.match(r"line (\d+):", e))}
        for a in data.get("lines", []):
            k = a["index"]
            if not 0 <= k < len(lines) or k in bad:
                continue
            self.answers[lines[k].key] = {"text": lines[k].text, "answer": a["answer"],
                                          "span": (a.get("span") or "").strip(), "reason": a["reason"].strip(),
                                          "model_version": model, "instruction": f"{TASK}@{ins.version}",
                                          "rules": f"selection@{self.settings.version}", "correction_rounds": used}

    def record(self, lines: list[Line], author: str) -> dict:
        """plan_meta record: the answers of these lines, the author and failures (R8)."""
        rows = [{"kind": ln.kind, "ref": ln.ref, **({"field": ln.field} if ln.field else {}), **self.answers[ln.key]}
                for ln in lines if ln.key in self.answers]
        return {"author": author, "lines": rows, "failed": self.failed[:3]} if (rows or self.failed) else {}


def _may_call() -> bool:
    """Whether a provider may be asked: always outside pytest; under pytest only an injected provider (registry
    override), so a test run makes no real provider call."""
    from app.core.llm import registry

    return not os.environ.get("PYTEST_CURRENT_TEST") or registry._override is not None


def headline_lines(planned: list) -> list[Line]:
    return [Line("headline", s.index + 1, s.on_screen_text) for s in planned if (s.on_screen_text or "").strip()]


def voiceover_lines(sentences: list[dict]) -> list[Line]:
    return [Line("voiceover", i + 1, str(x.get("text") or "")) for i, x in enumerate(sentences)]


def store_headline(meta: dict, slot_id: int, text: str | None, cc: ClaimCheck, author: str) -> dict:
    """plan_meta with the headline answer of one slot (an editor's edit, UC12), or the record dropped when the
    text is gone or was not observed (a failure is kept in failed)."""
    rec = dict((meta or {}).get(KEY) or {})
    heads = dict(rec.get("headlines") or {})
    heads.pop(str(slot_id), None)
    ln = Line("headline", 0, text or "")
    if text and ln.key in cc.answers:
        heads[str(slot_id)] = {**cc.answers[ln.key], "author": author}
    rec["headlines"] = heads
    if cc.failed:
        rec["failed"] = [*rec.get("failed", []), *cc.failed][-3:]
    return {**(meta or {}), KEY: rec}


def claim_issues(record: dict | None, slots: list[tuple[int, int, str | None]]) -> list[dict]:
    """recheck (pure): the stored headline answers whose text is still on the slot, as issues at the level of
    their author (slots: (slot_id, index, current text))."""
    settings = load_settings("selection")
    if KEY not in settings.items or not (cfg := settings.get(KEY)).get("enabled"):
        return []
    heads = (record or {}).get("headlines") or {}
    out = []
    for sid, k, text in slots:
        a = heads.get(str(sid))
        if not a or not text or _norm(a.get("text") or "") != _norm(text):
            continue
        ln = Line("headline", k + 1, text)
        for x in findings({ln.key: a}, [ln], cfg, a.get("author", "model")):
            out.append(Issue(KEY, x["level"], [k], x["message"], settings.source(KEY), settings.ref(KEY)).as_dict())
    return out


def for_brief(db: Any, brief: Any, offers: list[str] | None = None,
              keys: list[str] | None = None) -> ClaimCheck:
    """A ClaimCheck with the brief's verified information (brief context block, PROJECT.facts, offers, CTA);
    ``keys`` (end_card.context_keys) keeps only those brief_context items, the project-level part."""
    from app.models import Project
    from app.p1_brief.context import brief_context, render_context

    project = db.get(Project, brief.project_id) if getattr(brief, "project_id", None) else None
    ctx = brief_context(brief, project)
    if keys is not None:
        ctx = {k: v for k, v in ctx.items() if k in keys}
    return ClaimCheck(getattr(project, "project_id", None), render_context(ctx),
                      list(offers or []), getattr(brief, "cta_text", None))


def end_card_lines(copy: dict | None, fields: list[str], only_from: dict | None = None) -> list[Line]:
    """The drawn end-card copy to check ({tagline: str, offers: [str], cta: str, cta_source: str, ...}): one line per
    text of the listed fields (selection claim_check.end_card.fields; addresses and the name make no claim). A field
    in only_from is asked only when the copy's `<field>_source` names that source: the CTA is asked only when the
    brand kit wrote it, since the brief's CTA is verified information."""
    out: list[Line] = []
    for f in fields:
        if f in (only_from or {}) and (copy or {}).get(f"{f}_source") != only_from[f]:
            continue
        v = (copy or {}).get(f)
        for t in ([v] if isinstance(v, str) else list(v or [])):
            if _norm(str(t or "")):
                out.append(Line("end_card", len(out) + 1, str(t), f))
    return out


def _line_id(ln: Line) -> str:
    return f"{ln.kind}|{ln.field}|{_norm(ln.text)}"


def vote_key(check: ClaimCheck, lines: list[Line], ec: dict, instruction: str) -> str:
    """Cache key: one end-card verdict per project, card text, verified information, instruction, route and vote
    rule (the llm.json version stands for the routed model)."""
    blob = {"project": check.project_id, "verified": check.verified, "offers": check.offers, "cta": check.cta,
            "lines": [_line_id(ln) for ln in lines], "instruction": instruction,
            "options": check.cfg["options"], "route_task": check.cfg["route_task"],
            "llm": load_settings("llm").version, "repeats": ec["repeats"], "min_votes": ec["min_answer_votes"]}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def _vote_path(key: str, ec: dict) -> Path:
    from app.core import storage

    return storage.abspath(f"{ec['cache_dir']}/{key}.json")


def tally(votes: list[dict], cfg: dict, ec: dict) -> dict | None:
    """The line's answer from its call answers (pure): the option with at least min_answer_votes, else the last
    option (unclear) with the counts as the reason; None with fewer answers than min_answer_votes (unobserved)."""
    need = int(ec["min_answer_votes"])
    if len(votes) < need:
        return None
    counts = Counter(v["answer"] for v in votes)
    top, c = max(counts.items(), key=lambda kv: (kv[1], -cfg["options"].index(kv[0])))
    tallied = {o: counts.get(o, 0) for o in cfg["options"]}
    if c >= need:
        return {**next(v for v in votes if v["answer"] == top), "votes": tallied, "repeats": int(ec["repeats"])}
    split = ", ".join(f"{o} {n}" for o, n in tallied.items())
    return {**votes[0], "answer": cfg["options"][-1], "span": "", "votes": tallied, "repeats": int(ec["repeats"]),
            "reason": f"no answer reached {need} of {len(votes)} calls ({split})"}


def majority(check: ClaimCheck, lines: list[Line], ec: dict) -> dict:
    """The end-card answers by majority of end_card.repeats calls, read from the stored verdict when the same
    question was already decided. Fills check.answers and returns {key, repeats, calls_ok, cached}."""
    ins = load_instruction(TASK)
    key = vote_key(check, lines, ec, f"{TASK}@{ins.version}")
    path = _vote_path(key, ec)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for ln in lines:
                a = data["answers"].get(_line_id(ln))
                if a:
                    check.answers[ln.key] = a
            return {**data["vote"], "key": key, "cached": True}
        except (json.JSONDecodeError, KeyError, TypeError):
            log.warning("claim check: unreadable stored verdict %s", key)
    n = int(ec["repeats"])
    if not _may_call():
        return {"repeats": n, "calls_ok": 0, "min_answer_votes": int(ec["min_answer_votes"]), "key": key,
                "cached": False}
    votes: dict[tuple, list[dict]] = {ln.key: [] for ln in lines}
    ok = 0
    for _ in range(n):
        check.answers = {}
        check.observe(lines)
        if check.answers:
            ok += 1
        for ln in lines:
            if ln.key in check.answers:
                votes[ln.key].append(check.answers[ln.key])
    check.answers = {}
    for ln in lines:
        a = tally(votes[ln.key], check.cfg, ec)
        if a is not None:
            check.answers[ln.key] = a
    vote = {"repeats": n, "calls_ok": ok, "min_answer_votes": int(ec["min_answer_votes"])}
    if all(ln.key in check.answers for ln in lines):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "vote": vote, "project_id": check.project_id, "lines": [_line_id(ln) for ln in lines],
            "answers": {_line_id(ln): check.answers[ln.key] for ln in lines},
            "decided_at": datetime.now(UTC).isoformat()}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {**vote, "key": key, "cached": False}


def end_card_record(db: Any, brief: Any, copy: dict | None) -> dict:
    """Observe the end-card copy the render module draws against the brief's verified information.

    Called by the render module. No offer is allowed in advance: the offer chips are abbreviations of facts and are
    checked against them. The question uses the project-level context (end_card.context_keys) and the majority of
    end_card.repeats calls, stored once per question (``majority``). Returns the record for the edit report,
    {author, lines, findings, failed, vote}, or {} when there is nothing to check or the check is off. A failed
    observation is recorded in failed and gates nothing here; render QA gates through end_card_check."""
    settings = load_settings("selection")
    cfg = settings.get(KEY) if KEY in settings.items else {"enabled": False}
    if not cfg.get("enabled"):
        return {}
    ec = cfg["end_card"]
    lines = end_card_lines(copy, ec["fields"], ec.get("only_from"))
    if not lines:
        return {}
    check = for_brief(db, brief, keys=ec.get("context_keys"))
    vote = majority(check, lines, ec)
    found = findings(check.answers, lines, check.cfg, ec["author"])
    return {**(check.record(lines, ec["author"]) or {"author": ec["author"], "lines": [], "failed": []}),
            "findings": found, "vote": vote}


def end_card_check(record: dict | None, copy: dict | None) -> dict:
    """Render QA check (pure): the stored end-card answers whose text is still drawn, as claim_check issues.

    Issues take the level of their author under the current settings; drawn texts with no stored answer are
    returned as unobserved."""
    settings = load_settings("selection")
    if KEY not in settings.items or not (cfg := settings.get(KEY)).get("enabled"):
        return {"issues": [], "unobserved": []}
    lines = end_card_lines(copy, cfg["end_card"]["fields"], cfg["end_card"].get("only_from"))
    answers = {Line("end_card", 0, r.get("text") or "").key: r
               for r in (record or {}).get("lines") or [] if r.get("kind") == "end_card"}
    author = (record or {}).get("author") or cfg["end_card"]["author"]
    issues = [Issue(KEY, x["level"], [], x["message"], settings.source(KEY), settings.ref(KEY)).as_dict()
              for x in findings(answers, lines, cfg, author)]
    return {"issues": issues, "unobserved": [ln.text for ln in lines if ln.key not in answers]}
