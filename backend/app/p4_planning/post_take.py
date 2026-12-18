"""Post-take fit: repair the headline errors a voiceover take leaves, without touching the take.

After a take, the voice-led cuts and the real word times can break text_on_word, text_reading_time and
text_coverage. This service fixes them in code: headlines only — never the script, a cut, a slot length, a clip or
an in-point — so the take, the music timeline and the payoff bar stay as built. The audio module calls
post_take_fit after a generated take when audio.json voiceover_delivery.post_take_fit is on.

Candidates per slot, all deterministic (no model writes copy):
- a shorter headline: a run of the headline's own words that still holds its spoken keyword ("Lightning strikes"
  -> "Lightning", "Telefon tutucu 360°" -> "Telefon tutucu"; a trailing ? or ! may go);
- no headline on the slot;
- on a slot where a sentence starts: a run of two or three of that sentence group's own words, starting and ending
  on a content word, inside one clause and without a joining word ("Play your cards").

selection.json post_take_fit holds the limits. A headline sits only on a slot where a sentence starts (narration
anchors), always says a word its sentence group speaks (narration.keyword_spoken) and is never a bare count (render
qa.n13_content_free). The search is greedy over the pure rule check (rules.check_plan with the take's words, as
recheck runs it): each round applies the one edit that removes the most errors, for at most ``rounds`` rounds.
A set of edits is applied only when the full gate (recheck and the take's say_show, as rebase_versions judges a
take) has no error on the edited headlines; it is tried in a savepoint before anything is written. Applied edits go
through update_slot (FEEDBACK, change log with the reason, claim check of an edited headline, R6/R8). The narration
fingerprint is then refreshed with the script unchanged, so the audio module's ensure_narration keeps the script;
the refresh is logged."""
from __future__ import annotations

import re
from dataclasses import replace

from sqlalchemy.orm import Session

from app.core.rules import load_settings
from app.models import Brief, Plan, Project
from app.p4_planning.rules import blocks, errors

FIXABLE = ("text_on_word", "text_reading_time", "text_coverage", "text_breath", "headline_length")
MARKS = ".,;:?!…\"'“”‘’()«»"


def _tokens(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text or "")
    return [t for t in (w.strip(MARKS) for w in text.split()) if t]


def _cap(text: str, lang: str) -> str:
    if not text:
        return text
    first = "İ" if lang.startswith("tr") and text[0] == "i" else text[0].upper()
    return first + text[1:]


def _content(word: str, stop: set[str]) -> bool:
    w = word.strip(MARKS)
    return len(w) >= 4 and w.isalpha() and w.lower() not in stop


def shorter(headline: str, lang: str, stop: set[str]) -> list[str]:
    """Runs of the headline's own words, most kept first: the headline without a closing ? or !, then shorter runs
    that start and end on a content word, longest first; at equal length the run that keeps the headline's head word
    first (Turkish: its last word, the verb or head noun; otherwise its first word, the imperative or subject)."""
    words = headline.split()
    out = []
    bare = headline.rstrip("?!").rstrip()
    if bare and bare != headline:
        out.append(bare)
    head = len(words) - 1 if lang.startswith("tr") else 0
    for n in range(len(words) - 1, 0, -1):
        runs = [i for i in range(len(words) - n + 1)
                if _content(words[i], stop) and _content(words[i + n - 1], stop)]
        for i in sorted(runs, key=lambda i: not (i <= head < i + n)):
            if n == 1 and i != head:  # one word alone only when it is the head word ("Lightning", "Bastır")
                continue
            c = " ".join(words[i:i + n]).strip(",;:")
            c = _cap(c, lang) if i else c
            if c and c not in out and c != headline:
                out.append(c)
    return out


def spoken_runs(group_text: str, lang: str, stop: set[str], cfg: dict) -> list[str]:
    """Runs of ``fill_min_words`` to ``fill_max_words`` words of a sentence group in spoken order, at most
    ``fill_limit``: they start and end on a content word (four letters or more, alphabetic, not a stopword), never
    cross a clause mark (, ; : . ? !) and hold none of ``join_words`` (a lone word reads as a label; 'Traveler and
    play' joins two clauses)."""
    raw = [w for w in re.sub(r"\[[^\]]*\]", " ", group_text or "").split() if w.strip(MARKS)]
    toks = [w.strip(MARKS) for w in raw]
    ends = [w.rstrip("\"'’”)»")[-1:] in ",;:.?!…" for w in raw]
    joins = {w.lower() for w in (cfg.get("join_words") or {}).get(lang.split("-")[0], [])}
    out = []
    for i in range(len(toks)):
        if not _content(toks[i], stop):
            continue
        for n in range(int(cfg["fill_min_words"]), int(cfg["fill_max_words"]) + 1):
            j = i + n - 1
            if j >= len(toks) or any(ends[i:j]) or any(t.lower() in joins for t in toks[i:j + 1]):
                break
            if _content(toks[j], stop):
                c = _cap(" ".join(toks[i:j + 1]), lang)
                if c not in out:
                    out.append(c)
    return out[:int(cfg["fill_limit"])]


def _errors(issues) -> list:
    return errors(issues)


def search(planned: list, check, anchors: dict[int, str], lang: str, ok, stop: set[str], cfg: dict
           ) -> tuple[list, dict[int, str | None]]:
    """Greedy, pure: ``check(planned) -> issues``; ``anchors`` plan position -> its sentence group's text (the slots
    where a sentence starts); ``ok(text, position) -> bool`` (keyword spoken, not a bare count). Returns the final
    issues and the edits {position: new headline or None}."""
    cur, edits = list(planned), {}
    issues = check(cur)
    for _ in range(int(cfg["rounds"])):
        errs = _errors(issues)
        if not errs or any(e.rule not in FIXABLE for e in errs):
            break
        near = sorted({k for e in errs for s in e.slots for k in (s - 1, s, s + 1) if 0 <= k < len(cur)})
        best = None
        for k in near:
            have = cur[k].on_screen_text
            cands: list[str | None] = []
            if have:  # keep as much of the headline as fixes it, then no headline, then the voice's own words
                cands += [*shorter(have, lang, stop), None]
            if k in anchors:  # spoken order: the earliest words of the group first
                cands += [c for c in spoken_runs(anchors[k], lang, stop, cfg) if c != have]
            for rank, c in enumerate(cands):
                if c is not None and (k not in anchors or not ok(c, k)):
                    continue
                trial = list(cur)
                trial[k] = replace(cur[k], on_screen_text=c)
                got = check(trial)
                score = (len(_errors(got)), rank, k)
                if best is None or score < best[0]:
                    best = (score, k, c, trial, got)
        if best is None or best[0][0] >= len(errs):
            break
        _, k, c, cur, issues = best
        edits[k] = c
    return issues, edits


def post_take_fit(db: Session, plan: Plan, user_id: int | None, reason: str) -> dict:
    """{"fixed": [{slot_id, position, before, after}], "residual": [error messages], "applied": bool, "at", "take"}.
    Writes only when the gate ends with no error; otherwise nothing changes and the residual names the errors."""
    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc
    from app.p4_planning.rules import check_plan
    from app.p5_render.qa import n13_content_free, n13_fact_keys

    meta = plan.plan_meta or {}
    au = meta.get("audio") or {}
    out = {"fixed": [], "residual": [], "applied": False, "at": svc.now_iso(), "take": au.get("built_at")}
    if plan.status != "draft":
        out["residual"] = [f"the plan is {plan.status}: post-take fit edits draft plans only"]
        return out
    words = svc.take_words(meta)
    v = nar.stored(plan)
    if not words or not v:
        out["residual"] = ["no current take of the stored script"]
        return out
    gate = _gate(db, plan, words)
    if not gate:
        out["applied"] = True
        return out
    if any(r not in FIXABLE for r, _ in gate):
        out["residual"] = [m for _, m in gate]
        return out
    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id)
    lang = nar.context(db, plan)[3].lang
    rows = svc.plan_slots(db, plan)
    pos = {s.slot_id: k for k, (_, s) in enumerate(rows)}
    groups: dict[int, list[str]] = {}
    at = None
    for x in v.get("sentences") or []:
        sid = (x.get("anchor") or {}).get("slot_id")
        at = pos.get(sid, at) if sid is not None else at
        if at is not None:
            groups.setdefault(at, []).append(str(x.get("text") or ""))
    starts = {pos[(x.get("anchor") or {}).get("slot_id")] for x in v.get("sentences") or []
              if (x.get("anchor") or {}).get("slot_id") in pos}
    anchors = {k: " ".join(groups.get(k, [])) for k in starts}
    ncfg = nar.cfg_of()
    qn = load_settings("qa").get("naturalness")["n13"]
    keys = n13_fact_keys([*(getattr(project, "facts", None) or []), brief.product_name or "", brief.brand_name or ""],
                         qn)
    stop = {w.lower() for w in (load_settings("selection").get("script_copy").get("stopwords") or {}).get(
        lang.split("-")[0], [])} | {w.lower() for w in ncfg["keyword"]["ignore_words"]}

    def ok(text: str, k: int) -> bool:
        return nar.keyword_spoken(text, anchors.get(k, ""), ncfg) and n13_content_free(text, keys, qn) is None

    planned = svc.planned_from_db(db, plan)
    meta_terms = meta.get("category_terms")
    kw = svc.check_kwargs(db, brief, plan)
    target = svc.target_sec_of(plan, brief)

    def check(ps: list) -> list:
        return check_plan(ps, target, meta_terms, distinct_words=meta.get("distinct_setting_words"), **kw)

    issues, edits = search(planned, check, anchors, lang, ok, stop, load_settings("selection").get("post_take_fit"))
    if _errors(issues) or not edits:
        out["residual"] = [m for _, m in gate]
        return out
    sp = db.begin_nested()  # all or nothing: the full gate on the edited headlines before anything is written
    try:
        for k, text in edits.items():
            rows[k][1].on_screen_text = text
        db.flush()
        dry = _gate(db, plan, words)
    finally:
        sp.rollback()
    if dry:
        out["residual"] = [m for _, m in dry]
        return out
    why = f"{reason.strip()} (take {au.get('built_at')}, P7; headlines only, script and cuts unchanged)"
    for k, text in sorted(edits.items()):
        slot = rows[k][1]
        out["fixed"].append({"slot_id": slot.slot_id, "position": k, "before": slot.on_screen_text, "after": text})
        svc.update_slot(db, plan, slot, user_id, on_screen_text=text or "", reason=why)
    refresh_fingerprint(db, plan, user_id, why)
    final = _gate(db, plan, words)  # recheck stores the plan's issues; the take's words are unchanged
    db.commit()
    out["residual"] = [m for _, m in final]
    out["applied"] = not final
    return out


def _gate(db: Session, plan: Plan, words: list) -> list[tuple[str, str]]:
    """(rule, message) of every error the take gate sees: recheck and the take's say_show (rebase_versions)."""
    from app.p4_planning import service as svc

    errs = [(i["rule"], f"{i['rule']}: {i['message']}") for i in svc.recheck(db, plan)
            if blocks(i["level"]) and i["rule"] != "say_show_take"]  # the take's say_show is added below
    return errs + [("say_show", f"say_show (take): {e}") for e in svc.take_say_show_errors(db, plan, words)]


def refresh_fingerprint(db: Session, plan: Plan, user_id: int | None, reason: str) -> str | None:
    """Point the stored script's storyboard fingerprint at the new headlines, keeping the script word for word.

    The audio module's ensure_narration then keeps the script: no model rewrite and no estimate re-validation of a
    script the take already judged. Logged as narration_fingerprint_refreshed {before, after, reason}; commits."""
    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc

    v = nar.stored(plan)
    if not v:
        return None
    brief, slots, clips, _, _ = nar.context(db, plan)
    fp = nar.fingerprint(slots, clips, brief.cta_text)
    if v.get("storyboard") != fp:  # plan_meta.voiceover.storyboard: the fingerprint ensure_narration compares
        plan.plan_meta = {**(plan.plan_meta or {}), "voiceover": {**v, "storyboard": fp}}
        svc._log(plan, user_id, "narration_fingerprint_refreshed", before=v.get("storyboard"), after=fp,
                 **svc._why(reason))
        db.commit()
    return fp
