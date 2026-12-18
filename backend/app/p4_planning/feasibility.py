"""Concept feasibility scan: try every concept of the brief's goal in code before a set is planned.

Each concept is tried without the model: the template code would build, the candidate lists build_plan offers the
model (pairwise legal, every filter), and code's own picks, judged by check_plan. The picks are the best candidate
per slot, then a bounded repair that swaps a slot named by an error, or both slots of a pair rule, while the error
count falls. Rules that judge the model's headlines or edit treatments are left out, since the scan has none.

The first scan of a project measures every candidate window, which can take minutes per concept; later scans read
the cache. A concept is ``feasible`` when such a pick has no error; otherwise the blocking rules are reported, so a
rule conflict (for example before_after against the repeat rules) is seen before a plan is built.
Read-only: no plan is stored, no model is called. Limits: selection.json ``concept_feasibility``.
Brand-kit pins and the set's sibling filters are not applied (a scan of the library)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.rules import load_settings
from app.models import Brief, Category, Plan, Project

SETTING = "concept_feasibility"


def _trials(picks: list[int], sizes: list[int], best: list, n: int):
    """Single swaps of a slot an error names, then, for an error naming two slots (a pair rule: before_after's same
    place, a callback), every other combination of the two."""
    for i in sorted({k for e in best for k in e.slots if 0 <= k < n}):
        for j in range(sizes[i]):
            if j != picks[i]:
                yield [*picks[:i], j, *picks[i + 1:]]
    for e in best:
        two = sorted({k for k in e.slots if 0 <= k < n})
        if len(two) == 2:
            a, b = two
            for ja in range(sizes[a]):
                for jb in range(sizes[b]):
                    if ja != picks[a] and jb != picks[b]:
                        t = list(picks)
                        t[a], t[b] = ja, jb
                        yield t


def repair(n: int, sizes: list[int], errors_of, rounds: int) -> tuple[list[int], list]:
    """Code's picks: index 0 of every list, then up to ``rounds`` passes in which the first trial (``_trials``) that
    lowers the error count is kept. ``errors_of(picks) -> list[Issue]`` (errors only)."""
    picks = [0] * n
    best = errors_of(picks)
    for _ in range(rounds):
        if not best:
            break
        for trial in _trials(picks, sizes, best, n):
            e = errors_of(trial)
            if len(e) < len(best):
                picks, best = trial, e
                break
        else:
            break
    return picks, best


def scan(db: Session, brief: Brief, concepts: list[str] | None = None) -> dict:
    """The feasibility of every concept of the brief's goal (or of ``concepts``)."""
    from app.p4_planning import service as svc
    from app.p4_planning import template as tpl
    from app.p4_planning.editing import measurer
    from app.p4_planning.rules import check_plan, errors
    from app.p4_planning.selection import callback_if_short, candidate_lists, to_planned

    sel = load_settings("selection")
    cfg = sel.get(SETTING)
    tcfg = load_settings("templates")
    project = db.get(Project, brief.project_id)
    terms = svc.category_terms(db.get(Category, project.category_id))
    clips = svc.library_clips(db, project.project_id)
    svc.add_motion(db, project.project_id, clips, sel)
    measure = measurer(db, project.project_id)
    distinct = svc.place_words(clips, terms)
    channel = (brief.channels or [None])[0]
    probe = Plan(brief_id=brief.brief_id, channel=channel,
                 content_type=(brief.content_types[0] if brief.content_types else None), plan_meta={})
    made = [k for k, v in (tcfg.get("concepts") or {}).items() if brief.goal in v["goals"]]
    skip = tuple(cfg["skip_rule_prefixes"])
    out = {}
    for k in concepts or made:
        if k not in made:
            out[k] = {"feasible": False, "why": f"not a concept of goal '{brief.goal}'"}
            continue
        rctx = svc.render_ctx(db, brief, probe)
        t = svc.build_template(db, brief, channel, None, k, rctx["end_card"])
        rctx = svc.render_ctx(db, brief, probe, grid=t.grid)
        t = tpl.with_end_cut(t, lambda d, t=t, rctx=rctx: svc.end_card_cut_len(d, rctx["end_card"], t.target_sec))
        t = callback_if_short(t, clips, sel)
        cands, notes = candidate_lists(t, clips, sel, {}, measure, distinct, [], None)
        empty = [f"slot {i + 1} ({s.role})" for i, (s, c) in enumerate(zip(t.slots, cands, strict=True)) if not c]
        rec = {"roles": [s.role for s in t.slots], "candidate_notes": notes}
        if empty:
            out[k] = {**rec, "feasible": False, "why": "no candidate clip for " + ", ".join(empty)}
            continue
        by_id = {c.clip_id: c for cs in cands for c in cs}
        ckw = {"end_card": rctx["end_card"], "concept": {"concept": k, "hook_angle": None}}
        if "hook_in_use" in sel.items:
            from app.p4_planning.rules import hook_eligible

            ckw["in_use_footage"] = any(hook_eligible(c.tags, sel.get("hook_in_use")) for cs in cands for c in cs)

        def errs(picks, t=t, cands=cands, by_id=by_id, ckw=ckw):
            ans = {"slots": [{"slot": i + 1, "clip_id": cands[i][j].clip_id} for i, j in enumerate(picks)]}
            ps = to_planned(t, ans, by_id, measure)
            return [e for e in errors(check_plan(ps, t.target_sec, terms, sel, distinct_words=distinct, **ckw))
                    if not e.rule.startswith(skip)]

        picks, left = repair(len(t.slots), [len(c) for c in cands], errs, int(cfg["repair_rounds"]))
        out[k] = {**rec, "feasible": not left, "picks": [cands[i][j].clip_id for i, j in enumerate(picks)],
                  "blocking": [{"rule": e.rule, "slots": [s + 1 for s in e.slots], "message": e.message}
                               for e in left]}
    return {"brief_id": brief.brief_id, "goal": brief.goal, "selection_version": sel.version,
            "templates_version": tcfg.version, "source": sel.source(SETTING), "concepts": out,
            "feasible": [k for k, v in out.items() if v.get("feasible")]}
