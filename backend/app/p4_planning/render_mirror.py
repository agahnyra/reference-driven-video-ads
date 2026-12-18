"""Render QA checks mirrored in the planning recheck, so a plan fails before a render instead of after one.

Wherever the render module has a function for a check, it is imported and called, never copied, so both sides
share one source:

- ``content_free``: every headline through qa.n13_content_free (a bare count or a prompt with no fact keyword;
  count idioms and fact keywords are exempt), with the render QA config (qa naturalness.n13) and QA's fact text
  (facts, product, brand, brand-kit end-card tagline and category noun; the drawn card copy exists only at render).
- ``closeup_room``: at least one slot the render module may cut a close-up into (render closeup_skip: not the first
  or last slot, not the climax emphasis slot, a closeup.roles role, no UI panel, at least closeup.min_slot_sec, no
  headline when skip_text_slots). Retiming and motion share are render-time facts and are not judged here.
- ``say_show``: render qa.n13_say_show (its sentence and clause split) on the take's words while the take says
  the stored script (take_words), so approve refuses what N-13 would fail at render. Before a take the estimate
  stays with narration.validate's say_show rows (edit_narration), which use the planning split.
- ``recording_artifact``: render qa.pq18_clips on the analysis screen_content answers of the footage slots.
- ``headline_unseen``: a headline names something its own slot's clip shows: a content word of the headline
  (``min_letters`` letters or more, not a stopword) matches a word of the clip's observations (description, tags,
  rationales, clip_state) by its stem, unless it is a fact, product, brand or CTA word. Headlines ending in a
  question mark (hook prompts) and languages in ``skip_langs`` (the observations are English) are not judged.

A luma jump at a cut (PQ-15) is not mirrored: render measures PQ-15 on its graded output, after its exposure match,
so the luma of the source windows is no estimate of it (cuts well over the limit on source luma still passed
PQ-15). A fade to black inside a window is already covered by the planning rules dark_clip / editor_dark_frames.

Levels, exemptions and limits: selection.json ``render_mirror``. Rows carry plan positions, as check_plan's."""
from __future__ import annotations

import json
import re

from sqlalchemy.orm import Session

from app.core.rules import Settings, load_settings
from app.models import Brief, Clip, Plan, Project

SETTING = "render_mirror"


def _row(rule: str, level: str, slots: list[int], message: str, sel: Settings) -> dict:
    return {"rule": rule, "level": level, "slots": slots, "message": message, "source": sel.source(SETTING),
            "ref": sel.ref(SETTING)}


# ----------------------------------------------------------------------------- pure parts


def content_free(heads: list[tuple[int, str]], keys: set[str], n13: dict) -> list[tuple[int, str, str]]:
    """(position, headline, reason) of every headline that render QA's N-13 calls content-free."""
    from app.p5_render.qa import n13_content_free

    out = []
    for k, text in heads:
        why = n13_content_free(text.replace("*", ""), keys, n13)
        if why:
            out.append((k, text, why))
    return out


def closeup_open(planned: list, closeup: dict, emphasis: dict, panel) -> list[int]:
    """Positions the render module may offer as a close-up (render service closeup_skip, less the render-time
    conditions); ``panel(slot) -> bool`` is the planning still UI or text panel test."""
    n = len(planned)
    ci = next((k for k, s in enumerate(planned) if s.role in (emphasis.get("roles") or [])), None) \
        if emphasis.get("enabled") else None
    return [k for k, s in enumerate(planned)
            if k not in (0, n - 1) and k != ci and s.role in closeup["roles"] and not panel(s)
            and s.length >= closeup["min_slot_sec"] - 1e-9
            and not (closeup.get("skip_text_slots") and s.on_screen_text)]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", (text or "").lower())


def _stem(w: str, slack: int, floor: int) -> str:
    return w[:max(floor, len(w) - slack)]


def headline_unseen(text: str, observed: str, exempt: set[str], stop: set[str], cfg: dict) -> list[str] | None:
    """The headline's content words when none of them is in the observations (None: it names something seen, has
    no content word, or is a prompt); words match by stem either way ('bridges' ~ 'bridge', 'cross' ~ 'crosses')."""
    if cfg.get("skip_questions") and text.rstrip().endswith("?"):
        return None
    n, slack = int(cfg["min_letters"]), int(cfg["stem_slack"])
    words = [w for w in _words(text) if len(w) >= n and w not in stop]
    if not words:
        return None
    seen = [o for o in _words(observed) if len(o) >= n]
    for w in words:
        if w in exempt or any(o.startswith(_stem(w, slack, n)) or w.startswith(_stem(o, slack, n)) for o in seen):
            return None
    return words


def observations(clip: Clip | None) -> str:
    """The observed text of a clip planning and render read: description, tags, rationales, clip_state."""
    if clip is None:
        return ""
    meta = clip.analysis_meta or {}
    return " ".join([clip.description or "", json.dumps(clip.tags or {}, ensure_ascii=False),
                     json.dumps(clip.rationales or {}, ensure_ascii=False),
                     json.dumps(meta.get("clip_state") or {}, ensure_ascii=False)])


# ----------------------------------------------------------------------------- recheck rows


def mirror_issues(db: Session, plan: Plan, brief: Brief, planned: list) -> list[dict]:
    """The render-mirror rows of a plan (recheck)."""
    from app.p4_planning import service as svc
    from app.p4_planning.audio import language as langmod
    from app.p4_planning.rules import is_panel_slot
    from app.p5_render.qa import n13_fact_keys, pq18_clips

    sel = load_settings("selection")
    if SETTING not in sel.items or not planned:
        return []
    cfg = sel.get(SETTING)
    qa = load_settings("qa")
    n13 = qa.get("naturalness")["n13"]
    project = db.get(Project, brief.project_id)
    facts = [str(x) for x in (getattr(project, "facts", None) or [])]
    rows: list[dict] = []
    heads = [(k, s.on_screen_text) for k, s in enumerate(planned) if s.on_screen_text]

    c = cfg["content_free"]
    kit = dict(project.brand_kit or {})
    ec = kit.get("end_card") if isinstance(kit.get("end_card"), dict) else {}
    keys = n13_fact_keys([*facts, *(x for x in (brief.product_name, brief.brand_name, ec.get("tagline"),
                                                kit.get("category_noun")) if x)], n13)  # QA's own fact text
    for k, text, why in content_free(heads, keys, n13):
        rows.append(_row("n13_content_free", c["level"], [k], f"slot {k + 1}: '{text}' is {why} for render's N-13 "
                         "(no_content_free): add a fact keyword or say what the slot shows", sel))

    c = cfg["closeup_room"]
    et = load_settings("edit_tools")
    cu = et.get("closeup") if "closeup" in et.items else {"enabled": False}
    if cu.get("enabled"):
        em = et.get("emphasis") if "emphasis" in et.items else {"enabled": False}
        if not closeup_open(planned, cu, em, lambda s: is_panel_slot(s, sel)):
            cand = [k for k, s in enumerate(planned) if s.role in cu["roles"] and 0 < k < len(planned) - 1]
            rows.append(_row("closeup_room", c["level"], cand, "no slot is open for render's close-up (PQ-12): "
                             f"leave one {'/'.join(cu['roles'])} slot of at least {cu['min_slot_sec']:g} s, not the "
                             "first, last or climax emphasis slot and not a UI panel, without a headline", sel))

    c = cfg["say_show"]
    take = svc.take_words(plan.plan_meta)
    if take:  # before a take, narration.validate's own say_show rows judge the estimate (edit_narration)
        for e in svc.take_say_show_errors(db, plan, take):
            rows.append(_row("say_show_take", c["level"], [], f"render's N-13 say_show on the take's words: {e}: "
                             "move the sentence onto slots that show the fact, or show it on these", sel))

    c = cfg["recording_artifact"]
    t, slots = 0.0, []
    for s in planned:
        slots.append({"clip_id": s.clip_id, "output_in": t})
        t += s.length
    cids = sorted({s.clip_id for s in planned if s.clip_id is not None})
    clips = {x.clip_id: x for x in db.query(Clip).filter(Clip.clip_id.in_(cids))} if cids else {}
    card = svc.end_card_cut(planned[-1], svc.render_ctx(db, brief, plan)["end_card"], t)
    r = pq18_clips({"slots": slots}, {cid: (x.analysis_meta or {}).get("screen_content") for cid, x in clips.items()},
                   t - card if card > 0 else None)
    pos = {}
    for k, s in enumerate(planned):
        pos.setdefault(s.clip_id, []).append(k)
    for a in (r.get("artifact") or []) + (r.get("check_failed") or []):
        rows.append(_row("recording_artifact", c["level"], pos.get(a["clip_id"], []),
                         f"clip {a['clip_id']}: {a.get('reason') or a.get('error')} (render PQ-18 fails it): replace "
                         "the clip", sel))
    if r.get("pass") is not None and r.get("unchecked"):
        rows.append(_row("recording_artifact", c["unchecked_level"],
                         sorted(k for cid in r["unchecked"] for k in pos.get(cid, [])),
                         f"clips {r['unchecked']} have no recording-artifact answer (screen_content 1.2+): PQ-18 lists "
                         "them as unchecked", sel))

    c = cfg["headline_unseen"]
    lang = langmod.resolve(brief).code
    if lang.split("-")[0] not in c["skip_langs"]:
        stop = {w.lower() for w in (sel.get("script_copy").get("stopwords") or {}).get(lang.split("-")[0], [])}
        exempt = set(_words(" ".join([*facts, brief.product_name or "", brief.brand_name or "",
                                      brief.cta_text or ""])))
        for k, text in heads:
            words = headline_unseen(text, observations(clips.get(planned[k].clip_id)), exempt, stop, c)
            if words:
                rows.append(_row("headline_unseen", c["level"], [k], f"slot {k + 1}: '{text}' names {words}, which "
                                 "its clip's observations do not show (say only what the slot shows): pick a headline "
                                 "word the clip shows, or a clip that shows it", sel))
    return rows
