"""Set pre-planner: lay out the shared resources of a set for all its ads before any plan is built.

A shortage (for example two ads per voice, or one member of a near-duplicate group per ad) then shows up before
the first plan instead of in the last ad. The resources are:

- openings: every ad's slot-1 options (the hook gate's list, else the ranked list, of its brief's template) given out
  one scene per ad, the ad with the fewest options first; the result is the ``reserved_openings`` each request can
  carry (set_variety), and an ad left without a scene is reported;
- voices: the audio module's set_voice.pick_voice run over the ads in order (their voice_hint first), against
  set_variety.max_ads_per_voice; an ad left without a voice is reported;
- lead facts: one verified fact per ad (R9), none twice in the set, unused facts suggested;
- near-duplicate groups: groups (from analysis) whose members are among a role's best for the set's slots, which every
  ad may use only once (ranked_for keeps one member).

Read-only (no plan stored, no model call). The rows inform the request fields; set_variety and the audio module
still judge the built plans. Limits: selection.json ``set_preplan`` and ``set_variety``."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.rules import load_settings
from app.models import Brief, Project

SETTING = "set_preplan"


def allocate_openings(options: list[list[tuple[int, int | None, float]]]) -> tuple[list[int | None], list[int]]:
    """One opening per ad, no scene twice: ``options[a]`` = (clip_id, scene, score) best first. Ads with the fewest
    options choose first (ties: ad order); a clip without a scene key is its own scene. Returns the clip per ad
    (None: none left) and the ads left without one."""
    taken: set = set()
    alloc: list[int | None] = [None] * len(options)
    for a in sorted(range(len(options)), key=lambda a: (len({o[1] if o[1] is not None else ("c", o[0])
                                                             for o in options[a]}), a)):
        for cid, scene, _ in options[a]:
            key = scene if scene is not None else ("c", cid)
            if key not in taken:
                taken.add(key)
                alloc[a] = cid
                break
    return alloc, [a for a, c in enumerate(alloc) if c is None]


def lead_fact_rows(leads: list[str | None], facts: list[str]) -> list[dict]:
    """A lead fact per ad: one of the verified facts word for word, none twice; unused facts offered."""
    rows, seen = [], {}
    for a, f in enumerate(leads):
        if not f:
            rows.append({"ad": a, "level": "note", "message": "no lead_fact: the narration chooses its own fact"})
        elif f.strip() not in [x.strip() for x in facts]:
            rows.append({"ad": a, "level": "error", "message": f"lead_fact '{f}' is not a verified fact (R9)"})
        elif f.strip() in seen:
            rows.append({"ad": a, "level": "error", "message": f"lead_fact '{f}' is also ad {seen[f.strip()] + 1}'s"})
        else:
            seen[f.strip()] = a
    free = [x for x in facts if x.strip() not in seen]
    if free:
        rows.append({"ad": None, "level": "note", "message": f"unused verified facts: {free}"})
    return rows


def hot_groups(ranked: dict[str, list], top: int) -> list[dict]:
    """Near-duplicate groups with a member among the ``top`` best of a role (ranked_for keeps one member per ad)."""
    out: dict[int, set[str]] = {}
    for role, lst in ranked.items():
        for c in lst[:top]:
            if c.dup_group is not None:
                out.setdefault(c.dup_group, set()).add(role)
    return [{"group": g, "roles": sorted(r)} for g, r in sorted(out.items())]


def preplan(db: Session, project_id: int, ads: list[dict]) -> dict:
    """``ads``: [{brief_id, concept?, lead_fact?, voice_hint?}] in build order."""
    from app.p4_planning import service as svc
    from app.p4_planning import set_variety as sv
    from app.p4_planning.audio import language as langmod
    from app.p4_planning.audio import set_voice
    from app.p4_planning.rules import hook_eligible
    from app.p4_planning.selection import ranked_for

    project = db.get(Project, project_id)
    if project is None:
        raise svc.PlanningError("project not found")
    sel = load_settings("selection")
    cfg, sc = sel.get(SETTING), sel.get("set_variety")
    clips = svc.library_clips(db, project_id)
    scenes = sv.scene_key(sv.scene_clips(clips), sc["scene"])
    rule = sel.get("hook_in_use") if "hook_in_use" in sel.items else None
    briefs, options, ranked, langs = [], [], {}, []
    for a in ads:
        b = db.get(Brief, int(a["brief_id"]))
        if b is None or b.project_id != project_id:
            raise svc.PlanningError(f"brief {a['brief_id']} is not a brief of project {project_id}")
        briefs.append(b)
        langs.append(langmod.resolve(b).code)
        try:
            t = svc.build_template(db, b, (b.channels or [None])[0], None, a.get("concept"), None)
        except ValueError as e:  # a concept not made for the brief's goal (template.from_goal)
            raise svc.PlanningError(f"ad {len(briefs)}: {e}") from e
        s0 = t.slots[0]
        role = s0.score_role
        gated = [c for c in clips if rule and hook_eligible(c.tags, rule) and c.length >= s0.duration]
        lst = sorted(gated, key=lambda c: (-c.role_scores.get(role, 0.0), c.clip_id)) if gated else \
            ranked_for(s0, clips, sel)
        options.append([(c.clip_id, scenes.get(c.clip_id), round(c.role_scores.get(role, 0.0), 3))
                        for c in lst[:cfg["opening_options"]]])
        for s in t.slots:
            ranked.setdefault(s.role, ranked_for(s, clips, sel))
    alloc, short = allocate_openings(options)
    rows = [{"ad": a, "level": "error", "message": "no opening scene left for this ad: add footage, drop an ad or "
             "let two ads share a scene (set_variety per_scene_max)"} for a in short]
    voices, sibs = [], []
    for a, (ad, lang) in enumerate(zip(ads, langs, strict=True)):
        v = set_voice.pick_voice(lang, sibs, ad.get("voice_hint"), None, sc["max_ads_per_voice"])
        voices.append(v)
        if v["voice"] is None:
            names = [e.get("name") or e["voice"] for e in set_voice.pool(lang)]
            rows.append({"ad": a, "level": "error", "message": f"no {lang} voice left "
                         f"({sc['max_ads_per_voice']} ads per voice, pool {names})"})
        sibs.append({"voice": v["voice"]})
    rows += lead_fact_rows([ad.get("lead_fact") for ad in ads], [str(x) for x in (project.facts or [])])
    return {"project_id": project_id, "selection_version": sel.version, "source": sel.source(SETTING),
            "ads": [{"ad": a + 1, "brief_id": b.brief_id, "language": langs[a],
                     "opening": alloc[a], "opening_options": options[a],
                     "voice": voices[a]["name"] or voices[a]["voice"], "voice_skipped": voices[a]["skipped"],
                     "lead_fact": ads[a].get("lead_fact"),
                     "reserved_openings": [c for k, c in enumerate(alloc) if c is not None and k != a]}
                    for a, b in enumerate(briefs)],
            "near_dup_groups": hot_groups(ranked, cfg["group_top"]),
            "rows": [{**r, "ad": None if r["ad"] is None else r["ad"] + 1} for r in rows]}
