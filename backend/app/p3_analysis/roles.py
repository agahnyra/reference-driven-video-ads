"""ROLE_SCORE computation for a project's library (T3.4).

Ç-10: ROLE_SCORE has one row per (clip, role), so it is computed for the goal of the project's latest
brief (Table 3.4 default 'sharing' when no brief exists) and recomputed when a brief is created or
changed. The dominant hook type of the brief's approved profile adds the T3.5 hook bonus.
"""
from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.rules import load_settings
from app.models import Brief, Clip, Media, Profile, RoleScore, Shot
from app.p3_analysis.scoring import all_role_scores

# the brief fields project_context reads: only a change of these can change ROLE_SCORE (Ç-10)
ROLE_INPUT_BRIEF_FIELDS = frozenset({"goal", "profile_id"})


def brief_change_affects_roles(changed_fields) -> bool:
    """A brief PATCH needs a role recompute only when it sets the goal or the profile (dominant hook type); text
    fields such as purpose/target_audience/avoid, channels or target length never enter T3.4."""
    return bool(ROLE_INPUT_BRIEF_FIELDS & set(changed_fields))


def project_context(db: Session, project_id: int) -> dict:
    rw = load_settings("role_weights")
    brief = db.scalars(select(Brief).where(Brief.project_id == project_id)
                       .order_by(Brief.created_at.desc(), Brief.brief_id.desc())).first()
    goal = brief.goal if brief else rw.get("default_goal")
    hook = None
    if brief and brief.profile_id:
        prof = db.get(Profile, brief.profile_id)
        if prof and prof.approval_status == "approved":
            hook = prof.dominant_hook_type
    return {"goal": goal, "brief_id": brief.brief_id if brief else None, "dominant_hook_type": hook,
            "role_weights_version": rw.version}


def score_clip_roles(db: Session, clip: Clip, ctx: dict) -> dict[str, float]:
    db.execute(delete(RoleScore).where(RoleScore.clip_id == clip.clip_id))
    res = all_role_scores(clip.feature_scores, clip.tags["scale"], ctx["goal"], hook_types=clip.hook_types,
                          dominant_hook_type=ctx["dominant_hook_type"])
    for role, r in res.items():
        db.add(RoleScore(clip_id=clip.clip_id, role=role, score=r.score))
    meta = dict(clip.analysis_meta or {})
    meta["roles"] = {"goal": ctx["goal"], "brief_id": ctx["brief_id"], "dominant_hook_type": ctx["dominant_hook_type"],
                     "rules": f"role_weights@{ctx['role_weights_version']}"}
    clip.analysis_meta = meta
    return {k: v.score for k, v in res.items()}


def recompute_project_roles(db: Session, project_id: int) -> int:
    ctx = project_context(db, project_id)
    clips = db.scalars(select(Clip).join(Shot).join(Media).where(Media.project_id == project_id)).all()
    for c in clips:
        score_clip_roles(db, c, ctx)
    db.commit()
    return len(clips)
