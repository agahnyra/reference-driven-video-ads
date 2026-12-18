"""brand_pins (T3.5, Ç-21): a brand-kit intro/outro pin never forces
the hook or the closing slot. The pinned clip competes like any other clip and is used only if it is among the
slot's offered candidates; otherwise it is dropped and the reason is logged. "fixed" keeps the old behaviour."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning.selection import ClipInfo, candidate_lists, pin_mode, pin_offer_notes
from app.p4_planning.template import from_channel
from tests.test_brief_context_planning import _plan
from tests.test_planning_e2e import _concept, av_video, library, queued  # noqa: F401 - pytest fixtures

ROLES = ("hook", "establishing", "feature", "usage", "climax", "closing")


def _clip(i, scores=None, length=6.0, default=4.0):
    return ClipInfo(clip_id=i, shot_id=i, media_id=1, start=0.0, end=length, description=f"clip {i}", tags={},
                    role_scores={r: (scores or {}).get(r, default) for r in ROLES}, feature_scores={}, valence=None,
                    dominant_emotion=None)


def test_pins_are_candidates_by_default():
    cfg = load_settings("selection")
    assert pin_mode(cfg, "intro") == "candidate" and pin_mode(cfg, "outro") == "candidate"
    assert cfg.source("brand_pins").startswith("design decision")
    assert pin_mode(SimpleNamespace(items={}, get=lambda k: None), "intro") == "fixed"  # no item: older settings


def test_pin_offer_notes():
    t = from_channel("instagram_reels", 15)
    last = len(t.slots) - 1
    strong = _clip(50, {"hook": 4.9})               # the best hook: offered, not forced
    weak = _clip(60, {"closing": 2.0})              # below the closing threshold: dropped
    middle = _clip(70, {"hook": 3.5}, default=3.1)  # eligible, but rank 9 of the hook: dropped
    clips = [_clip(i) for i in range(1, 7)] + [strong, weak, middle]
    cands, _ = candidate_lists(t, clips)
    assert len(cands[0]) == 5 and cands[0][0].clip_id == 50  # a normal top-5 list, not a single fixed clip
    notes = pin_offer_notes({0: ("intro", 50), last: ("outro", 60)}, cands, t, clips)
    assert notes[0].startswith("brand-kit intro clip 50: offered for slot 1 (hook) at rank 1 of 5; not forced")
    assert notes[1] == (f"brand-kit outro clip 60 not used for slot {last + 1}: closing role score 2.00 < 3; not "
                        "among the 5 candidates offered (selection.json brand_pins)")
    n = pin_offer_notes({0: ("intro", 70)}, cands, t, clips)[0]
    assert "not used for slot 1: hook role score 3.50; rank 9; not among the 5" in n
    menu = ClipInfo(clip_id=80, shot_id=80, media_id=1, start=0.0, end=1.0, description="menu", dominant_emotion=None,
                    tags={"product_part": "selection menu"}, role_scores={r: 4.0 for r in ROLES}, feature_scores={},
                    valence=None)
    n = pin_offer_notes({last: ("outro", 80)}, cands, t, clips + [menu])[0]
    assert (f"closing role score 4.00; a UI or text panel (ui_panel); 1.00 s, shorter than the "
            f"{t.slots[last].duration:.2f} s slot;") in n


def test_brand_intro_does_not_force_the_hook_end_to_end(client, library, queued, db):  # noqa: F811 - fixtures
    h, pid, brief_id, _ = library
    from app.models import Clip, Shot

    ids = [c.clip_id for c in db.query(Clip).join(Shot, Shot.shot_id == Clip.shot_id).order_by(Clip.clip_id)]
    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json={"intro_clip_id": ids[0], "outro_clip_id": ids[1]})
    assert r.status_code == 200, r.text
    p, _, s = _plan(client, db, h, brief_id, lambda st: False)
    assert "FIXED by the user" not in s["prompts"][0]
    notes = [n for n in p["candidate_notes"] if n.startswith("brand-kit")]
    assert len(notes) == 2 and all("selection.json brand_pins" in n for n in notes)
    assert all(not sl.get("pinned") for seq in p["sequences"] for sl in seq["slots"])


def test_menu_screens_are_not_offered_for_any_role():
    """selection.json ui_panel covers every role: a menu is not a first screen or a close, and a held results
    screen reads as a screenshot anywhere."""
    t = from_channel("instagram_reels", 15)
    last = len(t.slots) - 1
    menu = ClipInfo(clip_id=90, shot_id=90, media_id=1, start=0.0, end=6.0, description="menu", dominant_emotion=None,
                    tags={"product_part": "archetype selection menu", "setting": "parchment map menu"},
                    role_scores={r: 4.9 for r in ROLES}, feature_scores={}, valence=None)
    clips = [_clip(i) for i in range(1, 12)] + [menu]
    assert set(load_settings("selection").get("ui_panel")["roles"]) == set(ROLES)
    cands, notes = candidate_lists(t, clips)
    assert 90 not in [c.clip_id for c in cands[0]] and 90 not in [c.clip_id for c in cands[last]]
    assert any(n.startswith("slot 1 (hook): 1 UI or text panel") for n in notes)
    feature = next(i for i, s in enumerate(t.slots) if s.role == "feature")
    assert 90 not in [c.clip_id for c in cands[feature]]  # no role shows a menu
