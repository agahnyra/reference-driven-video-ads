"""G3 slot timing (creative direction G3 and storyboard 2A; templates.json shot_rhythm, selection.json
long_shot_change): a step run of 1.4-1.6 s shots, one number per step slot, a held payoff of 2-2.5 s, and no shot
over 2.5 s without a change inside it."""
from app.core.rules import load_settings
from app.p4_planning import template as tpl
from app.p4_planning.rules import PlannedSlot, _Ctx, beat_issues, long_shot_issues

SEL = load_settings("selection")


def test_demo_howto_has_a_step_run_and_a_held_payoff():
    # 20 s: three 1.6 s steps; 15 s: the 3.6 s run is two 1.8 s steps (three would be 1.2 s, too short to voice)
    for sec, steps, top in ((15, [1, 2], 1.8), (20, [1, 2, 3], 1.6)):
        t = tpl.from_goal("conversion", "punchy", sec, concept="demo_howto")
        assert abs(t.total - sec) < 1e-6
        run = [s for s in t.slots if s.role == "feature"]
        assert [s.number for s in run] == steps
        assert all(1.4 - 1e-9 <= s.min_sec <= s.duration <= s.max_sec <= top + 1e-9 for s in run)
        assert all(s.number is None for s in t.slots if s.role != "feature")
        assert sum(s.duration for s in t.slots if s.role == "hook") >= 2.5 - 1e-9
    t = tpl.from_goal("conversion", "punchy", 20, concept="demo_howto")
    (pay,) = [s for s in t.slots if s.role == "climax"]
    assert 2.0 <= pay.min_sec <= pay.duration <= pay.max_sec <= 2.5
    assert len(t.slots) == 11  # the 2A storyboard has 11 beats


def test_the_payoff_is_the_last_climax_slot_for_every_goal():
    t = tpl.from_goal("conversion", "punchy", 20)
    clim = [s for s in t.slots if s.role == "climax"]
    assert clim[-1].duration == 2.5 and (clim[-1].min_sec, clim[-1].max_sec) == (2.0, 2.5)
    assert abs(t.total - 20) < 1e-6
    three = tpl.from_goal("conversion", "punchy", 20, concept="three_reasons")
    assert {s.number for s in three.slots if s.role == "climax"} == {3}  # numbered per sequence as before


def test_payoff_split():
    assert tpl.payoff_split(1.7, 2.0, 2.5, 1.0) == (1.7, 0.0)  # short: one payoff shot
    assert tpl.payoff_split(4.0, 2.0, 2.5, 1.0) == (2.5, 1.5)
    assert tpl.payoff_split(3.2, 2.0, 2.5, 1.0) == (2.2, 1.0)  # the rest would be under a clip: hold less
    assert tpl.payoff_split(2.8, 2.0, 2.5, 1.0) == (2.5, 0.3)  # the caller gives 0.3 s to the slot before


def _ps(i, length, text=None, role="feature", edit=None, number=None, seq=None):
    return PlannedSlot(index=i, sequence_index=i if seq is None else seq, role=role, clip_id=i + 1, shot_id=i + 1,
                       clip_start=0.0, clip_end=9.0, in_point=0.0, out_point=length, min_sec=0.5, max_sec=9.0,
                       role_score=0.5, tags={}, valence=None, dominant_emotion=None, on_screen_text=text, edit=edit,
                       number=number)


def _issues(fn, *args):
    c = _Ctx(SEL, [])
    fn(c, *args)
    return [(i.rule, i.slots) for i in c.issues]


def test_a_long_plain_shot_needs_a_change_inside():
    lc = SEL.get("long_shot_change")
    punch = {"treatments": [{"tool": "punch_in", "params": {}}]}
    kb = {"treatments": [{"tool": "ken_burns", "params": {}}]}
    slots = [_ps(0, 2.4), _ps(1, 3.0), _ps(2, 3.0, text="Tak"), _ps(3, 3.0, edit=punch), _ps(4, 3.0, edit=kb),
             _ps(5, 4.0, role="closing")]
    assert _issues(long_shot_issues, slots, lc) == [("long_shot_change", [1]), ("long_shot_change", [4])]


def test_every_step_slot_needs_its_keyword():
    run = [_ps(i, 1.1, text=t, number=i + 1, seq=1) for i, t in enumerate(["Diz", None, "Bastır"])]
    for s in run:
        s.beat = "steps"
    hook = _ps(9, 2.0, text="3 adımda kur", role="hook", seq=0)
    hook.index = 0
    # step_breath_exempt: a 1.1 s step between two step headlines has no room for a third (two
    # text_breath gaps plus the shortest reading time); the voice says it
    assert _issues(beat_issues, [hook, *run]) == []
    run[1].out_point = 2.6  # room for a headline of its own: it needs one
    assert _issues(beat_issues, [hook, *run]) == [("concept_numbered", [1])]
    run[1].out_point, run[2].on_screen_text = 1.1, None  # one neighbour without text: both bare steps need one
    assert _issues(beat_issues, [hook, *run]) == [("concept_numbered", [1, 2])]


def test_without_a_voice_the_closing_cut_keeps_its_bar():
    """bar_roles_no_voice: with a voice only the climax cut is forced onto a bar (the closing cut follows the voice);
    a VO-off plan also puts the closing cut on a bar."""
    from app.p4_planning.service import grid_template

    bg = load_settings("templates").get("beat_grid")
    assert bg["bar_roles"] == ["climax"] and bg["bar_roles_no_voice"] == ["climax", "closing"]
    t = tpl.from_goal("conversion", "punchy", 20, concept="demo_howto")
    rep = lambda g: [b["role"] for b in g.grid["template_snap"]["bars"]]  # noqa: E731
    with_voice, no_voice = grid_template(t, 2.7), grid_template(t, 2.7, voice=False)
    assert rep(with_voice) == ["climax"] and rep(no_voice) == ["climax", "closing"]
    assert round(sum(s.duration for s in no_voice.slots), 3) == round(sum(s.duration for s in with_voice.slots), 3)
