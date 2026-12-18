"""One long mixed source video. A long
take that analysis split into windows (source_window) gives one source per window, and near-duplicate pictures
(near_dup) are used at most once per plan."""
from dataclasses import replace
from types import SimpleNamespace as NS

from app.core.rules import load_settings
from app.p4_planning import template as tpl
from app.p4_planning.rules import check_plan, pair_conflicts, source_key
from app.p4_planning.selection import ranked_for, source_label
from app.p4_planning.service import dup_of, source_of
from tests.test_concepts import _lib
from tests.test_planning_rules import S, rules_of

SEL = load_settings("selection")


def test_setting_has_a_source_and_window_unit():
    lf = SEL.get("long_footage")
    assert lf["source_unit"] == "window" and lf["near_dup_level"] == "advisory_retry"
    assert SEL.source("long_footage").startswith("design decision") and SEL.version >= "1.37"


def test_source_and_dup_read_from_analysis_meta():
    sw = {"shot": 0, "start": 40.0, "end": 60.0, "k": 2, "of": 24, "long": True}
    long = NS(shot_id=7, analysis_meta={"source_window": sw, "near_dup": {"group": 31, "members": [31, 40]}})
    short = NS(shot_id=8, analysis_meta={"source_window": {"start": 0.0, "end": 12.0, "k": 0, "of": 1,
                                                           "long": False}})
    assert source_of(long, True) == (7, 40.0) and source_of(long, False) is None
    assert source_of(short, True) is None and source_of(NS(shot_id=9, analysis_meta=None), True) is None
    assert dup_of(long) == 31 and dup_of(short) is None
    assert source_key(7, None) == (7, None) and source_key(7, (7, 40.0)) == (7, 40.0)


def _one_take(n=6):
    """n clips of one long take (shot 1), each in its own 20 s window."""
    lib = _lib(n)
    for i, c in enumerate(lib):
        c.shot_id, c.start, c.end = 1, 20.0 * i + 2, 20.0 * i + 8
        c.source = (1, 20.0 * i)
    return lib


def test_a_long_take_gives_one_candidate_per_window_not_one_per_shot():
    spec = tpl.from_goal("sharing", "build", 15).slots[1]
    lib = _one_take()
    got = ranked_for(spec, lib, SEL)
    assert len(got) == len(lib)  # not one clip for the whole take
    assert source_label(lib[2]) == "1/40s" and source_label(_lib(1)[0]) == "1"
    twin = replace(lib[2], clip_id=99, start=lib[2].start + 1, end=lib[2].end + 1)  # same window
    assert 99 not in [c.clip_id for c in ranked_for(spec, [*lib, twin], SEL)]


def test_near_duplicates_give_one_candidate():
    spec = tpl.from_goal("sharing", "build", 15).slots[1]
    lib = _lib(6)
    lib[1].dup_group = lib[4].dup_group = lib[1].clip_id
    ids = [c.clip_id for c in ranked_for(spec, lib, SEL)]
    assert len(ids) == 5 and not (lib[1].clip_id in ids and lib[4].clip_id in ids)


def test_rule_3_compares_windows_of_a_long_take():
    a, b = S(0, 0, "hook", shot=1, scale="wide"), S(1, 1, "feature", shot=1, scale="close")
    assert rules_of(check_plan([a, b], 5.0), "rule_3")  # same shot, no windows: jump cut
    a.source, b.source = (1, 0.0), (1, 60.0)
    assert not rules_of(check_plan([a, b], 5.0), "rule_3") and "rule_3" not in pair_conflicts(a, b, SEL)
    b.source = (1, 0.0)
    assert rules_of(check_plan([a, b], 5.0), "rule_3") and "rule_3" in pair_conflicts(a, b, SEL)


def test_near_duplicate_pictures_go_back_to_the_model():
    plan = [S(0, 0, "hook", scale="wide"), S(1, 1, "feature", scale="medium"), S(2, 2, "closing", scale="close")]
    plan[0].dup_group = plan[2].dup_group = 100
    got = rules_of(check_plan(plan, 7.5), "check_near_duplicate")
    assert len(got) == 1 and got[0].level == "advisory_retry" and got[0].slots == [0, 2]
    assert "near-duplicate" in got[0].message
    assert "check_near_duplicate" in pair_conflicts(plan[0], plan[2], SEL)
    plan[2].dup_group = None
    assert not rules_of(check_plan(plan, 7.5), "check_near_duplicate")
    assert "check_near_duplicate" not in pair_conflicts(plan[0], plan[2], SEL)


# ----------------------------------------------------------------------------- bars
def test_snap_bars_moves_only_the_two_slots_around_the_cut():
    g = {"beat_sec": 0.5, "offset": 0.0, "beats_per_bar": 4}  # a bar every 2.0 s
    lengths = [1.5, 1.5, 2.0, 2.5, 2.5]  # cuts 1.5, 3.0, 5.0, 7.5
    roles = ["hook", "feature", "usage", "climax", "closing"]
    ranges = [(1.0, 4.0)] * 5
    new, rep = tpl.snap_bars(lengths, roles, ranges, g, ["climax", "closing"], 2)
    assert sum(new) == sum(lengths) and new[:2] == lengths[:2]
    cuts = [sum(new[:i + 1]) for i in range(4)]
    assert cuts[2] == 4.0 and cuts[3] == 8.0  # climax and closing start on bars
    assert [r["role"] for r in rep] == ["climax", "closing"] and all("to" in r for r in rep)


def test_snap_bars_keeps_the_beat_when_no_bar_fits_the_ranges():
    g = {"beat_sec": 0.5, "offset": 0.0, "beats_per_bar": 4}
    lengths, roles = [1.5, 1.5, 2.5], ["hook", "climax", "closing"]
    new, rep = tpl.snap_bars(lengths, roles, [(1.4, 1.6), (1.4, 1.6), (2.4, 2.6)], g, ["climax"], 2)
    assert new == lengths and rep[0]["kept"] and rep[0]["at"] == 1.5


def test_goal_templates_put_climax_and_closing_on_bars():
    from app.p4_planning.service import grid_template

    tcfg = load_settings("templates")
    goals = tcfg.get("goal_structures")
    combos = [(g, p, None) for g, gd in goals.items() for p in gd["pacing_variants"]]
    for k, cd in tcfg.get("concepts").items():
        g = cd["goals"][0]
        combos += [(g, p, k) for p in (tpl.concept_pacing(cd) or goals[g]["pacing_variants"])]
    hit = total = 0
    for goal, pacing, concept in combos:
        for sec in (15, 20):
            t = grid_template(tpl.from_goal(goal, pacing, sec, concept=concept))
            # exact (snap_lengths keeps the total; snap_bars keeps its input total)
            assert abs(sum(s.duration for s in t.slots) - sec) < 1e-6, (goal, pacing, concept)
            assert all(s.min_sec - 1e-6 <= s.duration <= s.max_sec + 1e-6 for s in t.slots)
            bars = t.grid["template_snap"]["bars"]
            total += len(bars)
            hit += sum("to" in b for b in bars)
    # G3: only the cut into the held payoff
    # is forced onto a bar, measured 44/62 (71 %); a miss keeps its beat (the payoff holds 2-2.5 s)
    assert total and hit / total >= 0.65, (hit, total)


# ----------------------------------------------------------------------------- speech cuts
def test_testimonial_speaker_slots_play_their_own_sound():
    t = tpl.from_goal("conversion", "talk", 20, concept="testimonial")
    assert {s.role for s in t.slots if s.source_audio} == {"hook", "usage"}
    assert not any(s.source_audio for s in tpl.from_goal("conversion", "punchy", 20, concept="challenge").slots)


def test_sentences_read_from_analysis_as_media_seconds():
    from app.p4_planning.service import sentences_of

    c = NS(start_time=30.0, analysis_meta={"speech": {"has_speech": True, "sentences": [
        {"start": 0.4, "end": 2.1, "text": "Bunu gör."}, {"start": 2.5, "end": 5.0, "text": "Hemen takılıyor."}]}})
    assert sentences_of(c) == [(30.4, 32.1), (32.5, 35.0)]
    assert sentences_of(NS(start_time=0.0, analysis_meta={})) == []


def _speaker(sentences, start=10.0, end=20.0):
    c = _lib(1)[0]
    c.start, c.end, c.sentences = start, end, sentences
    return c


def test_a_speaker_slot_starts_on_a_sentence_and_ends_between_sentences():
    from app.p4_planning.selection import sentence_in_point, window_in

    sents = [(10.2, 12.0), (12.4, 14.9), (15.3, 17.6), (18.0, 19.6)]
    c = _speaker(sents)
    # 4.5 s: from 10.0, 10.2 or 12.4 the window ends inside a sentence (14.5, 14.7, 16.9); from 15.3 at 19.8, after
    # the last one
    assert sentence_in_point(c, 4.5, 12.4) == 15.3
    spec = tpl.SlotSpec(0, "usage", 0, 4.5, 3.0, 6.0, source_audio=True)
    assert window_in(spec, c)[:2] == (15.3, "sentence")
    plain = tpl.SlotSpec(0, "usage", 0, 4.5, 3.0, 6.0)
    assert window_in(plain, c)[1] != "sentence"
    assert sentence_in_point(_speaker([(9.0, 20.5)]), 4.5, 10.0) is None  # one sentence over the whole clip


def test_a_speaker_cut_inside_a_sentence_is_a_warning():
    plan = [S(0, 0, "hook", scale="wide"), S(1, 1, "usage", scale="medium"), S(2, 2, "closing", scale="close")]
    plan[1].sentences = [(9.0, 11.0), (11.5, 14.0)]  # slot 2 runs 10.0-12.5
    got = rules_of(check_plan(plan, 7.5), "check_speech_cut")
    assert len(got) == 1 and got[0].level == "warning" and "starts 10.00 s and ends 12.50 s" in got[0].message
    plan[1].sentences = [(10.05, 12.45)]  # within the 0.15 s tolerance
    assert not rules_of(check_plan(plan, 7.5), "check_speech_cut")
    plan[1].sentences = None  # not a source-audio slot
    assert not rules_of(check_plan(plan, 7.5), "check_speech_cut")
