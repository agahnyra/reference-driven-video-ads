"""screen_shows in the planning candidate lines, and selection.json activity_stretch: at most max_slots slots from one
stretch of repeated activity, found by code from the observed product part
"""
import dataclasses
from types import SimpleNamespace as NS

from app.core.rules import load_settings
from app.p4_planning.rules import activity_stretches, part_words
from app.p4_planning.selection import ranked_for, screen_label
from app.p4_planning.service import screen_shows_of
from app.p4_planning.template import SlotSpec
from tests.test_concepts import _iss, _lib
from tests.test_planning_rules import S

SEL = load_settings("selection")
AC = SEL.get("activity_stretch")


# ----------------------------------------------------------------------------- screen_shows
def test_screen_shows_read_from_analysis_meta():
    meta = {"screen_content": {"value": "ok", "screen_shows": {"value": "navigation_map", "orientation": "landscape",
                                                                "at_sec": [1.0], "reason": "map"}}}
    assert screen_shows_of(NS(analysis_meta=meta)) == {"value": "navigation_map", "orientation": "landscape"}
    assert screen_shows_of(NS(analysis_meta={"screen_content": {"value": "ok"}})) is None  # no screen_shows: unknown
    assert screen_shows_of(NS(analysis_meta=None)) is None


def test_candidate_line_names_a_visible_screen_only():
    c = _lib(1)[0]
    assert screen_label(dataclasses.replace(c, screen_shows={"value": "navigation_map", "orientation": "landscape"})
                        ) == " · screen shows: navigation map (landscape)"
    assert screen_label(dataclasses.replace(c, screen_shows={"value": "other_app_ui", "orientation": "n/a"})
                        ) == " · screen shows: other app ui"
    assert screen_label(dataclasses.replace(c, screen_shows={"value": "no_screen_visible"})) == ""
    assert screen_label(c) == ""


# ----------------------------------------------------------------------------- activity stretch
def test_setting_has_a_source():
    assert SEL.version >= "1.39" and SEL.source("activity_stretch").startswith("design decision (manager")
    assert AC["max_slots"] == 2 and AC["level"] == "advisory_retry"


def test_part_words():
    assert part_words("Phone holder with number slots", set(AC["stopwords"])) == {"phone", "holder", "number", "slot"}
    assert part_words("glass", set()) == {"glass"} and part_words(None, set()) == set()


def _media51():
    """A product video in miniature: unboxing, a long run of number-tile clips (one off-topic clip inside), mounting,
    and the phone holder itself named in clips all over the footage."""
    parts = (["phone holder in box", "phone holder body"] + ["number slot"] * 6 + ["main body"] + ["number tile"] * 6
             + ["adhesive base", "phone holder base", "phone grip", "phone grip"])
    return [(100 + i, 51, 10.0 * i, p) for i, p in enumerate(parts)]


def test_a_long_run_of_one_activity_is_a_stretch_and_the_product_is_not():
    st = activity_stretches(_media51(), AC)
    members = {cid for cid, ks in st.items() if "51:number" in ks}
    assert members == {102, 103, 104, 105, 106, 107, 109, 110, 111, 112, 113, 114}  # the carriers, not 108
    assert not any(k.endswith((":phone", ":holder")) for ks in st.values() for k in ks)  # spread, not dense
    short = [r for r in _media51() if r[3] != "number tile"]
    assert not any("51:number" in ks for ks in activity_stretches(short, AC).values())  # 6 < min_clips


def test_a_word_on_nearly_every_clip_is_the_product_itself():
    clips = [(i, 7, float(i), "gameplay board") for i in range(20)]
    assert activity_stretches(clips, AC) == {}  # share 1.0 > max_media_share


def test_candidates_keep_two_stretch_members_spread_in_time():
    st = activity_stretches(_media51(), AC)
    lib = [dataclasses.replace(c, clip_id=cid, shot_id=cid, media_id=51, start=t, end=t + 6.0,
                               tags={**c.tags, "product_part": p}, stretch=st.get(cid, ()),
                               role_scores={r: (4.9 if "number" in p else 4.0) - 0.001 * cid for r in c.role_scores})
           for c, (cid, _, t, p) in zip(_lib(len(_media51())), _media51(), strict=True)]
    out = ranked_for(SlotSpec(0, "feature", 0, 2.0, 1.0, 4.0), lib, SEL)
    picked = [c for c in out if c.stretch]
    assert [c.clip_id for c in picked] == [102, 105]  # the best two, >= spread_sec apart (20 s, 50 s)
    assert len(out) == len(lib) - 12 + 2


def test_a_third_slot_from_one_stretch_goes_back_to_the_model():
    slots = [dataclasses.replace(S(i), stretch=("51:number",) if i < 3 else ()) for i in range(4)]
    iss = _iss(slots, "check_activity_stretch")
    assert len(iss) == 1 and iss[0].level == "advisory_retry" and iss[0].slots == [0, 1, 2]
    assert not _iss(slots[1:], "check_activity_stretch")


def test_the_whole_plan_is_offered_the_same_two_stretch_members():
    """Three slots must not each be offered different members of one stretch, or the model can use all three."""
    from app.p4_planning.selection import stretch_members

    st = activity_stretches(_media51(), AC)
    lib = {cid: dataclasses.replace(c, clip_id=cid, start=t, stretch=st.get(cid, ()))
           for c, (cid, _, t, _) in zip(_lib(len(_media51())), _media51(), strict=True)}
    ranked = [[lib[102], lib[100]], [lib[110], lib[101]], [lib[113], lib[105], lib[115]]]
    notes = stretch_members(ranked, SEL, {})
    offered = {c.clip_id for r in ranked for c in r if c.stretch}
    assert offered == {102, 110} and len(notes) == 1  # best ranks first (102, 110 at position 0), 113 dropped
    assert [c.clip_id for c in ranked[2]] == [115]
