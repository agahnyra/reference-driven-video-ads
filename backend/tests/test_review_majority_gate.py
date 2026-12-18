"""The PQ-4 majority gate over the final-video review calls and the fragile-pass warning."""
from __future__ import annotations

from types import SimpleNamespace

from app.core.rules import load_settings
from app.p3_analysis import creative_review as cr
from app.p5_render.qa import SPLIT, fragile_parts, n13_fragile, pq_voted, release_gate, vote

QA = load_settings("qa")
OCFG = QA.get("pq_observed")
GOOD = {"beat_setup": "yes", "beat_turn": "yes", "beat_payoff": "yes", "beat_cta": "yes", "beats_order": "in_order",
        "one_message": "yes"}
T = {"model_version": "m", "instruction": "final_video_review.md@1.7", "rationales": {"beats": {"text": "x"}}}


def calls(*changes: dict) -> list[dict]:
    return [{**GOOD, **c} for c in changes]


def test_vote_majority_and_split():
    v = vote([{"q": "a"}, {"q": "b"}, {"q": "a"}], ["q"], 2)
    assert v["q"] == {"answer": "a", "votes": 2, "answers": ["a", "b", "a"]}
    v = vote([{"q": "a"}, {"q": "b"}, {"q": "c"}], ["q"], 2)
    assert v["q"]["answer"] is None and v["q"]["votes"] == 1
    assert vote([{}, {}], ["q"], 1)["q"] == {"answer": None, "votes": 0, "answers": [None, None]}


def test_pq4_passes_on_the_majority_and_a_2_of_3_part_is_fragile():
    """One call misses the payoff; the majority passes with a fragile-pass warning."""
    res = pq_voted("PQ-4", calls({}, {"beat_payoff": "no", "beats_order": "partly"}, {}), [T] * 3, None, OCFG)
    assert res["pass"] is True
    assert res["parts"]["beat_payoff"]["votes"] == 2 and res["parts"]["beat_payoff"]["answers"] == ["yes", "no", "yes"]
    assert res["votes"]["calls"] == 3 and res["votes"]["short"] is False and len(res["votes"]["observed_by"]) == 3
    assert {f["part"] for f in fragile_parts(res)} == {"beat_payoff", "beats_order"}
    assert all(f["votes"] == "2/3" for f in fragile_parts(res))
    unanimous = pq_voted("PQ-4", calls({}, {}, {}), [T] * 3, None, OCFG)
    assert unanimous["pass"] is True and fragile_parts(unanimous) == []


def test_pq4_fails_on_a_majority_no_and_on_a_split():
    no = pq_voted("PQ-4", calls({"beat_payoff": "no"}, {"beat_payoff": "no"}, {}), [T] * 3, None, OCFG)
    assert no["pass"] is False and no["parts"]["beat_payoff"]["answer"] == "no"
    split = pq_voted("PQ-4", calls({"beats_order": "partly"}, {"beats_order": "out_of_order"}, {}), [T] * 3, None,
                     OCFG)
    assert split["pass"] is False and split["parts"]["beats_order"]["answer"] == SPLIT
    assert fragile_parts(no) == []  # a failed part is blocking, not fragile


def test_pq4_with_fewer_calls_takes_their_majority_and_says_short():
    two = pq_voted("PQ-4", calls({}, {"beat_payoff": "no"}) + [None], [T, T, {}], None, OCFG)
    assert two["pass"] is False and two["parts"]["beat_payoff"]["answer"] == SPLIT
    assert (two["votes"]["calls"], two["votes"]["min_votes"], two["votes"]["short"]) == (2, 2, True)
    one = pq_voted("PQ-4", calls({}) + [None, None], [T, {}, {}], None, OCFG)
    assert one["pass"] is True and one["votes"] == {"calls": 1, "required": 3, "short": True}
    none = pq_voted("PQ-4", [None, None, None], [T, {}, {}], "no review", OCFG)
    assert none["pass"] is None


def test_n11_part_at_its_minimum_votes_is_fragile():
    n11 = {"pass": True, "min_answer_votes": 3, "parts": {
        "tone_variation": {"pass": True, "answer": "yes", "votes": 3, "answers": ["yes", "partly", "yes", "no", "yes"]},
        "voice_accent": {"pass": True, "answer": "native", "votes": 5, "answers": ["native"] * 5},
        "sfx_audible": {"pass": None, "answer": "no", "votes": 5, "answers": ["no"] * 5}}}
    assert fragile_parts(n11) == [{"part": "tone_variation", "votes": "3/5",
                                   "answers": ["yes", "partly", "yes", "no", "yes"]}]


def test_n13_fragile_from_the_repeat_calls_only():
    rule = OCFG["N-13"]
    first = {"cold_in_use_2s": "yes", "cold_kind_3s": "yes", "cold_hero_last": "yes", "cold_front_last": "facing"}
    assert n13_fragile([first], rule) == []
    assert n13_fragile([first, None, None], rule) == []
    f = n13_fragile([first, {**first, "cold_hero_last": "no"}, first], rule)
    assert f == [{"part": "cold_hero_last", "votes": "2/3", "answers": ["yes", "no", "yes"]}]
    assert n13_fragile([{**first, "cold_hero_last": "no"}, first], rule) == []  # call 1 failed: N-13 blocks anyway


def test_fragile_never_blocks_the_release():
    res = pq_voted("PQ-4", calls({}, {"beat_payoff": "no"}, {}), [T] * 3, None, OCFG)
    rel = release_gate({"PQ-4": res}, 1, [], load_settings("qa").get("naturalness")["release"])
    assert rel["deliverable"] is True and fragile_parts(res)


def test_review_calls_have_their_own_files():
    c = SimpleNamespace(file_path="creatives/1/2/video.mp4")
    assert cr.review_path(c) == "creatives/1/2/quality_review.json" == cr.review_path(c, 1)
    assert cr.review_path(c, 2) == "creatives/1/2/quality_review.call2.json"


def test_review_job_and_work_dir_keep_calls_apart():
    """A failed repeat call never overwrites the primary review, and calls never share extracted frames."""
    import inspect

    assert list(inspect.signature(cr.review_creative_job).parameters) == ["creative_id", "call"]
    src = inspect.getsource(cr.review_creative)
    assert 'f"review_call{call}"' in src and 'write_status(creative, "running", call)' in src
    assert 'write_status(c, "failed", call,' in inspect.getsource(cr.review_creative_job)
