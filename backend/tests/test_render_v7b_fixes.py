"""Render rules: gamma-pop flashes, flash quiet spans and count, PQ-1 frame 0 on
the footage rows with a relative pass for flat art, PQ-8 without the caption block."""
import numpy as np

from app.core.rules import load_settings
from app.p5_render import effects, qa
from app.p5_render.effects import Hit

RC = load_settings("edit_tools").get("render")
QA = load_settings("qa")


# ------------------------------------------------------------------------------------------------------ flashes
def test_gamma_flash_keeps_black_no_contrast_cut():
    f = effects.flash_chain([], [(2.0, 0.3, 0.12)], RC["flash_max"], RC["flash_sec"], "gamma", 2.0)
    assert f == "eq=gamma='1+2.000*(0.300*between(t,2.000,2.120)*(1-(t-2.000)/0.120))':eval=frame"
    assert "contrast" not in f and "brightness" not in f
    # the cap still holds
    assert "0.300*between" in effects.flash_chain([], [(2.0, 0.6, 0.12)], 0.3, None, "gamma")


def test_white_flash_is_the_default_for_old_callers():
    f = effects.flash_chain([Hit(2.0, 0.0, 0.3, 0.2)], [])
    assert f.startswith("eq=contrast='1-(0.300*between(t,2.000,2.200)")


def test_flash_list_impact_lasts_flash_sec():
    fl = effects.flash_list([Hit(2.0, 0.01, 0.3, 0.22), Hit(5.0, 0.01, 0.0, 0.22)], [(7.0, 0.2, 0.12)], 0.12)
    assert fl == [(2.0, 0.3, 0.12), (7.0, 0.2, 0.12)]


def test_pick_flashes_quiet_spans_then_strongest():
    fl = [(0.3, 0.25, 0.12), (11.533, 0.25, 0.12), (14.1, 0.3, 0.12), (18.0, 0.3, 0.12)]
    kept, dropped = effects.pick_flashes(fl, [(0.0, 2.5), (15.0, 20.0)], 1)
    assert kept == [(14.1, 0.3, 0.12)]
    why = {d["t"]: d["why"] for d in dropped}
    assert "quiet" in why[0.3] and "quiet" in why[18.0] and "flash_max_count" in why[11.533]
    # a tie keeps the later flash (the payoff)
    kept, _ = effects.pick_flashes([(5.0, 0.25, 0.12), (9.0, 0.25, 0.12)], [], 1)
    assert kept == [(9.0, 0.25, 0.12)]
    # no limit, no quiet span: all kept
    assert effects.pick_flashes(fl, [], None)[0] == fl


# ------------------------------------------------------------------------------------------------------ PQ-1
def test_pq1_first_edge_floor_sits_below_the_minimum():
    c = QA.get("pq1_hook_motion")
    assert 0 < c["first_edge_ratio"] < 1 and c["first_edge_floor"] < c["min_first_edge"]


def test_first_edge_part_absolute_relative_and_fog():
    c = QA.get("pq1_hook_motion")
    assert qa.first_edge_part(4.6, 3.0, c)["passed_by"] == "absolute"
    flat = qa.first_edge_part(3.0, 3.3, c)  # crisp flat art, as sharp as the ad's own frames
    assert flat["pass"] is True and flat["passed_by"] == "relative"
    fog = qa.first_edge_part(2.05, 3.4, c)  # the hook opens on the game's distance fog
    assert fog["pass"] is False and fog["passed_by"] is None
    flat_everywhere = qa.first_edge_part(2.2, 2.3, c)  # relative but under the floor
    assert flat_everywhere["pass"] is False
    # measured on a real set: flat-art openings 0.71-0.83 of their ad's median frame pass, fogged ones 0.43-0.50 fail
    assert qa.first_edge_part(3.183, 4.367, c)["pass"] is True  # a flat-art opening
    assert qa.first_edge_part(1.863, 4.307, c)["pass"] is False  # a fogged opening
    assert qa.first_edge_part(None, 3.0, c)["pass"] is None
    assert qa.first_edge_part(3.0, None, c)["pass"] is False


def test_pq1_takes_the_reference():
    c = QA.get("pq1_hook_motion")
    moving = np.full(20, c["min_mean_diff"] + 1.0)
    assert qa.pq1_hook_motion(moving, 10.0, 0.3, 3.0, c, 3.2)["pass"] is True
    assert qa.pq1_hook_motion(moving, 10.0, 0.3, 3.0, c)["failed_parts"] == ["first_edge"]


# ------------------------------------------------------------------------------------------------------ captions
REP = {"audio": {"mix": {"captions": {"burned": 5, "look": {"ass_fontsize": 99, "center_px": [540, 934],
                                                            "phrase_windows": [[2.5, 3.7], [16.3, 17.0]]}}}}}


def test_caption_block_and_rows_in_window():
    block = qa.caption_block(REP, 2)
    assert block[0] == [835, 1033]
    assert qa.caption_rows_in(block, 16.1, 20.0) == [(835, 1033)]
    assert qa.caption_rows_in(block, 4.0, 16.3) == []
    assert qa.caption_block({"audio": {"mix": {"captions": {"burned": 0}}}}, 2) is None
    assert qa.caption_rows_in(None, 0.0, 9.0) == []


def test_footage_rows_drop_caption_block():
    rows = qa.footage_rows((240, 1440), [0, 240, 1080, 651], 1920, 192, skip=3, extra=[(835, 1033)])
    assert 83 not in rows and 95 not in rows and 103 not in rows  # 835/10 → 83, 1033/10 → 103
    assert 66 in rows and 82 in rows and 104 in rows
    # unchanged without extra rows
    assert list(qa.footage_rows((240, 1440), None, 1920, 192)) == list(range(24, 168))


def test_check_captions_uses_the_same_block():
    rep = {"audio": {"mix": {"captions": {"burned": 3, "look": {"font_px": 81, "ass_fontsize": 99,
                                                                  "center_px": [540, 934], "zone_px": [268, 1248],
                                                                  "karaoke": True, "phrases": 3}}}}}
    res = qa.check_captions(rep, 1080, QA.get("captions"))
    assert res["parts"]["in_text_zone"]["block_px"] == [835, 1033]


# ------------------------------------------------------------------------------- PQ-2 / PQ-4 / PQ-10 observed (WP-Q)
OK_ANS = {"hook_text_visible": "yes", "hook_question": "yes", "hook_challenge": "no", "hook_curiosity_gap": "no",
          "hook_problem": "no", "hook_pov": "no", "hook_numbered_list": "no", "hook_definition": "no",
          "beat_setup": "yes", "beat_turn": "yes", "beat_payoff": "yes", "beat_cta": "yes",
          "beats_order": "in_order", "one_message": "yes", "ec_present": "yes", "ec_logo_or_name": "yes",
          "ec_value_props": "one", "ec_cta_size": "large", "ec_platform": "yes"}


def _review(ans=None, instruction="final_video_review.md@1.4", status="done"):
    return {"status": status, "model_version": "gemini:gemini-4-hydrogen",
            "versions": {"instruction": instruction, "final_video_review": "1.4"},
            "answers": {f"structure.{k}": v for k, v in (ans or OK_ANS).items()},
            "rationales": {"hook_angle": {"text": "the first headline asks a question", "at_sec": 0.5},
                           "beats": {"text": "setup 0.5, turn 5, payoff 10, CTA 13.5", "at_sec": 10.0},
                           "end_card": {"text": "logo, one line, big Steam button", "at_sec": 14.0}}}


def test_review_answers_need_instruction_1_2():
    cfg = QA.get("pq_observed")
    ans, trace, why = qa.review_answers(_review(), cfg["review_min_instruction"])
    assert ans["hook_question"] == "yes" and why is None and trace["model_version"].startswith("gemini")
    assert trace["instruction"] == "final_video_review.md@1.4"
    assert qa.review_answers(_review(instruction="final_video_review.md@1.1"), "1.2")[0] is None
    assert qa.review_answers(_review(status="failed"), "1.2")[0] is None
    assert qa.review_answers(None, "1.2")[2].startswith("no final-video review")


def test_pq10_platform_question_is_category_neutral():
    """A web address counts as where to get the product, and an answer to the older question (stores and platforms
    only) is no longer used."""
    from app.core.rules import load_instruction

    assert QA.get("pq_observed")["review_min_instruction"] == "1.4"
    assert qa.review_answers(_review(instruction="final_video_review.md@1.3"), "1.4")[0] is None
    ins = load_instruction("final_video_review")
    assert ins.version == "1.7" and "web address" in ins.text and "brand.com" in ins.text
    assert "free" in ins.text and "cash on delivery" in ins.text  # purchase terms are not benefits


def test_pq_observed_pass_and_fail_rules():
    cfg = QA.get("pq_observed")
    ans, trace, _ = qa.review_answers(_review(), "1.2")
    for chk in ("PQ-2", "PQ-4", "PQ-10"):
        res = qa.pq_observed(chk, ans, trace, None, cfg)
        assert res["pass"] is True, chk
        assert res["observed_by"]["instruction"] == "final_video_review.md@1.4" and res["rationale"]["at_sec"] >= 0
    a = {**OK_ANS, "hook_definition": "yes"}  # PQ-2: a definition fails
    assert qa.pq_observed("PQ-2", a, trace, None, cfg)["failed_parts"] == ["hook_definition"]
    a = {**OK_ANS, "hook_question": "no"}  # no angle at all fails
    assert qa.pq_observed("PQ-2", a, trace, None, cfg)["failed_parts"] == ["any_angle"]
    a = {**OK_ANS, "beats_order": "partly", "one_message": "partly"}  # PQ-4
    assert set(qa.pq_observed("PQ-4", a, trace, None, cfg)["failed_parts"]) == {"beats_order", "one_message"}
    a = {**OK_ANS, "ec_value_props": "two_or_more", "ec_cta_size": "small"}  # PQ-10
    assert set(qa.pq_observed("PQ-10", a, trace, None, cfg)["failed_parts"]) == {"ec_value_props", "ec_cta_size"}
    short = qa.ok(False, card_sec=1.2, min_sec=1.5)  # the code part (card length) fails on its own
    assert qa.pq_observed("PQ-10", OK_ANS, trace, None, cfg, card_sec=short)["failed_parts"] == ["card_sec"]


def test_pq_observed_without_review_is_na_unless_code_fails():
    cfg = QA.get("pq_observed")
    res = qa.pq_observed("PQ-10", None, {}, "no final-video review", cfg, card_sec=qa.ok(True, card_sec=1.6))
    assert res["pass"] is None  # the code part alone never passes an observation check
    res = qa.pq_observed("PQ-10", None, {}, "no review", cfg, card_sec=qa.ok(False, card_sec=1.0))
    assert res["pass"] is False
    assert qa.pq_observed("PQ-2", None, {}, "no review", cfg)["pass"] is None
