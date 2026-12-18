"""Visual creative pure rules (DFD 8.0, UC14): frame candidates, frame time, dark-frame filter, code frame score,
CTA source, headline checks (R9) and the layout template."""
import pytest
from PIL import Image

from app.core.rules import load_settings
from app.p1_brief.context import brief_context
from app.p4_planning.selection import ClipInfo
from app.p5_render.style import resolve
from app.p8_visual.adcopy import copy_fact_issues, validate_answer
from app.p8_visual.frames import (
    FrameCandidate,
    choose_cta,
    drop_dark,
    frame_time,
    headline_errors,
    pick_frame,
    rank_candidates,
    score_frame,
)
from app.p8_visual.layout import render_visual


def clip(cid, shot, hook, closing, start=0.0, end=4.0, anchors=None):
    return ClipInfo(clip_id=cid, shot_id=shot, media_id=1, start=start, end=end, description=f"clip {cid}",
                    tags={"product_position": "center"}, role_scores={"hook": hook, "closing": closing, "usage": 5.0},
                    feature_scores={}, valence=None, dominant_emotion=None, anchors=anchors or {})


def cand(label, c, answers, role_score=4.0, luma=100.0):
    return FrameCandidate(label=label, clip=c, role="hook", role_score=role_score, time_sec=1.0,
                          time_basis={"basis": "clip_middle"}, luma=luma, answers=answers)


def test_candidates_use_best_of_hook_closing_threshold_one_per_shot_top_k():
    cfg = load_settings("visual").get("candidates")
    clips = [clip(1, 1, 2.0, 2.9),  # below 3.0 on both (usage 5.0 is not a candidate role)
             clip(2, 2, 3.0, 1.0), clip(3, 3, 1.0, 4.5), clip(4, 3, 4.6, 1.0),  # 3 and 4 share a source shot
             clip(5, 5, 3.5, 3.6), clip(6, 6, 3.2, 0), clip(7, 7, 3.1, 0), clip(8, 8, 3.05, 0)]
    out = rank_candidates(clips, cfg)
    assert [c.clip_id for c, _, _ in out] == [4, 5, 6, 7, 8][: cfg["top_k"]]
    assert out[0][1] == "hook" and out[1][1] == "closing" and out[1][2] == 3.6
    assert all(c.clip_id not in (1, 3) for c, _, _ in out)


def test_frame_time_uses_evidence_inside_clip_else_middle():
    ev = load_settings("selection").get("in_point")["evidence_features"]
    tc = load_settings("visual").get("frame_time")
    c = clip(1, 1, 4, 4, start=10.0, end=14.0, anchors={"emotion": 12.6, "attention": 30.0})
    t, basis = frame_time(c, "hook", tc, ev)  # attention is outside the clip -> next feature (emotion)
    assert t == 12.6 and basis == {"basis": "evidence", "feature": "emotion", "at_sec": 12.6}
    t, basis = frame_time(clip(2, 2, 4, 4, start=10.0, end=14.0), "closing", tc, ev)
    assert t == 12.0 and basis["basis"] == "clip_middle"


def test_dark_frames_dropped_unless_all_are_dark():
    lim = load_settings("visual").get("min_mean_luma")
    a, b = cand("F1", clip(1, 1, 4, 4), {}, luma=lim - 1), cand("F2", clip(2, 2, 4, 4), {}, luma=lim + 30)
    keep, notes = drop_dark([a, b], lim)
    assert keep == [b] and "F1" in notes[0]
    keep, notes = drop_dark([a], lim)
    assert keep == [a] and "none dropped" in notes[0]


def test_frame_score_and_pick_with_role_score_tie_break():
    w = load_settings("visual").get("frame_score")
    best = {"product_visible": "yes", "sharp": "yes", "text_free_area": "top", "ui_clutter": "low"}
    mid = {"product_visible": "yes", "sharp": "yes", "text_free_area": "none", "ui_clutter": "medium"}
    assert score_frame(best, w)["total"] == 4.0 and score_frame(mid, w)["total"] == 2.5
    f1, f2 = cand("F1", clip(1, 1, 4, 4), mid, role_score=4.9), cand("F2", clip(2, 2, 4, 4), best, role_score=3.1)
    assert pick_frame([f1, f2], w).label == "F2"  # the model's answers decide through code, not the role score
    f3 = cand("F3", clip(3, 3, 4, 4), dict(best), role_score=3.5)
    assert pick_frame([f2, f3], w).label == "F3"  # equal frame score -> higher role score


def test_cta_source_brief_first():
    assert choose_cta("Play Hexlon now", "Download today", "brief_first") == ("Play Hexlon now", "brief")
    assert choose_cta("  ", "Download today", "brief_first") == ("Download today", "model")


def test_headline_checks_length_words_and_claims():
    cfg = load_settings("visual").get("headline")
    terms = load_settings("selection").get("claim_terms")
    assert headline_errors("Build your world, hex by hex", cfg, terms) == []
    assert any("claim" in e for e in headline_errors("The #1 proven strategy game", cfg, terms))
    assert any("characters" in e for e in headline_errors("x" * (cfg["max_chars"] + 1), cfg, terms))
    assert any("words" in e for e in headline_errors(" ".join(["go"] * (cfg["max_words"] + 1)), cfg, terms))


def test_answer_validation_needs_every_frame_once():
    cfg = load_settings("visual").get("headline")
    fr = {"product_visible": "yes", "sharp": "yes", "text_free_area": "top", "ui_clutter": "low", "rationale": "r"}
    ans = {"frames": [{"label": "F1", **fr}, {"label": "F1", **fr}, {"label": "F9", **fr}], "headline": "Hex by hex",
           "cta": ""}
    errs = validate_answer(ans, ["F1", "F2"], cfg, [], 24, None)
    assert any("not answered: F2" in e for e in errs) and any("unknown" in e for e in errs)
    assert any("more than once" in e for e in errs) and "cta is empty" in errs
    assert validate_answer({"frames": [{"label": "F1", **fr}], "headline": "Hex", "cta": ""}, ["F1"], cfg, [], 24,
                           "Play now") == []
    assert validate_answer({"frames": [{"label": "F1", **fr, "sharp": "maybe"}], "headline": "Hex", "cta": "x"},
                           ["F1"], cfg, [], 24, None)[0].startswith("schema:")



class _B:  # brief / project stand-ins for brief_context (attribute access, like the ORM rows)
    def __init__(self, **kv):
        self.__dict__.update(kv)


def test_fact_check_of_headline_and_model_cta_only_with_user_text():
    """R9: with user brief/project text every number in the headline and the model's CTA must be
    supported by that text or the brief's CTA; without it nothing is checked (RQ2-frozen behaviour)."""
    cfg = load_settings("visual").get("headline")
    fr = {"label": "F1", "product_visible": "yes", "sharp": "yes", "text_free_area": "top", "ui_clutter": "low",
          "rationale": "r"}
    brief = _B(product_name="Hexlon", brand_name="Orba", purpose="Show the 4 biomes", target_audience=None,
               avoid="Never say 99 levels")
    ctx = brief_context(brief, _B(description=None, facts=["Over 10,000 players"]))
    good = {"frames": [fr], "headline": "Join 10K players", "cta": "Explore 4 biomes"}
    assert validate_answer(good, ["F1"], cfg, [], 24, None, ctx) == []
    bad = {"frames": [fr], "headline": "99 levels to win", "cta": "Top 3 game"}  # 'avoid' never supports
    issues = copy_fact_issues(bad, ctx, None)
    assert [(i["field"], i["token"]) for i in issues] == [("headline", "99"), ("cta", "3")]
    errs = validate_answer(bad, ["F1"], cfg, [], 24, None, ctx)
    assert len(errs) == 2 and errs[0].startswith("headline: '99' does not appear")
    assert copy_fact_issues(bad, ctx, "Get 3 free packs") == [i for i in issues if i["field"] == "headline"]
    assert [i["field"] for i in copy_fact_issues(bad, ctx, None, ("headline",))] == ["headline"]  # brief CTA used
    assert validate_answer(bad, ["F1"], cfg, [], 24, None) == [] and copy_fact_issues(bad, None, None) == []


@pytest.mark.parametrize("ratio", ["9:16", "4:5", "16:9"])
@pytest.mark.parametrize("area", ["top", "bottom", "none"])
def test_layout_places_headline_in_observed_free_area(tmp_path, ratio, area):
    vcfg, rcfg = load_settings("visual"), load_settings("render")
    W, H = rcfg.get("formats")[ratio]
    frame = tmp_path / "f.png"
    Image.new("RGB", (1920, 1080), (40, 120, 60)).save(frame)
    out = tmp_path / "v.png"
    style = resolve("conversion", "instagram_reels", None, ratio, {})
    lay = render_visual(frame, out, (W, H), 0.5, "Build your world, hex by hex", "Play Hexlon now", area,
                        vcfg.get("layouts")[ratio], style, "Hexlon")
    assert Image.open(out).size == (W, H)
    hb, cb = lay["headline_box"], lay["cta_box"]
    assert lay["headline_placed"] == ("bottom" if area == "bottom" else "top")
    assert hb[3] < cb[1]  # the headline never covers the CTA button
    assert lay["text_style"] == style.text["name"] and lay["cta_style"] == style.end["cta_style"]
    assert cb[3] <= H * (1 - style.safe["bottom"])  # CTA above the channel's bottom safe zone
    assert 0 <= hb[0] and hb[2] <= W and 0 <= hb[1] and cb[3] <= H
    if lay["headline_placed"] == "top":
        assert hb[1] < H * 0.2
