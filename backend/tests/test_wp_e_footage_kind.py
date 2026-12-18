"""CG / screen-capture footage keeps its palette, so PQ-15 does not judge its colour cast; camera footage stays
matched."""
from app.core.rules import load_settings
from app.p5_render.qa import pq15_colour
from app.p5_render.service import footage_kind

FK = load_settings("edit_tools").get("footage_kind")
QA15 = load_settings("qa").get("pq15_colour")


def test_rule_on_the_brief_content_types():
    assert footage_kind(["gameplay"], FK)["kind"] == "cg"  # a game
    assert footage_kind(["product_demo", "unboxing"], FK)["kind"] == "camera"  # a physical product
    assert footage_kind(["gameplay", "product_demo"], FK)["kind"] == "camera"  # mixed: matched
    assert footage_kind([], FK)["kind"] == "camera" and footage_kind(None, None)["kind"] == "camera"
    cg = footage_kind(["gameplay"], FK)
    assert cg["why"] == "CG/screen-capture footage: palette is art direction" and cg["source"] == "design decision"


def cut(t, warm, luma=0.3):
    side = {"neutral": [0.5, 0.5, 0.5], "share": 0.5, "luma": luma}
    return {"t": t, "slots": [0, 1], "out": side, "in": {**side, "neutral": warm, "luma": luma}}


def test_pq15_cast_not_judged_for_cg_but_exposure_is():
    cuts = [cut(4.5, [0.8, 0.5, 0.2])]  # a strong orange shift
    cam = pq15_colour(cuts, QA15, footage_kind(["product_demo"], FK))
    assert cam["parts"]["cast"]["pass"] is False
    cg = pq15_colour(cuts, QA15, footage_kind(["gameplay"], FK))
    assert cg["parts"]["cast"]["pass"] is None and "art direction" in cg["parts"]["cast"]["why"]
    assert cg["parts"]["exposure"]["pass"] is True
    dark = [{**cut(4.5, [0.5, 0.5, 0.5]), "in": {**cut(4.5, [0.5, 0.5, 0.5])["in"], "luma": 0.05}}]
    assert pq15_colour(dark, QA15, footage_kind(["gameplay"], FK))["parts"]["exposure"]["pass"] is False
