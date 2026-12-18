"""Story and continuity (naturalness check N-10, selection.json story_continuity): the product state never goes
back in a how-to, the hook picture is paid off, each verified offer is spoken once."""
from app.core.rules import load_settings
from app.p4_planning import narration as nar
from app.p4_planning.rules import PlannedSlot, _Ctx, state_of, story_issues

SEL = load_settings("selection")
SC = SEL.get("story_continuity")
ST = SC["state"]
NAMES = [x["name"] for x in ST["stages"]]

# observed descriptions from a real car phone holder library
BOX = "A hand lifts the black round phone holder out of the box and tilts it toward the camera."
PEEL = "A person peels off the white protective film from the adhesive pad on the bottom of the phone holder."
STICK = "A person's hands place a green number 1 sticker onto the black car phone holder inside a car."
DASH = "A person places the phone holder onto the car dashboard and presses it down."
ROT = "From a side angle, a hand rotates the phone on the dashboard holder to demonstrate its swivel."
ADJ = "The hand holds and adjusts the phone holder on the left side of the dashboard near the window."
MOUNT = "A hand rotates the smartphone mounted on the car dashboard phone holder left and right."


def _name(desc, screen=None):
    k = state_of(desc, None, screen, ST)
    return NAMES[k] if k is not None else None


def test_states_from_the_observed_descriptions():
    assert [_name(d) for d in (BOX, PEEL, STICK, DASH, ROT, ADJ, MOUNT)] == [
        "in_box", "prepared", "prepared", "installed", "in_use", "installed", "in_use"]
    assert _name("A hand on a table.") is None
    assert _name("A hand on a table.", {"value": "navigation_map"}) == "in_use"  # a screen in use
    assert _name("A hand on a table.", {"value": "no_screen_visible"}) is None


def _ps(i, desc, role="feature", seq=None, part=None, clip=None):
    return PlannedSlot(index=i, sequence_index=i if seq is None else seq, role=role, clip_id=clip or i + 1,
                       shot_id=i + 1, clip_start=0.0, clip_end=5.0, in_point=0.0, out_point=1.5, min_sec=1.0,
                       max_sec=2.0, role_score=0.5, tags={"product_part": part} if part else {}, valence=None,
                       dominant_emotion=None, description=desc)


def _issues(slots, concept):
    c = _Ctx(SEL, [])
    story_issues(c, slots, SC, concept)
    return [(i.rule, i.level, i.slots) for i in c.issues]


def test_a_how_to_never_goes_back():
    backwards = [_ps(0, PEEL, "hook"), _ps(1, BOX), _ps(2, DASH), _ps(3, STICK), _ps(4, ROT), _ps(5, ADJ),
                 _ps(6, MOUNT)]
    got = _issues(backwards, "demo_howto")
    R = "advisory_retry"  # retried in the build, never blocks approval
    assert ("state_continuity", R, [2, 3]) in got and ("state_continuity", R, [4, 5]) in got
    assert not [g for g in _issues(backwards, "three_reasons") if g[0] == "state_continuity"]  # not a how-to
    forward = [_ps(0, MOUNT, "hook"), _ps(1, BOX), _ps(2, PEEL), _ps(3, DASH), _ps(4, ROT)]
    assert not [g for g in _issues(forward, "demo_howto") if g[0] == "state_continuity"]  # the hook may show the end


def test_the_hook_picture_is_paid_off():
    hook = _ps(0, "A hand holds a box.", "hook", part="gift box")
    lone = [hook, _ps(1, "Leaves in the wind.", part="tree"), _ps(2, "A cat sleeps.", part="cat")]
    assert ("hook_payoff", "warning", [0]) in _issues(lone, "three_reasons")
    assert not _issues(lone, None)  # no concept: no story to pay off
    paid = [hook, _ps(1, "A cat sleeps.", part="cat"), _ps(2, BOX, part="gift box")]
    assert not [g for g in _issues(paid, "three_reasons") if g[0] == "hook_payoff"]


FACTS = ["Kompakt tasarımı araçta az yer kaplar.", "Türkiye'nin her yerine ücretsiz kargo.",
         "Kapıda ödeme seçeneği var."]


def test_each_offer_is_spoken_once():
    offers = nar.offers_of(FACTS, "tr")
    assert [lab for lab, _ in offers] == ["Ücretsiz kargo", "Kapıda ödeme"]
    from tests.test_narration import GOOD, _ck

    ck = _ck()
    ck.offers = offers
    base = [dict(s) for s in GOOD]
    errs = nar.validate({"sentences": base}, ck)
    assert any("say the offer 'Ücretsiz kargo' once" in e and "in these words, in this order" in e for e in errs)
    once = [*base[:3], dict(base[3], text="Kargo ücretsiz, kapıda ödeme de var, hemen sipariş ver.")]
    assert not [e for e in nar.validate({"sentences": once}, ck) if "offer" in e]
    twice = [*base[:2], dict(base[2], text="Kargo ücretsiz."), once[3]]
    assert any("only once" in e for e in nar.validate({"sentences": twice}, ck))


def _tagged(i, tags, role="feature"):
    s = _ps(i, None, role)
    s.tags = tags
    return s


def test_the_observed_state_tags_win_over_the_descriptions():
    """One stage per slot. The analysis' clip_state tags come first, read as the value at the clip's end (tape
    yes_to_no, holder attached, phone mounted, phone off the holder); the description stages count only for a clip
    whose tags give none."""
    from app.p4_planning.rules import slot_stage

    def stage(tags, desc=None):
        k, src, _ = slot_stage(desc, None, None, tags, ST)
        return (NAMES[k] if k is not None else None), src

    assert stage({"tape_on": "yes_to_no", "phone_mounted": "no"}) == ("prepared", "tags")
    assert stage({"holder_attached": "no_to_yes", "phone_mounted": "no"}) == ("installed", "tags")
    assert stage({"phone_mounted": "yes", "holder_attached": "yes"}) == ("in_use", "tags")
    assert stage({"tape_on": "yes"}) == ("in_box", "tags")
    assert stage({"phone_mounted": "no", "holder_attached": "no"}, BOX) == ("in_box", "regex")  # tags give none
    assert stage({}, "A hand on a table.") == (None, None)
    ok = [_tagged(0, {"phone_mounted": "yes"}, "hook"), _tagged(1, {"tape_on": "yes_to_no", "phone_mounted": "no"}),
          _tagged(2, {"holder_attached": "no_to_yes", "phone_mounted": "no"}), _tagged(3, {"phone_mounted": "yes"})]
    assert not [g for g in _issues(ok, "demo_howto") if g[0] == "state_continuity"]
    back = [*ok, _tagged(4, {"phone_mounted": "no", "holder_attached": "yes"})]  # phone off after it was in
    assert ("state_continuity", "advisory_retry", [3, 4]) in _issues(back, "demo_howto")
    rest = [_tagged(0, {}, "hook"), _tagged(1, {"holder_attached": "yes", "phone_mounted": "no"}),
            _tagged(2, {"tape_on": "no"})]  # resting on the dashboard, then a hand-held, peeled holder
    assert ("state_continuity", "warning", [1, 2]) in _issues(rest, "demo_howto")
    tape = [_tagged(0, {}, "hook"), _tagged(1, {"tape_on": "no"}), _tagged(2, {"tape_on": "yes"})]
    assert ("state_continuity", "advisory_retry", [1, 2]) in _issues(tape, "demo_howto")


def test_a_verified_offer_is_no_price_claim():
    """The offer "Ücretsiz kargo" must not be flagged as the unverified claim term 'ücretsiz' when the offer rule
    asks for it: the verified offer phrases are taken out before the claim check, a free claim elsewhere is not."""
    from tests.test_narration import GOOD, _ck

    ck = _ck()
    ck.offers = nar.offers_of(FACTS, "tr")
    said = [*GOOD[:3], dict(GOOD[3], text="Kargo ücretsiz, kapıda ödeme de var, hemen sipariş ver.")]
    assert not [e for e in nar.validate({"sentences": said}, ck) if "claim" in e]
    free = [*GOOD[:2], dict(GOOD[2], text="Üstelik tamamen ücretsiz."), said[3]]
    assert any("claim" in e and "ücretsiz" in e for e in nar.validate({"sentences": free}, ck))
