"""The closing action must stand clear of the still threshold, and the frames before the end card must be as crisp
as the hook. Voiceover edit_words are tested in test_voiceover_lines.py."""
from app.core.rules import load_settings
from app.p4_planning.rules import closing_ok
from app.p4_planning.selection import SlotSpec, hazy_close
from tests.test_weak_window import _clip

SEL = load_settings("selection")
CA = SEL.get("closing_action")
SM = SEL.get("measure_labels")["static_max"]


def _st(peak, before=0.3, tail=0.0):
    return {"peak_before_end_sec": before, "still_tail_sec": tail, "peak_motion": peak, "visible_sec": 0.9}


def test_a_faint_closing_action_does_not_fit():
    assert not closing_ok(_st(0.452), CA, SM)  # peak 0.452, just over static_max
    for peak in (1.611, 2.141, 4.518, 6.861):  # real closings that passed PQ-8
        assert closing_ok(_st(peak), CA, SM)
    assert not closing_ok(_st(2.0, tail=0.4), CA, SM) and not closing_ok(_st(2.0, before=1.2), CA, SM)


def _closing():
    return SlotSpec(sequence_index=4, role="closing", order_index=1, duration=2.5, min_sec=2.5, max_sec=2.5,
                    end_cut=1.6)


def test_a_fogged_closing_is_hazy():
    seen = []

    def measure(sat):
        def fn(cid, a, b):
            seen.append((cid, a, b))
            return {"sat_med": sat}
        return fn
    c = _clip(214)
    r = hazy_close(_closing(), c, 1.1, SEL, measure(0.207))  # grey fog over the board
    assert r == "hazy last frames before the end card (saturation 0.21 < 0.23)"
    assert seen == [(214, 1.1, 2.0)]  # only the part before the end card is measured
    assert hazy_close(_closing(), c, 1.1, SEL, measure(0.31)) is None  # crisp gameplay 0.248 and up
    assert hazy_close(_closing(), c, 1.1, SEL, lambda *a: None) is None  # not measured: nothing is claimed
    hook = SlotSpec(sequence_index=0, role="hook", order_index=0, duration=2.0, min_sec=2.0, max_sec=2.0)
    assert hazy_close(hook, c, 1.1, SEL, measure(0.1)) is None


def test_numbered_headlines_hold_no_number():
    """A numbered step shows its number as a chip drawn by the render (G6).

    The headline holds only its keyword, and an ordinal prefix such as "First: …" is an error."""
    from app.core.rules import load_instruction
    ins = load_instruction("plan_selection")
    assert tuple(map(int, ins.version.split("."))) >= (3, 6)
    assert '"First: …"' not in ins.text and "round chip" in ins.text
    import re
    assert re.search(SEL.get("headline_rules")["ordinal_prefix"], "First: cards reshape the map", re.IGNORECASE)
