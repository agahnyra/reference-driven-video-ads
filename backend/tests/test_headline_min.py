"""Audio 1.98: voice-led cut moves keep every headline slot at least as long
as its headline needs to be readable on its own (rules.headline_min_lengths, service.headline_min_sec)."""
from app.core.rules import load_settings
from app.p4_planning import rules


def _slot(i, length, text, seq):
    return rules.PlannedSlot(i, seq, "usage", 100 + i, 200 + i, 0.0, 10.0, 0.0, length, 1.0, 4.0, 3.0,
                             on_screen_text=text)


def test_a_slot_at_its_headline_minimum_is_readable_without_a_hold():
    tcfg, cfg = load_settings("text_styles"), load_settings("selection")
    texts = ["Pick a card", "Plan your route", None, "Explore new land"]
    probe = [_slot(i, 3.0, t, i) for i, t in enumerate(texts)]  # each slot its own sequence: no hold
    mins = rules.headline_min_lengths(probe, None, tcfg, cfg)
    assert mins[2] is None and all(m and m >= rules.reading_sec(t, tcfg.get("reading_time")) for m, t in
                                   zip(mins, texts, strict=True) if t)
    tight = [_slot(i, m or 1.5, t, i) for i, (m, t) in enumerate(zip(mins, texts, strict=True))]
    wins = rules.text_windows(tight, None, tcfg, cfg)
    assert all(w.opaque >= w.need - 1e-3 and not w.held for w in wins)
    shorter = [_slot(i, (m - 0.1) if m else 1.5, t, i) for i, (m, t) in enumerate(zip(mins, texts, strict=True))]
    assert all(w.opaque < w.need for w in rules.text_windows(shorter, None, tcfg, cfg))
