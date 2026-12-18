"""Plan checks text_reading_time (every on-screen text is shown at least its reading time,
text_styles.json reading_time) and ui_panel_max (at most one still UI panel per creative)."""
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning import template as tpl
from app.p4_planning.rules import check_plan, end_card_cut, errors, pair_conflicts, reading_sec
from app.p4_planning.selection import ClipInfo, as_planned, legal_lists, select_clips
from app.p5_render.service import reading_sec as render_reading_sec
from app.p5_render.style import resolve
from tests.test_goal_planning import BRIEF, clips_lib
from tests.test_legal_candidates import _tpl
from tests.test_planning_rules import S

RT = load_settings("text_styles").get("reading_time")
PANEL = {"product_part": "market menu", "setting": "card market interface"}
C194_CLOSING = "Hexlon, a hex-grid roguelite deckbuilder"


def _issues(slots, rule, end_card=None):
    return [i for i in check_plan(slots, sum(s.length for s in slots), end_card=end_card) if i.rule == rule]


def _end_card(goal="conversion"):
    e = resolve(goal, "instagram_reels", None, "9:16").end
    return {"enabled": e["enabled"], "sec": e["sec"], "min_clip_sec": e["min_clip_sec"]}


def test_config_reads_the_render_reading_time():
    sel = load_settings("selection")
    assert tuple(int(x) for x in sel.version.split(".")) >= (1, 23)
    # the numbers live in text_styles.json only, plus the transition trims the render applies
    assert sel.get("text_reading_time")["level"] == "advisory_retry" and set(sel.get("text_reading_time")) <= {
        "level", "transitions"}
    assert "text_styles.json reading_time" in sel.items["text_reading_time"]["source"]
    assert sel.get("ui_panel_max") == {"max_per_creative": 1, "level": "advisory_retry"}
    assert "2026-12-07" in sel.items["ui_panel_max"]["source"] and "design decision" in sel.source("ui_panel_max")
    for t in ("", "Go", "Play cards to reshape the map", C194_CLOSING):
        assert reading_sec(t, RT) == render_reading_sec(t, RT)  # the same formula render holds a headline by


def test_c194_closing_text_before_the_end_card():
    """Real case: a rendered plan closed on a 3.0 s slot with a 1.6 s end card (conversion), so the headline had
    1.4 s; 40 characters need 2.67 s."""
    ec = _end_card()
    assert ec["enabled"] and ec["sec"] == 1.8  # the reward card holds 1.8 s for conversion
    hook = S(0, seq=0, role="hook", length=1.8)
    close = S(1, seq=1, role="closing", length=3.0, text=C194_CLOSING)
    assert end_card_cut(close, ec) == 1.8
    (iss,) = _issues([hook, close], "text_reading_time", ec)
    assert iss.level == "advisory_retry" and iss.slots == [1]
    assert "needs 2.67 s" in iss.message and "shown 1.20 s" in iss.message and "end card" in iss.message
    assert "at most 14 characters" in iss.message
    close.on_screen_text = "Play Hexlon"  # 11 characters: 0.73 s
    assert not _issues([hook, close], "text_reading_time", ec)
    close.on_screen_text = C194_CLOSING
    assert not _issues([hook, close], "text_reading_time")  # no end card: the whole 3.0 s


def test_hook_of_its_own_sequence_cannot_be_held():
    text = "Play cards to reshape the map"  # 29 characters: 1.93 s (hook 1.8 s)
    hook = S(0, seq=0, role="hook", length=1.8, text=text)
    nxt = S(1, seq=1, length=2.1)
    (iss,) = _issues([hook, nxt], "text_reading_time")
    assert "new sequence" in iss.message and "at most 27 characters" in iss.message
    nxt.sequence_index = 0  # same sequence, no text: render holds the headline into it
    assert not _issues([hook, nxt], "text_reading_time")
    nxt.on_screen_text = "Every card"
    assert "its own text" in _issues([hook, nxt], "text_reading_time")[0].message
    nxt.on_screen_text = None
    panel = S(1, seq=0, length=2.1, **PANEL)
    assert "UI or text panel" in _issues([hook, panel], "text_reading_time")[0].message


def test_too_short_for_any_text():
    (iss,) = _issues([S(0, length=0.6, text="Go"), S(1, seq=1)], "text_reading_time")
    assert "leave it empty or put the text on a longer slot" in iss.message


def test_one_ui_panel_per_creative():
    """Real case: a plan placed two still UI panels (a market and a world map) as feature slots."""
    a, b = S(1, **PANEL), S(3, **PANEL)
    slots = [S(0), a, S(2), b]
    (iss,) = _issues(slots, "ui_panel_max")
    assert iss.level == "advisory_retry" and iss.slots == [1, 3]
    assert not _issues([S(0), a, S(2), S(3)], "ui_panel_max")
    assert pair_conflicts(a, b) == ["ui_panel_max"] and pair_conflicts(a, S(2)) == []
    b.pinned = "intro"  # brand-kit pins are exempt
    assert not _issues(slots, "ui_panel_max") and pair_conflicts(a, b) == []


def test_legal_lists_offer_a_panel_to_one_slot_only():
    def ci(cid, panel):
        return ClipInfo(clip_id=cid, shot_id=cid, media_id=1, start=0.0, end=6.0, description=f"clip {cid}",
                        tags=dict(PANEL) if panel else {"product_part": f"board {cid}", "setting": f"place {cid}"},
                        role_scores={}, feature_scores={}, valence="positive", dominant_emotion="excitement")
    t = _tpl(4)
    ranked = [[ci(1, False), ci(2, False)], [ci(10, True), ci(3, False)], [ci(11, True), ci(4, False)],
              [ci(5, False), ci(6, False)]]
    lists, _ = legal_lists(t, ranked, 5, None, load_settings("selection"))
    panels = [i for i, lst in enumerate(lists) for c in lst if c.clip_id in (10, 11)]
    assert panels == [1]  # slot 2 keeps the first panel; slot 3 is offered a moment of play instead
    planned = [as_planned(i, t.slots[i], lst[-1], None) for i, lst in enumerate(lists)]
    assert not [i for i in errors(check_plan(planned, 8.0)) if i.rule == "ui_panel_max"]


def test_long_text_goes_back_to_the_model_once():
    t = tpl.from_goal("conversion", "build", 15)
    lib = clips_lib()
    cands = [[c for c in lib if c.length >= s.duration] for s in t.slots]
    calls = {"n": 0}

    def responder(*a, **k):
        calls["n"] += 1
        used, prev, slots = set(), None, []
        for i, cs in enumerate(cands):
            c = next(c for c in cs if c.clip_id not in used and c.shot_id != prev)
            used.add(c.clip_id)
            prev = c.shot_id
            last = i == len(cands) - 1
            slots.append({"slot": i + 1, "clip_id": c.clip_id, "rationale": "fits",
                          "on_screen_text": (C194_CLOSING if calls["n"] == 1 else "Hexlon") if last else
                          ("" if i % 2 else ["Kur", "Topla", "Savun", "Kazan"][i // 2 % 4])})  # N-13 gaps
        return {"story": "s", "slots": slots}

    fake = FakeProvider({"plan_selection": responder})
    res = select_clips(fake, "sys", t, cands, BRIEF, [], 2000, 2, {}, end_card=_end_card())
    assert res.rounds == 1 and not [i for i in res.issues if i.rule == "text_reading_time"]
    msg = fake.calls[1]["history"][0][1]
    assert "text_reading_time: slot" in msg and "characters or leave it empty" in msg
    assert fake.calls[0]["parts"][-1].text == fake.calls[1]["parts"][-1].text  # the prompt itself is unchanged
