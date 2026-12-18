"""G1 continuous narration: the whole-ad script as sentences with anchors.

The script is checked by code (syllable budget, group fit, anchors, CTA, keyword spoken, no ownership, symbols,
tags), stored as plan_meta.voiceover for the audio step, and edited as a whole (UC12)."""
import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning import narration as nar
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

CFG = nar.cfg_of()
SPOKEN_CTA = load_settings("audio").get("spoken_cta")


def test_turkish_syllables_are_vowels():
    assert nar.syllables("Navigasyonu açınca telefonu nereye koyuyorsun?", "tr", CFG) == 19
    assert nar.syllables("Sen de hemen sipariş ver.", "tr", CFG) == 8
    assert nar.syllables("İstediğin açıya çevir", "tr", CFG) == 9


def test_instruction_3_is_one_read_with_rules_only():
    from app.core.rules import load_instruction
    from tests.test_audio_instructions import LEAKED

    ins = load_instruction(nar.INSTRUCTION)
    low = " ".join(ins.text.lower().split())
    assert tuple(map(int, ins.version.split("."))) >= (3, 0)
    assert "one continuous read" in low and "never claims to own" in low
    assert not [w for w in LEAKED if w in low] and '"' not in ins.text


def test_budget_from_the_video_the_card_and_the_rate():
    b = nar.budget_of(20.0, 2.2, 0.15, 0.15, 6.0, "test", CFG)
    assert (b.syllables_max, b.syllables_min) == (118, 86)


def _slots():
    """Four slots of a Turkish how-to: hook, a headline slot, a plain slot, the closing with a 1.8 s end card."""
    return [nar.SlotLine(1, 11, "hook", 0.0, 2.2, 1.8, 3.2, "hand swivels the phone", "Telefonu nereye koyuyorsun?"),
            nar.SlotLine(2, 12, "feature", 2.2, 2.2, 1.6, 2.6, "film peeled off", "Bandı sök"),
            nar.SlotLine(3, 13, "usage", 4.4, 2.2, 1.6, 2.6, "holder pressed on the dash", None),
            nar.SlotLine(4, 14, "closing", 6.6, 3.4, 3.0, 3.8, "phone on the mount", None, end_card=1.8)]


def _ck(slots=None, voice=None):
    slots = slots or _slots()
    b = nar.budget_of(10.0, 1.8, 0.15, 0.15, 6.0, "test", CFG)
    return nar.Checks(slots, "tr", b, "Hemen sipariş ver", SPOKEN_CTA, [], voice, CFG, [], nar.delivery_cfg(),
                      ["Vexora"])


# fits the 10 s video with its pauses: the as-read comma and sentence pauses (measured per mark) are counted
GOOD = [{"text": "Telefonu nereye koyuyorsun?", "slot": 1, "tags": ["curious"]},
        {"text": "Bak, önce bandını sök, sonra panele bastır.", "slot": 2, "tags": ["confident"]},
        {"text": "Yerinde duruyor.", "slot": None, "tags": ["happy"]},
        {"text": "Üstelik kurması kolay, hemen sipariş ver.", "slot": 4, "tags": ["warm"]}]


def test_a_natural_script_passes():
    assert nar.validate({"sentences": GOOD}, _ck()) == []
    assert nar.groups_of(GOOD) == [(1, [0]), (2, [1, 2]), (4, [3])]


def test_anchor_cta_symbol_tag_and_ownership_errors():
    bad = [dict(s) for s in GOOD]
    bad[1] = {"text": "Bak, ben de aldım [laughs], 360° dönüyor.", "slot": 2, "tags": ["shouting"]}
    bad[3] = {"text": "Kurması çok kolay.", "slot": 3, "tags": []}
    errs = " | ".join(nar.validate({"sentences": bad}, _ck()))
    for part in ("no brackets", "write ['°'] as words", "tag 'shouting' is not in the catalogue", "never claims to own",
                 "slots [4] need a sentence", "call to action out loud"):
        assert part in errs, part
    first = [dict(s, slot=2 if i == 0 else s["slot"]) for i, s in enumerate(GOOD)]
    assert "sentence 1 must start on slot 1" in " ".join(nar.validate({"sentences": first}, _ck()))


def test_group_fit_and_budget_name_syllables_to_cut_or_add():
    long_hook = [dict(GOOD[0], text="Navigasyonu açınca telefonu nereye koyuyorsun, yolda hep elinde mi tutuyorsun, "
                                    "yoksa bir yere mi sıkıştırıyorsun?"), *GOOD[1:]]
    errs = nar.validate({"sentences": long_hook}, _ck())
    assert any(e.startswith("sentence 1 (slot 1) take about") and "cut about" in e for e in errs)
    short = [GOOD[0], {"text": "Bandı sök.", "slot": 2, "tags": []}, GOOD[3]]
    errs = nar.validate({"sentences": short}, _ck())
    assert any("add about" in e for e in errs)


def test_the_total_counts_the_sentence_pauses_and_a_slower_take():
    """The total is the estimate with its pauses, at a read_spread slower take: a script can fit by syllables and
    still read longer than the video. Turkish pauses are measured per mark (pauses_per_mark.tr, as read, shortened
    by the Turkish tempo fit) instead of a flat pause per sentence."""
    texts = [x["text"] for x in GOOD]
    total, read = sum(nar.syllables(t, "tr", CFG) for t in texts), nar.est_sec(texts, "tr", 6.0, CFG)
    marks, fit = nar.pause_model("tr")
    pauses = sum(nar.mark_pauses(t, marks) for t in texts) / fit
    assert abs(read - (total / 6.0 + pauses)) < 1e-9 and CFG["read_spread"] == 0.04
    ck = _ck()  # the syllables fit (cap = the script) but the pauses do not
    ck.budget = nar.Budget(6.0, "test", round(total / 6.0 + 0.4, 2), 0.15, 0.15, 1.8, 0, total)
    errs = nar.validate({"sentences": GOOD}, ck)
    assert any("sentence pauses" in e and "cut about" in e for e in errs)
    ck.budget = nar.Budget(6.0, "test", round(read * 1.04 + 0.35, 2), 0.15, 0.15, 1.8, 0, total)
    assert not any("sentence pauses" in e for e in nar.validate({"sentences": GOOD}, ck))


def test_a_sentence_on_a_fixed_cut_starts_in_audios_window():
    """A sentence anchored on a fixed cut starts inside its window: lead-in + the read before it lies within
    [cut - max_lead_sec, cut + anchor_late_sec], and is not late at a read_spread slower take."""
    texts = [x["text"] for x in GOOD]
    before = nar.est_sec(texts[:3], "tr", 6.0, CFG)
    at, slow = 0.15 + before, 0.15 + before * 1.04

    def errs_with(cut):
        slots = _slots()
        slots[3] = nar.SlotLine(4, 14, "closing", cut, 3.4, 3.0, 3.8, "phone on the mount", None, end_card=1.8)
        ck = _ck(slots)
        ck.fixed, ck.window = [4], (0.3, 0.6)
        return [e for e in nar.fixed_cut_errors(nar.groups_of(GOOD), texts, ck)]

    assert errs_with(round(at, 2)) == []
    early = errs_with(round(at + 1.0, 2))
    assert len(early) == 1 and "before its window" in early[0] and "add about" in early[0]
    late = errs_with(round(slow - 0.65, 2))  # in the window at the estimate, late at a 4% slower take
    assert at <= round(slow - 0.65, 2) + 0.6 and len(late) == 1 and "slower take" in late[0]
    ck = _ck()
    ck.fixed = []  # a cut that follows the voice is not checked here
    assert nar.fixed_cut_errors(nar.groups_of(GOOD), texts, ck) == []


def test_fixed_slots_follow_audios_placement():
    from types import SimpleNamespace

    meta = {"audio": {"cut_grid": {"beat_sec": 0.5, "snap": {"template": {"bars": [{"cut": 2, "role": "climax"}]}}}}}
    take = {"voice_led_cuts": True}
    assert nar.fixed_slots(SimpleNamespace(status="draft", plan_meta=meta), _slots(), take) == [3]
    assert nar.fixed_slots(SimpleNamespace(status="approved", plan_meta=meta), _slots(), take) == [1, 2, 3, 4]
    assert nar.fixed_slots(SimpleNamespace(status="draft", plan_meta=meta), _slots(), {}) == [1, 2, 3, 4]


def test_earliest_cut_follows_audios_voice_led_ranges():
    """A voice-led cut can move inside its stretch with every slot in range; a fixed cut stays. Since audio 1.98
    (partial shift) the last slot and the slot before a fixed cut move as far as the slots after them allow."""
    sl = _slots()  # starts 0 / 2.2 / 4.4 / 6.6, video 10 s
    assert nar.earliest_cut(sl, [], 2) == 1.8  # slot 1 keeps its 1.8 s minimum
    assert nar.earliest_cut(sl, [], 3) == 3.6  # slots 3-4 can hold at most 2.6 + 3.8 s before the end
    assert nar.earliest_cut(sl, [], 4) == 6.2  # the last slot: at most its 3.8 s maximum before the end
    assert nar.earliest_cut(sl, [4], 3) == 4.0  # the slot before a fixed cut: at most 2.6 s before it
    assert nar.earliest_cut(sl, [3], 3) == 4.4  # a fixed cut


def test_the_read_before_the_last_anchor_keeps_the_n2_floor():
    """The syllables before an anchored sentence, over the time to its earliest start, stay at or above the N-2
    floor, so a script stretched to a late cut is not read too slowly. A read from the sentence to the end slower
    than the floor adds what it lacks (here 0.2 syllables)."""
    texts = [x["text"] for x in GOOD]  # 11 + 14 + 6 syllables before the closing sentence (14)
    ck = _ck()
    ck.rate_floor = 5.0
    assert nar.rate_floor_errors(nar.groups_of(GOOD), texts, ck) == []
    ck.rate_floor = 5.5  # since audio 1.98 the closing cut can come at 6.2 s (partial shift), so the closing sentence
    errs = nar.rate_floor_errors(nar.groups_of(GOOD), texts, ck)  # fits; the read from sentence 2 to the end binds
    assert len(errs) == 1 and "sentence 2 on slot 2" in errs[0] and "add about 1 syllables" in errs[0]
    ck.rate_floor = 0.0  # no floor configured: no check
    assert nar.rate_floor_errors(nar.groups_of(GOOD), texts, ck) == []


def test_every_anchored_sentence_keeps_the_floor_and_the_worst_is_named():
    """A late fixed cut early in the script with few syllables before it binds first."""
    slots = _slots()
    slots[1].start = 3.5
    ck = _ck(slots)
    ck.fixed, ck.rate_floor = [2], 5.5
    short = [dict(GOOD[0], text="Bak."), *GOOD[1:]]
    errs = nar.rate_floor_errors(nar.groups_of(short), [x["text"] for x in short], ck)
    assert len(errs) == 1 and "sentence 2 on slot 2" in errs[0]


def test_a_read_between_the_floor_and_the_tempo_fit_target_warns_for_margin():
    """A script whose take would land on the N-2 edge, below the tempo-fit target, gets a margin warning."""
    texts = [x["text"] for x in GOOD]
    ck = _ck()
    ck.rate_floor, ck.rate_target = 5.0, 5.7
    assert nar.rate_floor_errors(nar.groups_of(GOOD), texts, ck) == []
    warns = nar.rate_margin_warnings(nar.groups_of(GOOD), texts, ck)
    assert len(warns) == 1 and "add about 3 syllables before sentence 4" in warns[0] and "for margin" in warns[0]
    ck.rate_target = 5.0  # a target at the floor leaves no margin band
    assert nar.rate_margin_warnings(nar.groups_of(GOOD), texts, ck) == []


def test_a_headline_keyword_late_in_its_sentence_is_flagged_before_the_take():
    """N-9: the renderer starts a headline on its spoken keyword only when its reading time + min_hold_sec fits before
    the slot (or the next text-less slot it carries into) ends. Planning estimates the keyword time from the
    syllables before it and asks for the keyword early in the sentence."""
    ow = {"enabled": True, "min_len": 3, "min_prefix": 3, "early_sec": 0.067, "min_hold_sec": 0.3,
          "max_lead_sec": 0.2, "carry_cut": True}
    late = [GOOD[0], {"text": "Bak, şimdi önce şu koruyucu filmi tutup bandını sök.", "slot": 2,
                      "tags": []}, GOOD[2], GOOD[3]]
    texts = [x["text"] for x in late]
    ck = _ck()
    ck.on_word, ck.reading = dict(ow), {"chars_per_sec": 15, "min_sec": 0.834}
    assert nar.keyword_time_errors(nar.groups_of(GOOD), [x["text"] for x in GOOD], ck) == []
    assert nar.keyword_time_errors(nar.groups_of(late), texts, ck) == []  # it carries into text-less slot 3
    ck.on_word["carry_cut"] = False
    errs = nar.keyword_time_errors(nar.groups_of(late), texts, ck)
    assert len(errs) == 1 and "slot 2 shows 'Bandı sök'" in errs[0] and "'bandını'" in errs[0]
    ck.on_word = {}  # no on_word rule in the profile: no check
    assert nar.keyword_time_errors(nar.groups_of(late), texts, ck) == []


def test_a_headline_keyword_is_spoken_in_its_slot():
    s = [GOOD[0], {"text": "Bak, panele bastır, yerinde dursun ve öyle kalsın.", "slot": 2, "tags": []},
         GOOD[2], GOOD[3]]
    errs = nar.validate({"sentences": s}, _ck())
    assert any("slot 2 shows 'Bandı sök'" in e for e in errs)
    assert nar.keyword_spoken("Bandı sök", "önce bandını sök", CFG)
    assert nar.keyword_spoken("360° döner", "üç yüz altmış derece dönüyor", CFG)


def test_the_hook_speaks_the_hook_angle():
    voice = {"angle": "curiosity", "patterns": [r"\b(nasıl|neden|nereye|kim)\b[^.!?]*\?"], "label": "c", "hint": "h",
             "edit": []}
    assert nar.validate({"sentences": GOOD}, _ck(voice=voice)) == []
    flat = [dict(GOOD[0], text="Bu tutucu telefonu sağlam tutar, harita hep önünde."), *GOOD[1:]]
    assert any("hook angle curiosity" in e for e in nar.validate({"sentences": flat}, _ck(voice=voice)))


def _script_for(ck):
    """A valid script for any storyboard: each required anchor group sized to its slots as they stand."""
    need = nar.required_anchors(ck.slots)
    by = {s.number: s for s in ck.slots}
    out = []
    tags = {"hook": "curious", "feature": "confident", "payoff": "happy", "cta": "warm"}
    for k, n in enumerate(need):
        last = need[k + 1] - 1 if k + 1 < len(need) else ck.slots[-1].number
        cover = [by[x] for x in range(n, last + 1)]
        head = (by[n].text or "").strip()
        cta = "Play now" if n == ck.slots[-1].number else ""
        base = " ".join(x for x in (head, cta) if x)
        # the group's pause as the estimate counts it: per mark after the tempo fit, none after the script's last
        # sentence
        probe = base + ("?" if k == 0 else ".")
        pause = nar.est_sec([probe], ck.lang, ck.budget.rate, CFG, final=k == len(need) - 1) - nar.syllables(
            probe, ck.lang, CFG) / ck.budget.rate
        sec = sum(s.length for s in cover) - pause - (0.15 if n == 1 else 0.0) - (
            ck.budget.tail if last == ck.slots[-1].number else 0.0)
        if k + 1 < len(need) and need[k + 1] in ck.fixed:  # land early inside the fixed cut's window (max_lead)
            sec -= ck.window[0] / 2
        if k == len(need) - 1:  # the last group gives up the slower-take margin of the whole read, so the
            # groups before it land on their cuts (fixed cuts included) and the total fits at read_spread
            b = ck.budget
            room = (b.video_sec - b.lead_in - b.tail) / (1 + CFG["read_spread"])
            sec = room - nar.est_sec([x["text"] for x in out], ck.lang, b.rate, CFG) - pause
        # nearest syllable before a later anchor, not floor: at the English post-fit rate 5.5 a dropped syllable is
        # 0.18 s and can put the read before a fixed cut just ahead of its window; the last group stays inside the
        # total (floor)
        whole = int if k == len(need) - 1 else round
        fill = max(0, whole(sec * ck.budget.rate) - nar.syllables(base, ck.lang, CFG))
        out.append({"text": (" ".join(["go"] * fill) + " " + base).strip() + ("?" if k == 0 else "."), "slot": n,
                    "tags": []})
    for s, st in zip(out, nar.stages_of(out, ck.slots, CFG), strict=True):  # one tag per sentence
        s["tags"] = [tags[st]]
    return out


def test_narration_is_written_stored_and_edited(client, library, queued, db):  # noqa: F811
    from app.models import Brief, Feedback, Plan
    from app.p4_planning.service import build_plan

    h, _, brief_id, _ = library
    state = {"n": 0, "ck": None}

    def narrate(system, parts, schema):
        return {"sentences": _script_for(state["ck"])}

    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept,
                         "plan_narration": narrate})  # the hook headline only: the scripted read fills each group
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        build_plan(db, plan)
        assert nar.ensure_narration(db, plan) is None  # RQ2: the voiceover is off
        db.get(Brief, brief_id).voiceover = {"lang": "en"}
        db.commit()
        state["ck"] = nar.context(db, plan)[3]
        v = nar.ensure_narration(db, plan)
        call = [c for c in fake.calls if c["task"] == "plan_narration"][-1]
        assert "A SENTENCE STARTS HERE" in call["parts"][-1].text
        assert v["mode"] == "narration" and v["remaining_errors"] == [] and v["sentences"][0]["anchor"]["slot"] == 1
        assert v["sentences"][-1]["text"].endswith("Play now.") and v["budget"]["syllables"] > 0
        assert db.get(Plan, plan_id).plan_meta["voiceover"] == v
        n = len([c for c in fake.calls if c["task"] == "plan_narration"])
        assert nar.ensure_narration(db, plan) == v and len(  # unchanged storyboard: no new call
            [c for c in fake.calls if c["task"] == "plan_narration"]) == n
        # UC12: an edit is checked like the model's script; FEEDBACK on the changed anchor slots
        sents = [{"text": s["text"], "slot_id": (s["anchor"] or {}).get("slot_id"), "tags": []}
                 for s in v["sentences"]]
        bad = client.put(f"/api/plans/{plan_id}/narration", headers=h,
                         json={"sentences": [*sents[:-1], {**sents[-1], "text": "Bye."}]})
        assert bad.status_code == 409 and "call to action" in bad.json()["detail"]
        sents[0] = {**sents[0], "text": sents[0]["text"].replace("go go", "so go", 1)}
        ok = client.put(f"/api/plans/{plan_id}/narration", headers=h, json={"sentences": sents, "reason": "warmer"})
        assert ok.status_code == 200 and ok.json()["source"] == "user"
        fb = db.query(Feedback).filter(Feedback.type == "edit_voiceover").all()
        assert [f.slot_id for f in fb] == [sents[0]["slot_id"]]
        db.expire_all()
        last = db.get(Plan, plan_id).plan_meta["change_log"][-1]
        assert last["action"] == "edit_narration" and last["reason"] == "warmer"  # R6/R8: the editor's reason
        # a storyboard change never hands the editor's script back to the model
        from app.models import Slot

        n = len([c for c in fake.calls if c["task"] == "plan_narration"])
        head = db.get(Slot, sents[0]["slot_id"])
        head.on_screen_text = head.on_screen_text + "!"  # the same words: the script still passes
        db.commit()
        kept = nar.ensure_narration(db, db.get(Plan, plan_id))
        assert kept["source"] == "user" and [x["text"] for x in kept["sentences"]] == [x["text"] for x in sents]
        assert db.get(Plan, plan_id).plan_meta["change_log"][-1]["action"] == "narration_kept"
        head.on_screen_text = "Zebra crossing"  # a headline the script never says: a recommendation since 1.80
        db.commit()  #the editor's script is kept, never stale, never rewritten
        kept = nar.ensure_narration(db, db.get(Plan, plan_id))
        db.expire_all()
        vo = db.get(Plan, plan_id).plan_meta["voiceover"]
        assert vo["source"] == "user" and not vo.get("stale") and vo["text"] == ok.json()["text"]
        assert kept["source"] == "user" and any("Zebra crossing" in a for a in vo["advisories"])
        assert len([c for c in fake.calls if c["task"] == "plan_narration"]) == n
        # asked to write it again, the model's script with errors is stored for the editor but never voiced
        state["ck"] = nar.context(db, db.get(Plan, plan_id))[3]
        fake.responders["plan_narration"] = lambda system, parts, schema: {"sentences": [
            {**x, "text": "Bye [now]."} if i == 0 else x for i, x in enumerate(_script_for(state["ck"]))]}  # critical
        r = client.post(f"/api/plans/{plan_id}/narration", headers=h)
        assert r.status_code == 409 and "not voiced" in r.json()["detail"]
        db.expire_all()
        vo = db.get(Plan, plan_id).plan_meta["voiceover"]
        assert vo["source"] == "model" and vo["remaining_errors"] and nar.unusable_errors(vo)
    finally:
        registry.set_override(None)


def test_delivery_arc_from_audios_catalogue():
    """One delivery tag per sentence from the closed voiceover_delivery catalogue, fitting the sentence's arc stage,
    so the read is not monotone; the last sentence is the call to action."""
    assert "tags" not in CFG and CFG["delivery"]["tags_per_sentence"] == 1
    assert nar.stages_of(GOOD, _slots(), CFG) == ["hook", "feature", "feature", "cta"]
    ck = _ck()
    cat = nar.tag_catalogue(ck)
    assert set(cat) == set(load_settings("audio").get("voiceover_delivery")["tags"])
    none = [dict(s, tags=[]) for s in GOOD]
    assert any("sentence 2 (feature): give exactly 1 delivery tag" in e for e in nar.validate({"sentences": none}, ck))
    wrong = [dict(GOOD[0], tags=["excited"]), *GOOD[1:]]  # excited is a payoff / CTA tag, not a hook tag
    assert any("does not fit the hook" in e for e in nar.validate({"sentences": wrong}, ck))
    two = [dict(GOOD[0], tags=["curious", "playful"]), *GOOD[1:]]
    assert any("exactly 1" in e for e in nar.validate({"sentences": two}, ck))
    pause = [dict(GOOD[0], tags=["short pause"]), *GOOD[1:]]
    assert any("not in the catalogue" in e for e in nar.validate({"sentences": pause}, ck))
    ck.require_tags = False  # UC12: a user edit may leave the tag out, never use one outside the catalogue
    assert nar.validate({"sentences": none}, ck) == []
    prompt = "\n".join(nar.delivery_prompt(_ck()))
    assert "hook: curious" in prompt and "No pause tags" in prompt


def test_emphasis_limits_and_spoken_rhythm():
    ck = _ck()
    caps = [dict(GOOD[0], text="Navigasyonu açınca telefonu NEREYE KOYUYORSUN?"), *GOOD[1:]]
    assert any("at most 1 word in capitals" in e for e in nar.validate({"sentences": caps}, ck))
    brand = [dict(GOOD[0], text="VEXORA ile telefonu NEREYE koyuyorsun?"), *GOOD[1:]]  # the brand is no emphasis
    assert not [e for e in nar.validate({"sentences": brand}, ck) if "capitals" in e]
    dots = [dict(GOOD[0], text="Navigasyonu açınca... telefonu… nereye koyuyorsun?"), *GOOD[1:]]
    assert any("ellipsis" in e for e in nar.validate({"sentences": dots}, ck))
    rc = CFG["rhythm"]
    plain = ["Bu bir deneme cümlesi.", "Bu da başka uzun bir cümle."]
    assert nar.rhythm_errors(plain, rc, "curiosity")[0].startswith("ask")
    assert nar.rhythm_errors(plain, rc, "problem") == []  # a problem hook states its line
    assert nar.rhythm_errors(plain, rc, None) == []
    flat = ["Bandı hemen panele bastır?", "Telefonu kolayca yerine koy.", "Yolda hiç sallanmadan durur.", "Al."]
    assert any("mix short and long" in e for e in nar.rhythm_errors(flat, rc))
    assert nar.rhythm_errors([s["text"] for s in GOOD], rc) == []


def test_say_it_only_if_you_can_show_it():
    """A sentence naming a verified fact is spoken at least min_share over clips whose features_visible list it.
    The end card shows none, an unobserved clip does not count, and entries without a matching PROJECT.fact do not
    apply."""
    rule = dict(load_settings("selection").get("say_show"))
    install = "Yapışkan tabanıyla gösterge paneline kurulur."
    facts = [install, "Kompakt tasarımı araçta az yer kaplar.", "Kapıda ödeme seçeneği var."]
    ck = _ck()
    ck.say_show = {**rule, "facts_resolved": nar.say_show_facts(rule, facts)}
    assert [f[0] for f in ck.say_show["facts_resolved"]] == ["compact", "install"]  # no rotate / park fact here
    ck.shows = {1: [], 2: [install], 3: [install], 4: []}
    rows = nar.say_show_rows(nar.groups_of(GOOD), [s["text"] for s in GOOD], ck)
    assert [(r["sentence"], r["id"], r["pass"]) for r in rows] == [(1, "install", True), (3, "install", False)]
    assert rows[1]["showing_slots"] == [2, 3] and rows[1]["shown_sec"] == 0.0
    errs = nar.validate({"sentences": GOOD}, ck)
    assert any("sentence 4 says 'kurma' (install)" in e and "say it only if you can show it" in e for e in errs)
    ck.shows[4] = None  # the clip_state pass did not observe the closing clip
    (r,) = [r for r in nar.say_show_rows(nar.groups_of(GOOD), [s["text"] for s in GOOD], ck) if r["sentence"] == 3]
    assert r["unobserved_slots"] == [4] and not r["pass"]
    ck.say_show = {**rule, "level": "warning", "facts_resolved": ck.say_show["facts_resolved"]}
    assert not [e for e in nar.validate({"sentences": GOOD}, ck) if "show it" in e]  # a warning is only recorded


def test_a_script_of_standalone_statements_is_flagged_and_connected_speech_passes():
    """A script must not sound like separate fragments: no more than max_unlinked sentences in a row without a
    connector or back-reference (the opening and the call to action aside), and no '<brand>: ...' label line."""
    fc = CFG["flow"]
    flat = ["Bu tutucuda numaran yazıyor.", "Harita göz hizana yakın durur.", "Tam tur döner, ekranı çevir.",
            "Kollar telefonu kavrar.", "Hemen sipariş ver."]
    (e,) = nar.flow_errors(flat, fc, "tr")
    assert e.startswith("sentences 2–4 each stand alone")
    joined = [flat[0], "Yola çıkınca da harita göz hizana yakın durur.", flat[2], "Kollar da telefonu kavrar.",
              flat[4]]
    assert nar.flow_errors(joined, fc, "tr", [], ["Kavrama kolları telefonu sabit tutar."]) == []  # 'kollar': a part
    label = [flat[0], "Vexora telefon tutucu: park edince numaran görünür.", "Kurması da kolay: bandı sök.", flat[4]]
    (e,) = nar.flow_errors(label, fc, "tr", ["Vexora"])
    assert e.startswith("sentence 2: 'Vexora telefon tutucu: ...' reads as a label")
    assert nar.flow_errors(flat, {**fc, "enabled": False}, "tr") == []


def test_the_additive_da_needs_something_to_add_to_and_is_not_repeated():
    """'X da' only after a clause end, a back-reference, or a word the sentence before or a product fact names
    (a forced 'harita da' sounds wrong); at most one 'da/de' in two sentences in a row."""
    fc = CFG["flow"]
    facts = ["Kavrama kolları telefonu sabit tutmaya yardımcı olur."]
    forced = ["Telefonu panele koy.", "Vexora tutucuyla harita da göz hizana yakın durur.", "Hemen sipariş ver."]
    (e,) = nar.flow_errors(forced, fc, "tr", [], facts)
    assert "'harita da' means 'harita too'" in e
    good = ["Telefonu panele koy.", "Tabanı tam tur döner.", "Kollar da telefonu kavrar.", "Kurması kolay.",
            "Park edince de numaran görünür.", "Hemen sipariş ver."]
    assert nar.flow_errors(good, fc, "tr", [], facts) == []  # a product part, a clause end
    twice = [good[0], good[1], good[2], "Kurması da kolay.", good[4], good[5]]
    errs = nar.flow_errors(twice, fc, "tr", [], facts)
    assert [e[:14] for e in errs] == ["sentences 3–4 ", "sentences 4–5 "]
    # a suffix after an apostrophe is a case ending, not the clitic (a web address + "'da" in a CTA)
    cta = [good[0], good[1], "Kapıda ödeme var, vexora.co'da incele."]
    assert nar.flow_errors(cta, fc, "tr", [], facts) == []
    assert nar.flow_errors([good[0], "Kollar da telefonu kavrar.", "İstanbul’da da var."], fc, "tr", [], facts)[0] \
        .startswith("sentences 2–3 both lean on 'da/de'")


def test_the_pace_floor_and_target_follow_the_narration_language():
    # English has limits of its own; Turkish and languages without an entry use the shared ones
    from app.core.rules import load_settings

    audio = load_settings("audio")
    tf = audio.get("voiceover_delivery")["tempo_fit"]
    assert nar.pace_limits("tr") == (5.5, float(tf["target_syllables_per_sec"]))
    # the English estimate runs after the tempo fit, so it meets the window min as it is
    # the English N-2 floor is 4.60, below the tempo-fit target
    assert nar.pace_limits("en") == (4.6, float(tf["by_lang"]["en"]["target_syllables_per_sec"])) == (4.6, 5.05)
    assert nar.pace_limits("en-US") == nar.pace_limits("en")
    assert nar.pace_limits("de") == nar.pace_limits("tr")  # no entry of its own: the shared limits
    assert audio.get("voiceover_language")["syllables_per_second"]["en"] == 5.0  # the rate as read
    assert nar.rate_of("en", load_settings("selection").get("narration"))[0] == 5.0


def test_the_english_estimate_counts_measured_pauses_per_mark_after_the_fit():
    # a flat 0.25 s pause per sentence predicted English reads about 14 % too fast; measured pauses per mark fix that
    from app.core.rules import load_settings

    # Turkish pauses are measured per mark too, after its own tempo fit
    tm, tfit = nar.pause_model("tr")
    assert tm == load_settings("audio").get("voiceover_language")["pauses_per_mark"]["tr"] and tfit == 1.05
    tr = ["Kutudan çıkar, kapına gelir.", "Kapıda ödeme."]
    syl_tr = sum(nar.syllables(x, "tr", CFG) for x in tr)
    inner, end = tm[","] / tfit, tm["sentence_end"] / tfit  # the comma; each sentence's final '.'
    assert nar.est_sec(tr, "tr", 6.25, CFG) == pytest.approx(syl_tr / 6.25 + inner + 2 * end)
    assert nar.est_sec(tr, "tr", 6.25, CFG, final=True) == pytest.approx(syl_tr / 6.25 + inner + end)
    (spoken, pause) = nar.sentence_times(tr[0], "tr", 6.25, CFG)
    assert spoken == pytest.approx(nar.syllables(tr[0], "tr", CFG) / 6.25 + inner) and pause == pytest.approx(end)
    marks, fit = nar.pause_model("en")
    assert marks == load_settings("audio").get("voiceover_language")["pauses_per_mark"]["en"] and fit == 1.08
    rate = 5.0 * fit  # context: the as-read rate x the tempo fit
    en = ["One more hex, are you in?", "Play it on Steam."]
    syl = sum(nar.syllables(x, "en", CFG) for x in en)
    se = marks["sentence_end"]  # measured on a control voice
    assert se == pytest.approx(0.306)
    # the comma and the question mark (it ends sentence 1: no sentence_end as well); the final '.' is no pause
    assert nar.est_sec(en, "en", rate, CFG, final=True) == pytest.approx(syl / rate + (0.15 + 0.28) / 1.08)
    assert nar.est_sec(en, "en", rate, CFG) == pytest.approx(syl / rate + (0.15 + 0.28 + se) / 1.08)
    assert nar.mark_pauses("Visit vexora.co today.", marks) == pytest.approx(se)  # the inner dot is no pause
    assert nar.mark_pauses("Wait... it reads: go.", marks) == pytest.approx(se + 0.26 + se)  # ellipsis = one stop
    assert nar.mark_pauses("Build it, then go.", marks, end=False) == pytest.approx(0.15)
    d, gap = nar.sentence_times(en[0], "en", rate, CFG)
    # the comma stays inside the sentence; its closing question mark is the pause after it
    assert d == pytest.approx(nar.syllables(en[0], "en", CFG) / rate + 0.15 / 1.08)
    assert gap == pytest.approx(0.28 / 1.08)


def test_a_logged_override_counts_a_clip_as_showing_the_fact():
    """Entries in plan_meta.say_show_overrides [{clip_id, fact_id, reason}] count that clip as showing the fact for
    this plan and are named in the row."""
    rule = dict(load_settings("selection").get("say_show"))
    install = "Yapışkan tabanıyla gösterge paneline kurulur."
    ck = _ck()
    ck.say_show = {**rule, "facts_resolved": nar.say_show_facts(rule, [install])}
    ck.shows = {1: [], 2: [install], 3: [install], 4: [install]}
    ck.overrides = {(4, install): "film peel of the adhesive base, an install step"}
    (_, r) = nar.say_show_rows(nar.groups_of(GOOD), [s["text"] for s in GOOD], ck)
    assert r["overrides"] == {"4": "film peel of the adhesive base, an install step"}


def test_say_show_measures_the_clause_that_names_the_fact():
    """With clause_marks, 'Hep göz hizanda; kargo ücretsiz, ...' is measured on 'Hep göz hizanda;', not on the offer
    clause the end card shows."""
    rule = dict(load_settings("selection").get("say_show"))
    assert rule["clause_marks"] == [";", ":"]
    eye = next(p for fid, _, p in nar.say_show_facts(rule, ["Navigasyon göz hizasında kalır."]) if fid == "eye_level")
    a, b, text = nar.clause_span("Hep göz hizanda; kargo ücretsiz, kapıda ödeme, hemen sipariş ver.", eye,
                                 rule["clause_marks"], "tr", CFG)
    assert a == 0.0 and 0.2 < b < 0.35 and text == "Hep göz hizanda;"
    install = next(p for fid, _, p in nar.say_show_facts(rule, ["Yapışkan tabanıyla gösterge paneline kurulur."])
                   if fid == "install")
    assert nar.clause_span("Kurması kolay: bandı sök, bastır.", install, rule["clause_marks"], "tr", CFG)[:2] == (
        0.0, 1.0)  # both clauses name it: the whole sentence
    assert nar.clause_span("Çok kolay: bandı sök, bastır.", install, rule["clause_marks"], "tr", CFG)[2] == (
        "bandı sök, bastır.")


def test_rewrite_for_listener_feeds_the_verdict_and_never_touches_an_editor_script(client, library, queued,  # noqa: F811
                                                                                   db):  # noqa: F811
    """Manager decision: audio's job calls rewrite_for_listener once
    after an N-11 narration_flow rejection."""
    import pytest

    from app.models import Brief, Plan
    from app.p4_planning.service import build_plan

    h, _, brief_id, _ = library
    state = {"ck": None}
    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept,
                         "plan_narration": lambda system, parts, schema: {"sentences": _script_for(state["ck"])}})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        build_plan(db, plan)
        db.get(Brief, brief_id).voiceover = {"lang": "en"}
        db.commit()
        state["ck"] = nar.context(db, plan)[3]
        v = nar.ensure_narration(db, plan)
        assert "rewrite" not in v
        from app.p4_planning.service import headline_min_sec, plan_slots  # audio 1.98 imports it

        mins = headline_min_sec(db, plan)
        texts = {s.slot_id: s.on_screen_text for _, s in plan_slots(db, plan)}
        assert mins and set(mins) == {k for k, t in texts.items() if t} and all(m > 0 for m in mins.values())
        verdict = "a listener heard the read as separate fragments (N-11 narration_flow, 9 of 9 votes)"
        with pytest.raises(ValueError):
            nar.rewrite_for_listener(db, plan, "  ")
        v2 = nar.rewrite_for_listener(db, plan, verdict)
        call = [c for c in fake.calls if c["task"] == "plan_narration"][-1]
        assert verdict in call["parts"][-1].text and "one spoken thought" in call["parts"][-1].text
        assert v2["source"] == "model" and v2["remaining_errors"] == []
        assert v2["rewrite"]["trigger"] == "N-11 narration_flow" and v2["rewrite"]["feedback"] == verdict
        db.expire_all()
        meta = db.get(Plan, plan_id).plan_meta
        assert meta["voiceover"]["rewrite"]["feedback"] == verdict
        assert any(e["action"] == "narration_listener_rewrite" and e["reason"] == verdict for e in meta["change_log"])
        sents = [{"text": s["text"], "slot_id": (s["anchor"] or {}).get("slot_id"), "tags": []}
                 for s in v2["sentences"]]
        ok = client.put(f"/api/plans/{plan_id}/narration", headers=h, json={"sentences": sents, "reason": "mine"})
        assert ok.status_code == 200 and ok.json()["source"] == "user"
        n = len([c for c in fake.calls if c["task"] == "plan_narration"])
        db.expire_all()  # the edit came through the API's session
        with pytest.raises(nar.NarrationUnusable, match="never rewritten"):
            nar.rewrite_for_listener(db, db.get(Plan, plan_id), verdict)
        assert len([c for c in fake.calls if c["task"] == "plan_narration"]) == n
        db.expire_all()
        assert db.get(Plan, plan_id).plan_meta["voiceover"]["source"] == "user"
    finally:
        registry.set_override(None)


def test_every_narration_write_stamps_the_settings_it_read_and_a_restamp_is_free(client, library, queued,  # noqa: F811
                                                                                db, monkeypatch):  # noqa: F811
    """PQ-14 narration_settings (evaluation cbafae6, render 2026-12-18): plan_meta.voiceover.settings_versions is
    written by the one write point (_record) on the model write, the editor's edit and the listener rewrite; spread
    writers keep it; restamp_narration re-runs the checks with no model call. Every settings file the writes load
    is in NARRATION_SETTINGS (traced through app.core.rules.read_document with a cold settings cache)."""
    from app.core import rules as core_rules
    from app.models import Brief, Plan
    from app.p4_planning.service import build_plan

    h, _, brief_id, _ = library
    state = {"ck": None}
    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept,
                         "plan_narration": lambda system, parts, schema: {"sentences": _script_for(state["ck"])}})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        build_plan(db, plan)
        db.get(Brief, brief_id).voiceover = {"lang": "en"}
        db.commit()
        state["ck"] = nar.context(db, plan)[3]
        read, real = set(), core_rules.read_document

        def tracing(name):
            read.add(name)
            return real(name)

        monkeypatch.setattr(core_rules, "read_document", tracing)
        core_rules.load_settings.cache_clear()
        v = nar.ensure_narration(db, plan)
        want = nar.narration_settings_versions()
        assert v["settings_versions"] == want and set(want) <= set(nar.NARRATION_SETTINGS)
        v2 = nar.rewrite_for_listener(db, plan, "a listener heard separate fragments (N-11)")
        assert v2["settings_versions"] == want
        core_rules.load_settings.cache_clear()
        nar.restamp_narration(db, plan_id, None, "PQ-14 stamp test")
        assert read <= set(nar.NARRATION_SETTINGS), sorted(read - set(nar.NARRATION_SETTINGS))
        monkeypatch.setattr(core_rules, "read_document", real)
        core_rules.load_settings.cache_clear()
        db.expire_all()
        plan = db.get(Plan, plan_id)
        meta = dict(plan.plan_meta)  # a spread writer (post_take, the stale mark, audio) keeps the stamp
        meta["voiceover"] = {**meta["voiceover"], "storyboard": "moved"}
        assert meta["voiceover"]["settings_versions"] == want
        old = {**plan.plan_meta, "voiceover": {k: x for k, x in plan.plan_meta["voiceover"].items()
                                               if k != "settings_versions"}}
        plan.plan_meta = old  # a plan narrated before the stamp
        db.commit()
        n = len([c for c in fake.calls if c["task"] == "plan_narration"])
        before = dict(db.get(Plan, plan_id).plan_meta["voiceover"])
        r = nar.restamp_narration(db, plan_id)
        assert r["restamped"] and r["current"] and r["settings_versions"] == want, r
        assert len([c for c in fake.calls if c["task"] == "plan_narration"]) == n  # no model call
        db.expire_all()
        after = db.get(Plan, plan_id).plan_meta["voiceover"]
        assert after["source"] == "model" and before["source"] == "model"
        changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
        assert changed <= {"settings_versions", "advisories"} and "settings_versions" in changed, changed
        assert all(after[k] == before[k] for k in ("text", "sentences", "storyboard", "rounds", "round_chosen",
                                                   "remaining_errors", "rewrite") if k in before)
        log = db.get(Plan, plan_id).plan_meta["change_log"][-1]
        assert log["action"] == "narration_restamp" and log["from"] is None and log["to"] == want
        again = nar.restamp_narration(db, plan_id)
        assert not again["restamped"] and again["current"]
        assert nar.restamp_narration(db, 10**9)["restamped"] is False
        plan = db.get(Plan, plan_id)  # a script that fails at the current settings: nothing written, rebuild
        plan.plan_meta = old
        db.commit()
        monkeypatch.setattr(nar, "findings", lambda ans, ck: nar.Findings(["sentence 1: too slow (N-2)"], [], 0, []))
        no = nar.restamp_narration(db, plan_id)
        assert not no["restamped"] and not no["current"] and "rebuild" in no["why"] and "N-2" in no["why"]
        db.expire_all()
        assert "settings_versions" not in db.get(Plan, plan_id).plan_meta["voiceover"]
    finally:
        registry.set_override(None)
