"""selection 1.80 issue_levels: only critical rules block; craft rules are advisory_retry
(sent back to the model in a build's correction rounds, never blocking approval); the narration writer splits its
findings into critical and advisory, keeps the best round and lets the voice's tempo absorb a small overflow
(audio 1.96 read_model.overflow_allowance_sec)."""
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning import narration as nar
from app.p4_planning import rules
from app.p4_planning.rules import Issue
from app.p4_planning.selection import correction_message
from tests.test_narration import GOOD, _ck, _slots

SEL = load_settings("selection")
CRITICAL = {("rule_2_bounds", "level"), ("plan_checks", "level"), ("excluded_spans", "level"),
            ("render_mirror", "recording_artifact.level")}


def _levels(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(x, str) and (k in ("level", "default", "no") or k.endswith("_level")):
                yield path + k, x
            else:
                yield from _levels(x, path + k + ".")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _levels(x, f"{path}[{i}].")


def test_the_level_vocabulary_lives_in_settings():
    il = SEL.get("issue_levels")
    assert il["blocking"] == ["error"] and il["retried"] == ["error", "advisory_retry"]
    assert il["labels"]["advisory_retry"] == "öneri" and "user decision 2026-12-18" in SEL.source("issue_levels")
    assert rules.blocks("error") and not rules.blocks("advisory_retry") and not rules.blocks("warning")
    assert rules.retried("advisory_retry") and rules.retried("error") and not rules.retried("warning")
    assert il["advisory"] == ["advisory_retry", "warning"] and rules.advises("advisory_retry")
    assert not rules.advises("error") and not rules.advises("info")


def test_only_the_critical_rules_stay_errors():
    errs = {(k, p) for k in SEL.items for p, lvl in _levels(SEL.get(k)) if lvl == "error"}
    assert errs == CRITICAL
    assert SEL.get("plan_checks")["clip_twice_level"] == "advisory_retry"
    assert SEL.get("n13_comprehension")["level"] == "warning"  # no correction round: it forced the copy
    rm = SEL.get("render_mirror")
    assert rm["content_free"]["level"] == rm["say_show"]["level"] == "warning"  # render N-13: a recommendation
    for k, p in (("hook_angles", "level"), ("text_reading_time", "level"), ("activity_stretch", "level"),
                 ("say_show", "level"), ("headline_subject", "levels.no")):
        assert dict(_levels(SEL.get(k)))[p] == "advisory_retry", k


def test_advisory_retry_goes_back_to_the_model_but_never_blocks():
    issues = [Issue("text_reading_time", "advisory_retry", [4], "slot 5 too short", "s", "r"),
              Issue("check_total", "error", [0], "total off", "s", "r"),
              Issue("n13_category_by", "warning", [0], "category late", "s", "r")]
    assert [i.rule for i in rules.errors(issues)] == ["check_total"]
    assert [i.rule for i in rules.retry_issues(issues)] == ["text_reading_time", "check_total"]
    msg = correction_message([], issues)
    assert "text_reading_time: slot 5 too short" in msg and "check_total" in msg and "n13_category_by" not in msg


def test_the_clip_used_twice_is_still_kept_out_of_the_candidate_pairs():
    """pair_conflicts filters retried rules, so an advisory_retry rule still shapes the candidates."""
    a, b = (rules.PlannedSlot(index=i, sequence_index=i, role="feature", clip_id=7, shot_id=i + 1, clip_start=0.0,
                              clip_end=6.0, in_point=0.0, out_point=2.0, min_sec=1.0, max_sec=6.0, role_score=4.0,
                              tags={}, valence=None, dominant_emotion=None) for i in (0, 2))
    assert "check_clip_twice" in rules.pair_conflicts(a, b)


def _fixed_ck(cut):
    slots = _slots()
    slots[3] = nar.SlotLine(4, 14, "closing", cut, 3.4, 3.0, 3.8, "phone on the mount", None, end_card=1.8)
    ck = _ck(slots)
    ck.fixed, ck.window = [4], (0.3, 0.6)
    return ck


def test_a_late_fixed_cut_inside_the_tempo_allowance_is_advisory(monkeypatch):
    texts = [x["text"] for x in GOOD]
    slow = 0.15 + nar.est_sec(texts[:3], "tr", 6.0, nar.cfg_of()) * 1.04
    ck = _fixed_ck(round(slow - 0.75, 2))  # 0.15 s past the window at a 4% slower take
    monkeypatch.setattr(nar, "allowance_sec", lambda ck, read: 0.3)
    f = nar.fixed_cut_findings(nar.groups_of(GOOD), texts, ck)
    assert f.critical == [] and len(f.advisory) == 1 and "tempo allowance" in f.advisory[0] and f.gap == 0.0
    monkeypatch.setattr(nar, "allowance_sec", lambda ck, read: 0.0)
    f = nar.fixed_cut_findings(nar.groups_of(GOOD), texts, ck)
    assert len(f.critical) == 1 and "past its window" in f.critical[0] and f.gap > 0


def test_an_early_fixed_cut_is_advisory():
    texts = [x["text"] for x in GOOD]
    at = 0.15 + nar.est_sec(texts[:3], "tr", 6.0, nar.cfg_of())
    f = nar.fixed_cut_findings(nar.groups_of(GOOD), texts, _fixed_ck(round(at + 1.0, 2)))
    assert f.critical == [] and len(f.advisory) == 1 and "before its window" in f.advisory[0]


def test_the_allowance_comes_from_audio():
    from app.p4_planning.audio.read_model import overflow_allowance_sec

    ck = _ck()
    assert nar.allowance_sec(ck, 8.5) == overflow_allowance_sec("tr", 8.5, ck.budget.rate) > 0


def test_style_findings_are_advisory_and_structure_is_critical():
    caps = [*GOOD[:2], {**GOOD[2], "text": "YERİNDE DURUYOR."}, GOOD[3]]  # emphasis: advisory
    f = nar.findings({"sentences": caps}, _ck())
    assert f.critical == [] and any("capitals" in e for e in f.advisory)
    no_cta = [*GOOD[:3], {**GOOD[3], "text": "Üstelik kurması kolay."}]
    f = nar.findings({"sentences": no_cta}, _ck())
    assert any("call to action" in e for e in f.critical)
    ans = {"sentences": no_cta}
    assert nar.validate(ans, _ck()) == f.all and nar.critical(ans, _ck()) == f.critical


def test_the_writer_keeps_the_best_round_not_the_last():
    no_cta = [*GOOD[:3], {**GOOD[3], "text": "Üstelik kurması kolay."}]
    caps = [*GOOD[:2], {**GOOD[2], "text": "YERİNDE DURUYOR."}, GOOD[3]]
    answers = iter([{"sentences": caps}, {"sentences": no_cta}, {"sentences": no_cta}])
    fake = FakeProvider({"plan_narration": lambda *a: next(answers)})
    res = nar.write(fake, "system", "prompt", _ck(), 2, 1000)
    assert res.round_chosen == 0 and res.errors == [] and res.rounds == 2  # round 0: advisory only; 1, 2: no CTA
    assert any("capitals" in e for e in res.advisories) and res.answer["sentences"] == caps
    assert "capitals" in fake.calls[1]["history"][-1][1]  # the advisory still went back to the writer


def test_the_n13_mirrors_follow_renders_advisory_checks():
    """render qa 1.36 (7f2c70d): advisory_checks() lists N-13; the planning mirrors of its code parts never block."""
    from app.p5_render.qa import advisory_checks

    rm = SEL.get("render_mirror")
    if "N-13" in advisory_checks():
        assert not rules.blocks(rm["content_free"]["level"]) and not rules.blocks(rm["say_show"]["level"])


def test_the_plan_list_counts_advisory_retry_as_a_recommendation():
    from types import SimpleNamespace

    from app.api.planning_routes import _plan_summary

    meta = {"issues": [{"level": "error"}, {"level": "advisory_retry"}, {"level": "warning"}, {"level": "info"}]}
    p = SimpleNamespace(plan_id=1, brief_id=1, parent_plan_id=None, channel="x", content_type="video", total_sec=15.0,
                        status="draft", approved_at=None, created_at=None, plan_meta=meta, variation_axis=None)
    s = _plan_summary(p)
    assert (s["errors"], s["warnings"]) == (1, 2)


def test_a_claim_goes_back_from_the_first_round_even_with_other_critical_findings():
    """Plan 180: round 0 had a timing error and an unverified claim; the claim check ran only on
    error-free rounds, so the claim was never sent back. It is now asked every round with a valid schema."""
    no_cta = [*GOOD[:3], {**GOOD[3], "text": "Üstelik kurması kolay."}]
    answers = iter([{"sentences": no_cta}, {"sentences": GOOD}])
    fake = FakeProvider({"plan_narration": lambda *a: next(answers)})
    asked = []

    def claims(sents):
        asked.append([s["text"] for s in sents])
        return ["sentence 3: 'yerinde duruyor' claims more than the verified facts state"] if len(asked) == 1 else []

    res = nar.write(fake, "system", "prompt", _ck(), 2, 1000, claims=claims)
    assert len(asked) == 2 and asked[0][3] == "Üstelik kurması kolay."  # asked although round 0 had no CTA
    feedback = fake.calls[1]["history"][-1][1]
    assert "yerinde duruyor" in feedback and "call to action" in feedback
    assert res.errors == [] and res.round_chosen == 1


def test_the_writer_names_only_actions_the_slots_or_facts_state():
    """audio_plan_voiceover 3.6: no move or feature from the model's own idea of the product."""
    from app.core.rules import load_instruction

    ins = load_instruction(nar.INSTRUCTION)
    low = " ".join(ins.text.split())
    assert tuple(map(int, ins.version.split("."))) >= (3, 6)
    assert "Name only actions the slot lines or the facts state" in low and "your own idea of the product" in low


# plan 181: three sentences of about six words and a 'da/de' with nothing to add to; every take of it
# failed the N-11 listen (9/9 separate_fragments)
T181 = ["Vexora tutucuyu sallarsan ne olur?", "Filmi soy.", "Sonra başı çevir, açıyı sen seç.",
        "Sallama testinde telefonu sabit tutmaya YARDIM eder.", "Kargo ücretsiz, kapıda ödeme de var!",
        "Navigasyonu göz hizasına yakın tut.", "Hemen sipariş ver"]


def test_181_shape_gives_listen_findings_that_never_block():
    lf = nar.listen_findings(T181, _ck())
    assert any("sound like a list" in x for x in lf) and any("'ödeme de'" in x for x in lf)
    assert nar.listen_findings([g["text"] for g in GOOD], _ck()) == []
    f = nar.findings({"sentences": [{**GOOD[0], "text": t} for t in T181]}, _ck())
    assert set(lf) <= set(f.advisory) and f.listen == [x for x in f.advisory if x in lf]


def test_best_round_ranks_listen_findings_before_other_advisories():
    """A round with one listen finding loses to a round with more advisories but none that predict the listen;
    the listen findings lead the feedback right after the critical ones."""
    fl = nar.Findings([], ["sentences 3–5 all have about 6 words: mix short and long"], 0.0,
                      ["sentences 3–5 all have about 6 words: mix short and long"])
    fa = nar.Findings([], ["sentence 1: tag 'x' does not fit", "sentence 2: at most 1 word in capitals",
                           "sentence 3: at most 1 ellipsis beat"], 0.0, [])
    seq = iter([fl, fa, fl])
    answers = iter([{"sentences": GOOD}, {"sentences": GOOD[::-1]}, {"sentences": GOOD}])
    fake = FakeProvider({"plan_narration": lambda *a: next(answers)})
    orig = nar.findings
    nar.findings = lambda data, ck: next(seq)
    try:
        res = nar.write(fake, "system", "prompt", _ck(), 2, 1000)
    finally:
        nar.findings = orig
    assert res.round_chosen == 1 and res.errors == []
    assert fake.calls[1]["history"][-1][1].splitlines()[1].startswith("- sentences 3–5")


def test_listen_feedback_names_the_sentences_to_change():
    """Manager decision: plan 181's model ignored 'mix short and long' for two rounds; the feedback names
    the sentences and what to do with them."""
    lf = nar.listen_findings(T181, _ck())
    rhythm = next(x for x in lf if "sound like a list" in x)
    assert "join sentences 3 and 4 into one sentence with a connector" in rhythm
    assert "make sentence 4 at least" in rhythm
    alone = nar.flow_errors(["Hook?", "Filmi soy.", "Başı çevir.", "Telefon sabit.", "Hemen sipariş ver"],
                            _ck().cfg["flow"], "tr")
    assert "start sentence 3 with a connector ('ve', 'çünkü', 'böylece') that carries on from sentence 2" in alone[0]
    assert "join sentences 3 and 4 with a comma and a connector" in alone[0]


def test_density_feedback_names_the_shortest_pairs_to_join():
    from app.p4_planning.set_variety import join_hint

    texts = ["Want to know how?", "Pick a card.", "Reshape the map.", "Walk the hexes onto new ground today.",
             "Wolves hunt you.", "Try the demo on Steam."]
    assert join_hint(texts, 2) == (": join sentences 2 and 3, and sentences 4 and 5 (end the first without a stop "
                                   "and carry on with a connector)")
    assert join_hint(texts, 0) == "" and join_hint(["One.", "Two"], 1) == ""


# the two scripts of plan 181 the N-11 listener rejected 9/9 as separate_fragments: the first build's
# chosen round and the rewrite (both without planning errors at the time)
S181_1 = ["Vexora tutucuyu sallarsan ne olur?", "Filmi soy.", "Sonra başı çevir, açıyı tam istediğin gibi seç.",
          "Sallama testinde telefonu sabit tutmaya YARDIM eder.", "Kargo ücretsiz, kapıda ödeme de var!",
          "Şimdi sıra sende, tutucun kapına gelsin.", "Hemen sipariş ver"]
S181_2 = ["Vexora'da telefonu sallarsan ne olur?", "Önce filmi soy, sonra üst kısmı istediğin açıya çevir.",
          "Sallama testinde kollar kavrar.", "Kargo ücretsiz, kapıda ödeme de var!",
          "Navigasyonu da göz hizasına yakın bir açıda gör.", "Hemen sipariş ver."]


def _ck181():
    from tests.test_story_continuity import FACTS

    ck = _ck()
    ck.offers = nar.offers_of(FACTS, "tr")
    return ck


def test_both_181_scripts_get_concrete_listen_feedback():
    """selection 1.81: sentence stops joined by number with Turkish connectors (tr
    density enforced at narration), the offer next to the call to action, short reads filled with connectors."""
    ck = _ck181()
    for texts, offer_at, first in ((S181_1, 5, 6), (S181_2, 4, 5)):
        lf = nar.listen_findings(texts, ck)
        stops = next(x for x in lf if "sentence stops" in x)
        assert ": join sentences " in stops and "connector ('ve', 'çünkü', 'böylece')" in stops
        order = next(x for x in lf if "between the product's moments" in x)
        assert order.startswith(f"sentence {offer_at} says the offer '")  # 'Kargo ücretsiz, kapıda ödeme de var!'
        assert f"say it in sentence {first} or later, next to the call to action" in order
    moved = [S181_2[0], S181_2[1], S181_2[2], S181_2[4], S181_2[3], S181_2[5]]
    assert not [x for x in nar.listen_findings(moved, ck) if "between the product's moments" in x]
    assert "join the sentences before it with connectors ('ve', 'çünkü', 'böylece')" in nar.fill_hint(ck)


def _early_ck(after_sec: float, fixed: bool):
    """Slot 4 (the last slot) starts ``after_sec`` after the read reaches it (window_override's shape)."""
    from tests.test_window_override import CFG, TEXTS, _late_ck

    ck = _late_ck()
    cut = round(0.15 + nar.est_sec(TEXTS[:3], "tr", ck.budget.rate, CFG) + after_sec, 2)
    s = ck.slots[3]
    ck.slots[3] = nar.SlotLine(s.number, s.slot_id, s.role, cut, s.length, s.min_sec, s.max_sec, s.text, s.beat,
                               end_card=s.end_card)
    ck.fixed = [4] if fixed else []
    return ck, TEXTS


def test_an_early_landing_beyond_the_takes_reach_is_a_listen_finding():
    """Manager decision: beyond what
    the landing's pauses and stretch reach the miss ranks with the listen findings; within it, advisory as before."""
    from app.p4_planning.audio import read_model as rm
    from tests.test_window_override import TEXTS

    ck0, _ = _early_ck(0.0, True)
    reach = nar.landing_reach(ck0, TEXTS, nar.groups_of(GOOD), 4)
    part = TEXTS[[i for n, i in nar.groups_of(GOOD) if n < 4][-1][0]:3]  # the stretch since the previous anchor
    pre = TEXTS[:3]
    assert reach == rm.early_absorb_sec("tr", part, nar.est_sec(part, "tr", ck0.budget.rate, ck0.cfg),
                                        nar.est_sec(pre, "tr", ck0.budget.rate, ck0.cfg),
                                        sum(nar.syllables(t, "tr", ck0.cfg) for t in pre)) and reach >= 0.1
    for fixed in (True, False):
        ck, texts = _early_ck(0.3 + 2.5, fixed)  # 2.5 s before the window: beyond reach
        f = nar.fixed_cut_findings(nar.groups_of(GOOD), texts, ck)
        four = [x for x in f.listen if "on slot 4," in x]  # the fixture's slot minima may flag slot 2 when nothing
        assert f.critical == [] and len(four) == 1 and four[0] in f.advisory  # is fixed; slot 4 is the case here
        assert "pauses and stretch reach only" in four[0] and "join the sentences before it" in four[0]
        assert ("does not move with the voice" if fixed else "can come no earlier than") in four[0]
        ck, texts = _early_ck(0.3 + 0.4, fixed)  # 0.4 s early: the landing reaches it
        f = nar.fixed_cut_findings(nar.groups_of(GOOD), texts, ck)
        assert not [x for x in f.listen if "on slot 4," in x]
        assert len([x for x in f.advisory if "on slot 4," in x]) == (1 if fixed else 0)


def test_findings_rank_an_early_landing_with_the_listen_tier():
    ck, texts = _early_ck(0.3 + 2.5, True)
    sents = [{**g, "text": t} for g, t in zip(GOOD, texts, strict=True)]
    f = nar.findings({"sentences": sents}, ck)
    assert any("pauses and stretch reach only" in x for x in f.listen)


def test_earliest_cut_is_audios_partial_shift_bound_on_182s_shape():
    """Plan 182 (audio 1.98): with no fixed cut the usage cut into slot 4 can come no earlier than the slots before it
    at their minimum, and the climax and closing are no longer kept whole."""
    lens = [1.074, 2.879, 1.805, 1.633, 1.633, 1.633, 1.61, 2.733]
    mins = [1.0, 2.159, 1.354, 1.225, 1.225, 1.225, 1.208, 2.05]
    maxs = [1.343, 3.599, 2.256, 2.041, 2.041, 2.041, 2.013, 3.416]
    t, sl = 0.0, []
    for i, (ln, lo, hi) in enumerate(zip(lens, mins, maxs, strict=True)):
        sl.append(nar.SlotLine(i + 1, 1320 + i, "usage", round(t, 3), ln, lo, hi, "board", None))
        t += ln
    assert nar.earliest_cut(sl, [], 4) == round(sum(mins[:3]), 3)  # 4.513: the voice at 4.463 is in its window
    end = round(sum(lens), 3)
    assert nar.earliest_cut(sl, [], 8) == round(max(sum(mins[:7]), end - maxs[7]), 3)  # the last slot moves too
