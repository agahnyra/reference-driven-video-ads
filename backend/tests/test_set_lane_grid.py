"""A set ad's music lane is picked before the tempo (its BPM band bounds the cut grid), the pick goes into
plan_meta.set_ledger, and the script's estimated read rate for the control voice (narration.est_read_rate) is stored
for the voice pool's skip rule. Without a set nothing changes."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning import narration as nar
from app.p4_planning import service as svc
from app.p4_planning.audio import set_voice
from app.p4_planning.template import SlotSpec, Template


def _tpl(lengths):
    roles = ["hook", "feature", "usage", "climax", "closing"][: len(lengths)]
    slots = [SlotSpec(i, r, 0, d, max(0.8, d - 1.0), d + 1.5) for i, (r, d) in enumerate(zip(roles, lengths,
                                                                                          strict=True))]
    return Template("goal:test", roles, slots, round(sum(lengths), 3), [])


LENGTHS = [2.0, 3.0, 3.0, 3.0, 4.0]


def test_without_a_set_the_grid_is_unchanged():
    t = _tpl(LENGTHS)
    plain = svc.grid_template(t)
    assert svc.grid_template(t, lane_fn=None).grid == plain.grid
    assert svc.grid_template(t, lane_fn=lambda lengths: None).grid == plain.grid  # pick_lane(None, ...) is None
    assert "music_lane" not in (plain.grid or {})
    assert svc.lane_picker(None, SimpleNamespace(plan_meta={})) is None
    assert svc.lane_fields(plain.grid) == {}


def test_a_set_ad_takes_its_lane_band_and_the_pick_travels_with_the_grid():
    t = _tpl(LENGTHS)
    bands = set_voice.lane_bands_for(LENGTHS)
    assert bands, "the test template must fit at least one band"
    band = bands[-1]
    lo, hi = set_voice.band_range(band)
    pick = {"lane": {"genre": "rock_indie", "energy": "driving", "bpm_band": band}, "hint": None, "honoured": None,
            "reason": None, "bands_ok": bands}
    g = svc.grid_template(t, lane_fn=lambda lengths: pick).grid
    assert lo - 1e-6 <= g["bpm"] <= hi + 1e-6 and g["music_lane"] == pick
    fields = svc.lane_fields(g)
    assert fields == {"music_lane": pick["lane"], "music_lane_hint": None, "hint_honoured": {"lane": None}}


def test_a_cutdown_keeps_its_parents_tempo_and_takes_no_lane():
    t = _tpl(LENGTHS)
    called = []
    g = svc.grid_template(t, profile_bpm=120.0, lane_fn=lambda lengths: called.append(1)).grid
    assert called == [] and "music_lane" not in g


def test_the_lane_picker_passes_the_siblings_and_the_requests_hint(monkeypatch):
    seen = {}
    monkeypatch.setattr(set_voice, "pick_lane", lambda sibs, hint, lengths: seen.update(s=sibs, h=hint, n=lengths))
    sctx = SimpleNamespace(siblings=["a", "b"])
    fn = svc.lane_picker(sctx, SimpleNamespace(plan_meta={"requested": {"music_lane_hint": "hiphop_lofi"}}))
    fn([1.0, 2.0])
    assert seen == {"s": ["a", "b"], "h": "hiphop_lofi", "n": [1.0, 2.0]}
    reason = svc.lane_fields({"music_lane": {"lane": {"genre": "x"}, "hint": {"genre": "y"}, "honoured": False,
                                             "reason": "genre hint 'y' is already used in the set"}})
    assert reason["music_lane_reason"] == "genre hint 'y' is already used in the set"


def test_est_read_rate_counts_with_the_n2_counter_and_drops_the_final_pause():
    from app.p4_planning.audio.naturalness import syllables as n2

    cfg = load_settings("selection").get("narration")
    sents = ["Sabah kahveni nerede içiyorsun?", "Bu termos sıcaklığı saatlerce korur, kapağı da tek elle açılır."]
    rate, ev = nar.est_read_rate(sents, "tr", cfg)
    assert ev["syllables_n2"] == n2(" ".join(sents), "tr")
    speech = sum(nar.syllables(t, "tr", cfg) for t in sents) / ev["rate"]
    if nar.pause_model("tr") is None:  # one pause between two sentences, none after the last
        assert abs(ev["pauses_sec"] - cfg["pause_sec"]) < 1e-9
    assert abs(ev["sec"] - round(speech + ev["pauses_sec"], 3)) < 1e-3 and rate == round(ev["syllables_n2"] / ev["sec"],
                                                                                          3)
    assert nar.est_read_rate([], "tr", cfg)[0] == 0.0


def test_the_script_record_writes_the_estimate_only_into_a_set_ledger(monkeypatch):
    monkeypatch.setattr(nar, "say_show_rows", lambda groups, texts, ck: [])
    cfg = load_settings("selection").get("narration")
    ck = SimpleNamespace(lang="tr", cfg=cfg, say_show={}, budget=SimpleNamespace(as_dict=lambda: {}), cta="x")
    sents = [{"text": "Bandı sök, panele bastır."}, {"text": "Şimdi incele."}]
    with_set = SimpleNamespace(plan_meta={"set_ledger": {"set": "r", "music_lane": {"genre": "g"}}})
    nar._record(with_set, sents, [], ck, "fp", {})
    led = with_set.plan_meta["set_ledger"]
    assert led["music_lane"] == {"genre": "g"} and led["est_read_rate"] == nar.est_read_rate(
        [s["text"] for s in sents], "tr", cfg)[0] and led["est_read_source"]["rate_source"]
    plain = SimpleNamespace(plan_meta={})
    nar._record(plain, sents, [], ck, "fp", {})
    assert "set_ledger" not in plain.plan_meta


def test_set_request_fields_need_a_set_and_a_verified_lead_fact(monkeypatch):
    import pytest

    facts = ["360° dönen tabanı sayesinde telefon istenen açıya çevrilebilir."]
    project = SimpleNamespace(facts=facts)

    class DB:
        def get(self, model, pk):
            return project

        def scalars(self, q):
            return SimpleNamespace(all=lambda: [7])

    brief = SimpleNamespace(project_id=4)
    assert svc.check_set_fields(DB(), brief, None, None) == {}
    assert svc.check_set_fields(DB(), brief, {"lead_fact": None, "voice_hint": ""}, None) == {}
    with pytest.raises(svc.PlanningError, match="need a hook_set"):
        svc.check_set_fields(DB(), brief, {"voice_hint": "Can"}, None)
    with pytest.raises(svc.PlanningError, match="verified facts"):
        svc.check_set_fields(DB(), brief, {"lead_fact": "Telefon asla düşmez."}, "r")
    out = svc.check_set_fields(DB(), brief, {"lead_fact": facts[0] + " ", "music_lane_hint": "hiphop_lofi",
                                             "voice_hint": "Can", "delivered_refs": [7]}, "r")
    assert out == {"lead_fact": facts[0], "music_lane_hint": "hiphop_lofi", "voice_hint": "Can",
                   "delivered_refs": [7]}
    with pytest.raises(svc.PlanningError, match="plans of this project"):
        svc.check_set_fields(DB(), brief, {"delivered_refs": [7, 9]}, "r")


def test_a_reserved_opening_is_kept_off_this_ads_opening_through_the_sibling_filter():
    """The PLAN request's reserved_openings become copy-only records in the same sibling filter: no opening on their
    scene, no slot on their footage; middle footage of another scene stays offered. Without this an ad could open on
    a scene already planned for a sibling."""
    from app.p4_planning import selection as sel
    from app.p4_planning import set_variety as sv
    from app.p4_planning.selection import ClipInfo
    from app.p4_planning.template import SlotSpec, Template

    def clip(cid, s, e, piu, fv):
        return ClipInfo(cid, cid, 7, s, e, "", {"product_in_use": piu, "features_visible": list(fv)},
                        {"hook": 4.0, "usage": 4.0, "closing": 4.0}, {}, None, None)

    cfg = load_settings("selection")
    spec = [SlotSpec(k, r, 0, 2.0, 1.0, 4.0) for k, r in enumerate(("hook", "usage", "closing"))]
    tpl = Template("channel:test", ["hook", "usage", "closing"], spec, 6.0, [])
    a, a2 = clip(1, 0.0, 4.0, "yes", ("cards",)), clip(4, 4.5, 8.0, "yes", ("cards",))  # one scene: a reserved
    b, c = clip(2, 100.0, 104.0, "no", ("wolves",)), clip(3, 50.0, 54.0, "yes", ("rain",))
    scenes = sv.scene_key(sv.scene_clips([a, a2, b, c]), cfg.get("set_variety")["scene"])
    assert scenes[1] == scenes[4] != scenes[2]
    res = sv.reserved_record(1, 7, 0.0, 4.0, scenes[1])
    assert res.plan_id == -1 and res.copy_only and res.opening.slot == 0 and sv.who(res.plan_id) == (
        "reserved opening clip 1")
    ranked = [[a2, a, b], [a, c], [c]]
    notes = sel.set_filter(tpl, ranked, [res], scenes, cfg, {})
    assert [[x.clip_id for x in r] for r in ranked] == [[2], [3], [3]]
    assert "opening scene of reserved opening clip 1" in notes[0] and "opening footage of reserved opening clip 1" in (
        notes[1])
    ctx = svc.SetContext("t", ["sib"], scenes, {}, {}, [], [], [], [res])
    assert ctx.guarded == ["sib", res] and ctx.siblings == ["sib"]  # lanes and voices see the siblings only


def test_reserved_openings_must_be_clips_of_the_project(monkeypatch):
    import pytest

    monkeypatch.setattr(svc, "library_clips", lambda db, pid: [SimpleNamespace(clip_id=557), SimpleNamespace(
        clip_id=575)])
    brief = SimpleNamespace(project_id=3)
    assert svc.check_set_fields(None, brief, {"reserved_openings": [557]}, "t") == {"reserved_openings": [557]}
    with pytest.raises(svc.PlanningError, match="clips of this project"):
        svc.check_set_fields(None, brief, {"reserved_openings": [557, 999]}, "t")


def test_the_lead_fact_reaches_the_narration_prompt_and_the_rule_is_in_the_instruction():
    from app.core.rules import load_instruction

    b = nar.budget_of(10.0, 1.8, 0.15, 0.15, 6.0, "test", load_settings("selection").get("narration"))
    base = {"product_name": "P", "brand_name": "B", "goal": "conversion", "cta_text": "Go", "offers": []}
    sl = [nar.SlotLine(1, 11, "hook", 0.0, 10.0, 8.0, 12.0, "a forecast panel", None)]
    plain = nar.build_prompt(base, sl, b, "English", None, load_settings("selection").get("narration"))
    led = nar.build_prompt({**base, "lead_fact": "Forecasts warn you before trouble hits."}, sl, b, "English", None,
                           load_settings("selection").get("narration"))
    assert "Lead fact" not in plain and "Lead fact: Forecasts warn you before trouble hits." in led
    ins = load_instruction(nar.INSTRUCTION)
    assert tuple(map(int, ins.version.split("."))) >= (3, 3) and "lead fact" in ins.text.lower()


def test_english_script_density_errors_before_audio_and_turkish_is_unchanged():
    """script_density.en with enforce narration is a narration finding; tr too since 1.81. Nine staccato
    sentences in 88 syllables read as separate fragments in a listening test."""
    from app.p4_planning import set_variety as sv
    from app.p4_planning.audio.naturalness import syllables as n2

    sc = load_settings("selection").get("set_variety")
    en = sc["script_density"]["en"]
    assert (en["per_syllables"], en["max_sentence_stops"], en["max_commas"], en["enforce"]) == (80, 3, 2, "narration")
    assert (en["min_allowed_stops"], en["min_allowed_commas"]) == (3, 2)  # a 15 s script keeps 3 sentences
    staccato = ["Here's how to cross this map.", "Deckbuilder fans, meet Hexlon.", "Play active cards to reshape it.",
                "Mind the rain that turns ground to mud.", "Watch your energy before it runs out.",
                "Meet your traveler and build new roads and bridges.", "Light the way right to the exit!",
                "Your road starts here across the green lowlands and sinking swamps.",
                "Go ahead and try the demo on Steam."]  # a failed take: 88 syllables, 9 stops
    errs = sv.density_errors(staccato, "en", n2(" ".join(staccato), "en"), sc)
    assert any("9 sentence stops" in e and "separate fragments" in e for e in errs)
    flowing = ["Want to cross the whole map", "as a deckbuilder fan who plays active cards to reshape it",
               "while the rain turns the ground to mud and your energy runs low?",
               "Build roads and bridges and race your traveler to the exit, then try the demo on Steam."]
    assert sv.density_errors(flowing, "en", n2(" ".join(flowing), "en"), sc) != []  # a question past the hook
    flowing[0] += "?"
    flowing[2] = "while the rain turns the ground to mud and your energy runs low."
    assert sv.density_errors(flowing, "en", n2(" ".join(flowing), "en"), sc) == []
    assert any("colon" in e for e in sv.density_errors(["Your road: short and deep."], "en", 80, sc))
    four = ["One.", "Two.", "Three.", "Four."]
    assert any("4 sentence stops" in e for e in sv.density_errors(four, "en", 100, sc))  # 3.75 -> 3
    assert not any("stops" in e for e in sv.density_errors(four, "en", 120, sc))  # 4.5 -> 4
    # tr is enforced at narration since selection 1.81
    assert any("sentence stops" in e for e in sv.density_errors(staccato, "tr", 88, sc))
    assert nar.density_check(staccato, "en") == errs and nar.density_check(staccato, "tr") != []
