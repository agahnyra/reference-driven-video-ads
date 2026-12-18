"""The deterministic copy checker of the spoken script (selection.json script_copy). Golden cases are real script
lines: every rule warns, none scores, and legitimate causal lines stay quiet."""
import pytest

from app.core.rules import load_settings
from app.p4_planning import script_check as sc

CFG = load_settings("selection").get("script_copy")
CTA = "Try the demo on Steam"


def _ctx(texts, lang="en", covers=None, vocab=None, lead=None, sibs=(), known=(), cta=CTA):
    return sc.CopyContext(lang, list(texts), covers if covers is not None else [[] for _ in texts], list(known),
                          vocab or {}, lead, cta, list(sibs))


def _rules(rows):
    return [(r["rule"], r["sentence"]) for r in rows]


def test_a_reason_that_shares_nothing_with_its_clause_is_a_false_link():
    # a rejected draft: a companion the clips never show, made the reason for the weather
    t = ["Choose a traveler and a friendly cat to travel with you on the road, "
         "because rain can turn the ground to mud."]
    assert _rules(sc.false_links(_ctx(t), CFG)) == [("false_link", 1)]


def test_a_sentence_opening_on_because_gives_the_reason_for_the_one_before():
    t = ["to light up your path to the exit", "because your road starts here,",
         "so go ahead and try the demo on Steam."]
    assert _rules(sc.false_links(_ctx(t), CFG)) == [("false_link", 2), ("false_link", 3)]


@pytest.mark.parametrize("line", [
    "Wolves hunt your route on the boss maps, so stay one step ahead of them",  # a real consequence
    "the threat grows the longer you stay, so cash out what you've earned or stay for more gold.",
])
def test_a_consequence_that_is_not_the_call_to_action_stays_quiet(line):
    assert sc.false_links(_ctx([line]), CFG) == []


def test_a_real_reason_in_other_words_still_warns_so_the_editor_reads_it():
    # the known limit of a word-share rule: a true cause told in new words is asked about, never blocked
    assert _rules(sc.false_links(_ctx(["The holder stays put because it locks on a ball joint."]), CFG)) == []
    assert _rules(sc.false_links(_ctx(["The holder stays put because a ball joint grips firmly."]), CFG)) == [
        ("false_link", 1)]


def test_a_reason_that_points_back_with_a_pronoun_is_linked():
    assert sc.false_links(_ctx(["You can turn the screen because it spins all the way round."]), CFG) == []


def test_the_turkish_reason_connector_is_read_the_same_way():
    t = ["Telefon panele tutunur çünkü kargo ücretsiz."]
    assert _rules(sc.false_links(_ctx(t, lang="tr", cta="vexora.com"), CFG)) == [("false_link", 1)]
    assert sc.false_links(_ctx(["Telefon düşmez çünkü kollar telefonu sıkı kavrar."], lang="tr"), CFG) == []


def test_listed_fillers_warn_as_whole_phrases():
    rows = sc.fillers(_ctx(["So go ahead and shape your route along the way.", "Go ahead, try it."]), CFG)
    assert _rules(rows) == [("filler", 1)] and "'go ahead and', 'along the way'" in rows[0]["detail"]


def test_a_visual_word_the_clips_under_the_sentence_do_not_show_is_unseen():
    vocab = sc.vocabulary(["A forest of tall trees on a hex map.", "Trees burn after a lightning strike.",
                           "A road across the swamp."] + ["The map with cards in hand."] * 17, CFG, "en")
    covers = sc.covers_of([1, None, 3], [["A road across the swamp."], ["Cards in hand."], ["Trees burn."]])
    t = ["Build a road,", "and lightning sets the trees on fire.", "The trees burn."]
    rows = sc.unseen(_ctx(t, covers=covers, vocab=vocab), CFG)
    assert _rules(rows) == [("unseen", 2)] and "'trees'" in rows[0]["detail"]
    assert sc.unseen(_ctx(t, covers=covers, vocab=vocab, known=["Lightning sets trees ablaze."]), CFG) == []
    assert vocab["card"] > CFG["unseen_max_share"]  # a word in most descriptions is common: never checked


def test_covers_run_from_the_anchor_slot_to_the_slot_before_the_next_anchor():
    assert sc.covers_of([1, None, 3, None], [["a"], ["b"], ["c"], ["d"]]) == [["a", "b"], ["a", "b"], ["c", "d"],
                                                                              ["c", "d"]]


def test_a_siblings_lead_fact_in_the_first_half_warns_once():
    lead_162 = "Play active cards to reshape the map."
    t = ["Think you know when to stop in Hexlon?", "In this deckbuilder you play cards that reshape the map",
         "and the threat grows the longer you stay.", "Try the demo on Steam."]
    rows = sc.set_leads(_ctx(t, lead="Stay for more gold or cash out.", sibs=[(162, lead_162)]), CFG)
    assert [r["rule"] for r in rows] == ["set_lead"] and "plan 162" in rows[0]["detail"]
    late = [t[0], t[2], t[1], t[3]]  # the same words in the second half: supporting, not leading
    assert sc.set_leads(_ctx(late, sibs=[(162, lead_162)]), CFG) == []
    assert sc.set_leads(_ctx(t, lead=lead_162, sibs=[(162, lead_162)]), CFG) == []  # its own lead too


def test_every_row_is_a_warning_and_the_delivered_turkish_scripts_are_quiet():
    assert CFG["level"] == "warning"
    t171 = ["Dene bakalım, sallasan telefonun düşer mi?", "Vexora’da düşmez, yerinden oynamaz.",
            "Yolda kolları telefonu sıkı kavrar.", "Park edince de telefon numaran camın önünde görünür.",
            "Hem yolda hem parkta işini görür."]
    assert sc.copy_warnings(_ctx(t171, lang="tr", cta="vexora.com"), CFG) == []
    assert sc.copy_warnings(_ctx([]), CFG) == []
