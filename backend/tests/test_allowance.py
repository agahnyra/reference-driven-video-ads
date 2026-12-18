"""The allowance ledger. Golden: older running allowance values (raises 0.18 + 0.05 and 0.06 + 0.08) read as
ledger entries with the same totals."""
import pytest

from app.p4_planning.audio import allowance as alw

BOTH_CAPS = {"voiceover_cap_allowance": {
    "at": "c", "by": "operator", "usd": 0.23, "raised_by": 0.05, "reason": "hook angle missing",
    "previous": {"at": "b", "usd": 0.18, "reason": "flat tone"}},
    "music_cap_allowance": {"at": "a", "by": "operator", "usd": 1.2, "reason": "unsteady bed"}}
VOICEOVER_CAP = {"voiceover_cap_allowance": {
    "at": "b", "by": "operator", "usd": 0.14, "reason": "new script",
    "previous": {"at": "a", "by": "operator", "usd": 0.06, "reason": "short overrun"}}}


def test_golden_running_values_read_as_raises_with_the_same_totals():
    e = alw.entries(BOTH_CAPS, "voiceover")
    assert [x["usd"] for x in e] == [0.18, 0.05] and e[0]["reason"].startswith("flat") and e[1]["legacy"]
    assert alw.total(BOTH_CAPS, "voiceover") == 0.23 and alw.total(BOTH_CAPS, "music") == 1.2
    assert [x["usd"] for x in alw.entries(VOICEOVER_CAP, "voiceover")] == [0.06, 0.08]
    assert alw.total(VOICEOVER_CAP, "voiceover") == 0.14
    assert alw.total({}, "voiceover") == 0.0 and alw.summary({}, "music") is None


def test_a_grant_appends_and_never_overwrites():
    meta = dict(VOICEOVER_CAP)
    meta.update(alw.grant(meta, "voiceover", 0.1, "one more take", "operator", "c", script="abcd1234"))
    led = meta["voiceover_allowances"]
    assert [x["usd"] for x in led] == [0.06, 0.08, 0.1] and led[-1]["total_after"] == 0.24
    assert led[-1]["script"] == "abcd1234" and alw.total(meta, "voiceover") == 0.24
    meta.update(alw.grant(meta, "voiceover", 0.05, "and another", "operator", "d"))
    assert alw.total(meta, "voiceover") == 0.29 and len(meta["voiceover_allowances"]) == 4
    assert meta["voiceover_cap_allowance"]["usd"] == 0.14     # the old value is kept as it was, no longer read


@pytest.mark.parametrize("usd,reason,by", [(0, "r", "m"), (-0.1, "r", "m"), (0.1, " ", "m"), (0.1, "r", "")])
def test_a_grant_needs_a_positive_amount_a_reason_and_who(usd, reason, by):
    with pytest.raises(ValueError):
        alw.grant({}, "voiceover", usd, reason, by, "t")


def test_spend_is_recorded_per_script_and_seeds_share_a_key():
    k1 = alw.script_key(["[energetic, fast-paced] Sen yola bak.", "[energetic, fast-paced] Sen yola bak."])
    assert k1 == alw.script_key(["Sen yola bak."]) != alw.script_key(["Sen yola bak, ekran sana dönük."])
    sp = alw.add_spend({"spent_usd": 0.1, "calls": 3}, 0.02, 1, k1)
    sp = alw.add_spend(sp, 0.04, 2, k1)
    sp = alw.add_spend(sp, 0.06, 3, "other")
    sp = alw.add_spend(sp, 0.0, 0, "cached")                  # a cached rebuild costs nothing and adds no script
    assert sp["spent_usd"] == 0.22 and sp["calls"] == 9 and sp["scripts"] == {k1: 0.06, "other": 0.06}


def test_the_cap_is_reported_against_the_scripts_paid():
    sc = {"a": 0.2, "b": 0.15, "c": 0.0994}
    meta = {**BOTH_CAPS, "voiceover_spend": {"spent_usd": 0.4494, "calls": 21, "scripts": sc}}
    r = alw.report(meta, 0.25)
    assert r == {"cap_usd": 0.25, "allowance_usd": 0.23, "allowances": 2, "effective_cap_usd": 0.48,
                 "spent_usd": 0.4494, "scripts": 3, "rewrites": 2, "by_script": sc}
    assert alw.report({}, 0.25)["rewrites"] == 0


def test_grant_allowance_appends_logs_and_commits(monkeypatch):
    from types import SimpleNamespace

    from app.p4_planning.audio import service as svc

    logged = []
    monkeypatch.setattr(svc, "_log", lambda plan, uid, action, **kw: logged.append((action, kw)))
    db = SimpleNamespace(commits=0)
    db.commit = lambda: setattr(db, "commits", db.commits + 1)
    plan = SimpleNamespace(plan_id=1, plan_meta={"audio": dict(BOTH_CAPS)})
    e = svc.grant_allowance(db, plan, "voiceover", 0.1, "probe-stopped rewrite", "operator")
    assert e["usd"] == 0.1 and e["total_after"] == 0.33 and db.commits == 1
    assert alw.total(plan.plan_meta["audio"], "voiceover") == 0.33 and logged[0][0] == "allowance_granted"
    assert logged[0][1]["kind"] == "voiceover"
