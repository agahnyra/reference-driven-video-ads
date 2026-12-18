"""Report §3.1.2: every score/rule is based on a Chapter 2 source or labelled as a design decision."""
import json

import pytest

from app.core import rules


def test_all_settings_files_are_valid():
    files = list(rules.settings_dir().glob("*.json"))
    assert files, "no settings files found"
    for p in files:
        rules.validate_document(json.loads(p.read_text(encoding="utf-8")), p.stem)


def _doc(item: dict) -> dict:
    return {"version": "1", "items": {"x": item}}


@pytest.mark.parametrize("item,err", [
    ({"value": 1, "ref": "T3.3"}, "missing 'source'"),
    ({"value": 1, "ref": "T3.3", "source": ""}, "missing 'source'"),
    ({"value": 1, "ref": "T3.3", "source": "my intuition"}, "must cite"),
    ({"value": 1, "ref": "T3.3", "source": "Nobody et al. (2020)"}, "unknown citation"),
    ({"value": 1, "source": "design decision"}, "missing 'ref'"),
    ({"ref": "T3.3", "source": "design decision"}, "missing 'value'"),
])
def test_invalid_items_rejected(item, err):
    with pytest.raises(rules.RuleConfigError, match=err):
        rules.validate_document(_doc(item), "t")


@pytest.mark.parametrize("source", [
    "Wu et al. (2023)",
    "Teixeira et al. (2012); face and clutter: Xue et al. (2026), adapted; movement: design decision",
    "Resnik and Stern (1977); function: design decision",
    "Quesenberry and Coolsen (2014)",
    "platform practice",
])
def test_valid_sources(source):
    rules.validate_document(_doc({"value": 1, "ref": "T3.3", "source": source}), "t")


def test_write_requires_version_bump(tmp_path, monkeypatch):
    (tmp_path / "settings").mkdir()
    (tmp_path / "settings" / "demo.json").write_text(json.dumps(
        {"version": "1.0", "items": {"a": {"value": 1, "source": "design decision", "ref": "T"}}}))
    monkeypatch.setattr(rules, "settings_dir", lambda: tmp_path / "settings")
    new = {"version": "1.0", "items": {"a": {"value": 2, "source": "design decision", "ref": "T"}}}
    with pytest.raises(rules.RuleConfigError, match="bump"):
        rules.write_document("demo", new)
    new["version"] = "1.1"
    rules.write_document("demo", new)
    assert list((tmp_path / "settings" / ".history").glob("demo.*.json"))
    assert json.loads((tmp_path / "settings" / "demo.json").read_text())["items"]["a"]["value"] == 2
