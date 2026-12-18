"""Targeted test selection from the per-test coverage map."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "select_tests", Path(__file__).resolve().parents[1] / "scripts" / "select_tests.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "backend"
    (root / "app/p5_render").mkdir(parents=True)
    (root / "app/core").mkdir(parents=True)
    (root / "tests").mkdir()
    (tmp_path / "config/settings").mkdir(parents=True)
    (root / "app/__init__.py").write_text("")
    (root / "app/p5_render/__init__.py").write_text("")
    (root / "app/p5_render/qa.py").write_text('SETTINGS = "qa"\n')
    (root / "app/p5_render/layout.py").write_text("X = 1\n")
    (root / "app/p5_render/fresh.py").write_text("Y = 2\n")
    (root / "tests/test_qa.py").write_text("from app.p5_render import qa\n")
    (root / "tests/test_layout.py").write_text("from app.p5_render.layout import X\n")
    (root / "tests/test_fresh.py").write_text("def test():\n    from app.p5_render.fresh import Y\n")
    (root / "tests/test_cfg_name.py").write_text('def test():\n    load_settings("qa")\n')
    (root / "tests/test_rules_config.py").write_text("")
    return root


TMAP = {"head": "abc", "files": {"app/p5_render/qa.py": ["tests/test_qa.py", "tests/test_gone.py"],
                                 "app/p5_render/layout.py": ["tests/test_layout.py", "tests/test_qa.py"]},
        "loads": {"qa": ["tests/test_qa.py"]}}


def test_module_of():
    assert st.module_of("app/p5_render/qa.py") == "app.p5_render.qa"
    assert st.module_of("app/p5_render/__init__.py") == "app.p5_render"
    assert st.module_of("tests/test_qa.py") is None and st.module_of("docs/x.md") is None


def test_changed_app_file_selects_the_tests_that_ran_it(tmp_path):
    root = _tree(tmp_path)
    # host paths with backend/ and Windows separators; a test file deleted since the map was built is dropped
    assert st.select(["backend\\app\\p5_render\\layout.py"], TMAP, root) == ["tests/test_layout.py", "tests/test_qa.py"]


def test_app_file_missing_from_the_map_falls_back_to_importers(tmp_path, capsys):
    root = _tree(tmp_path)
    assert st.select(["backend/app/p5_render/fresh.py"], TMAP, root) == ["tests/test_fresh.py"]
    assert "not in the test map" in capsys.readouterr().err


def test_settings_change_selects_loaders_and_rules_config(tmp_path):
    root = _tree(tmp_path)
    # tests that executed a call loading qa (map), tests loading it themselves, and test_rules_config
    assert st.select(["config/settings/qa.json"], TMAP, root) == [
        "tests/test_cfg_name.py", "tests/test_qa.py", "tests/test_rules_config.py"]
    # a name the map has no loader call for: tests that ran a module naming it
    no_loads = {**TMAP, "loads": {}}
    assert st.select(["config/settings/qa.json"], no_loads, root) == [
        "tests/test_cfg_name.py", "tests/test_qa.py", "tests/test_rules_config.py"]
    assert st.select(["config/settings/layout_only.json"], TMAP, root) == ["tests/test_rules_config.py"]


def test_import_lines_are_headers_and_top_level(tmp_path):
    f = tmp_path / "m.py"
    f.write_text('import os\nX = 1\n\n\n@dec\ndef f(a=1):\n    return a\n\n\nclass C:\n    Y = 2\n\n'
                 '    def g(self):\n        return 3\n')
    assert st.import_lines(f) == {1, 2, 5, 6, 10, 11, 13}


def test_loader_sites_resolve_literals_and_constants(tmp_path):
    root = _tree(tmp_path)
    (root / "app/p5_render/review.py").write_text(
        'from app.core.rules import load_settings, load_instruction\nfrom app.p5_render.qa import SETTINGS\n'
        'TASK = "final_video_review"\n\n\ndef run(n):\n    a = load_settings("render")\n'
        '    b = load_instruction(TASK)\n    c = (1,\n         load_settings(SETTINGS))\n    return load_settings(n)\n')
    sites = st.loader_sites(root)["app/p5_render/review.py"]
    assert sites == {"render": {7}, "final_video_review": {8}, "qa": {9, 10}}
    assert st.loads_in_test(root / "tests/test_cfg_name.py") == {"qa"}


def test_changed_test_file_and_docs(tmp_path):
    root = _tree(tmp_path)
    assert st.select(["backend/tests/test_layout.py", "docs/design/F3x_aesthetics.md"], TMAP, root) == [
        "tests/test_layout.py"]
    assert st.select(["docs/plan/08.md"], TMAP, root) == []


def test_harness_change_selects_everything(tmp_path):
    root = _tree(tmp_path)
    for f in ("backend/tests/conftest.py", "backend/pyproject.toml", "backend/app/core/rules.py"):
        assert st.select([f, "backend/app/p5_render/layout.py"], TMAP, root) == st.ALL


def test_no_map_uses_names_and_imports_only(tmp_path):
    root = _tree(tmp_path)
    assert st.select(["backend/app/p5_render/layout.py"], None, root) == ["tests/test_layout.py"]
