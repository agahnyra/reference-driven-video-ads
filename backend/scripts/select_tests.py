"""Select the tests a change needs, for a targeted run between full suites.

Two steps:
  build  - run the whole suite once with per-test coverage contexts (pytest-cov, --cov-context=test) and store which
           test files execute each app file: storage/cache/test_map.json (with the commit it was built on).
  select - for changed files, the test files that executed them (from the map), plus:
           * tests that name a changed settings or instruction file as a string, and the tests that executed any app
             module naming it (load_settings("qa"), SETTINGS = "final_video_review");
           * changed test files themselves; tests/test_rules_config.py for any config change;
           * for an app file the map does not know (a new module): the tests that import it (fallback, said so);
           * a change to conftest.py, pyproject.toml or app/core/rules.py selects everything.
Docs and storage are ignored. The full suite stays the release gate; a targeted run is for the time between full
runs. The map goes stale as tests and code move: rebuild it with each full suite (or when select warns).

Usage (container, from /app/backend):
  python scripts/select_tests.py build --head <commit> [pytest args...]
  python scripts/select_tests.py build --head <commit> --from-coverage <coverage data file>   (no new run)
  python scripts/select_tests.py select [--explain] <changed paths>      -> prints pytest arguments
On the host: python backend/scripts/select_tests.py select $(git diff --name-only HEAD) works without the container
(it reads the map from storage/cache)."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

ALL = "ALL"
EVERYTHING = {"tests/conftest.py", "pyproject.toml", "app/core/rules.py"}
ROOT = Path(__file__).resolve().parents[1]  # backend/


def map_path(root: Path = ROOT) -> Path:
    env = os.environ.get("TEST_MAP")
    if env:
        return Path(env)
    return root.parent / "storage" / "cache" / "test_map.json"


def module_of(rel: str) -> str | None:
    """app/p5_render/qa.py -> app.p5_render.qa; app/x/__init__.py -> app.x."""
    if not rel.startswith("app/") or not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def scan(path: Path) -> tuple[set[str], set[str]]:
    """The app modules a file imports (function-level imports included) and its short string constants."""
    tree = _parse(path)  # a test file's own invalid escapes are not the selector's concern
    imports: set[str] = set()
    strings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports |= {a.name for a in node.names if a.name.startswith("app")}
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app"):
            imports.add(node.module)
            imports |= {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 80:
            strings.add(node.value)
    return imports, strings


def import_lines(path: Path) -> set[int]:
    """Lines that run when a module is imported: top-level statements, def/class headers with their decorators and
    defaults, class bodies. A test that executed only these did not run the module's code, it only imported it
    (often through a function-level import in another module), so they do not select it."""
    tree = _parse(path)
    out: set[int] = set()

    def walk(body: list) -> None:
        for n in body:
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                first = min([n.lineno, *(d.lineno for d in n.decorator_list)])
                inner = n.body[0].lineno if n.body else n.end_lineno + 1
                out.update(range(first, inner))
                if isinstance(n, ast.ClassDef):
                    walk(n.body)
            else:
                out.update(range(n.lineno, (n.end_lineno or n.lineno) + 1))

    walk(tree.body)
    return out


LOADERS = {"load_settings", "load_instruction", "read_document"}


def _parse(path: Path) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(path.read_text(encoding="utf-8"))


def constants(tree: ast.Module) -> dict[str, str]:
    """Module-level NAME = "string" assignments (SETTINGS = "qa", TASK = "final_video_review")."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            out |= {t.id: n.value.value for t in n.targets if isinstance(t, ast.Name)}
    return out


def loader_sites(root: Path = ROOT) -> dict[str, dict[str, set[int]]]:
    """{app file: {settings/instruction name: lines of the load_settings/load_instruction/read_document calls that
    load it}}. The name is a string literal, a module constant, or another module's constant (music_prompt.TASK);
    a computed name (load_settings(n)) is not resolvable and is left out."""
    trees = {p.relative_to(root).as_posix(): _parse(p) for p in (root / "app").rglob("*.py")}
    consts = {module_of(rel): constants(t) for rel, t in trees.items()}
    out: dict[str, dict[str, set[int]]] = {}
    for rel, tree in trees.items():
        local = consts[module_of(rel)]
        alias: dict[str, str] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module:
                for a in n.names:
                    alias[a.asname or a.name] = f"{n.module}.{a.name}"
            elif isinstance(n, ast.Import):
                for a in n.names:
                    alias[a.asname or a.name] = a.name
        parent = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and n.args):
                continue
            f = n.func
            fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if fname not in LOADERS:
                continue
            a = n.args[0]
            name = None
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                name = a.value
            elif isinstance(a, ast.Name):
                name = local.get(a.id)
                if name is None and a.id in alias:  # from app.x.y import TASK
                    mod, _, attr = alias[a.id].rpartition(".")
                    name = consts.get(mod, {}).get(attr)
            elif isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name):
                mod = alias.get(a.value.id, a.value.id)
                name = consts.get(mod, {}).get(a.attr)
            if name:
                stmt = n
                while not isinstance(stmt, ast.stmt) and stmt in parent:  # coverage records the statement's line
                    stmt = parent[stmt]
                out.setdefault(rel, {}).setdefault(name, set()).update({n.lineno, stmt.lineno})
    return out


def loads_in_test(path: Path) -> set[str]:
    """Settings/instruction names a test file loads itself with a literal (load_settings("qa"))."""
    tree = _parse(path)
    local = constants(tree)
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and n.args:
            f = n.func
            fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if fname in LOADERS:
                a = n.args[0]
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    out.add(a.value)
                elif isinstance(a, ast.Name) and a.id in local:
                    out.add(local[a.id])
    return out


def map_from_coverage(data_file: Path, root: Path = ROOT) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """({app file: test files that executed a line of it beyond its import-time lines},
    {settings/instruction name: test files that executed a call loading it})."""
    import coverage

    cov = coverage.CoverageData(str(data_file))
    cov.read()
    files: dict[str, list[str]] = {}
    sites = loader_sites(root)
    loads: dict[str, set[str]] = {}
    for f in cov.measured_files():
        norm = f.replace("\\", "/")
        rel = norm.split("/backend/", 1)[-1] if "/backend/" in norm else None
        if not rel or not rel.startswith("app/") or not (root / rel).is_file():
            continue
        skip = import_lines(root / rel)
        ctx: set[str] = set()
        by_line = cov.contexts_by_lineno(f) or {}
        for ln, cs in by_line.items():
            if ln not in skip:
                ctx |= {c.split("::")[0] for c in cs if c}
        files[rel] = sorted(t for t in ctx if t.startswith("tests/"))
        for name, lines in sites.get(rel, {}).items():
            for ln in lines:
                loads.setdefault(name, set()).update(
                    c.split("::")[0] for c in by_line.get(ln, ()) if c.startswith("tests/"))
    return files, {k: sorted(v) for k, v in loads.items()}


def build(head: str, pytest_args: list[str], root: Path = ROOT, data_file: Path | None = None) -> dict:
    """Run the suite with per-test contexts (or reuse data_file) and write the map with its head and pytest exit."""
    rc = None
    if data_file is None:
        data_file = Path("/tmp/select_tests.coverage")
        env = {**os.environ, "COVERAGE_FILE": str(data_file)}
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--cov=app", "--cov-context=test",
               "--cov-report=", *pytest_args]
        rc = subprocess.run(cmd, cwd=root, env=env).returncode
    files, loads = map_from_coverage(data_file, root)
    out = {"head": head, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "pytest_exit": rc, "files": files,
           "loads": loads}
    p = map_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=0, sort_keys=True), encoding="utf-8")
    return out


def select(changed: list[str], tmap: dict | None, root: Path = ROOT, explain: bool = False) -> list[str] | str:
    """Test paths (relative to backend/, sorted) for the changed files; ALL for the harness."""
    rels = []
    for c in changed:
        c = c.replace("\\", "/")
        rels.append(c[len("backend/"):] if c.startswith("backend/") else c)
    if any(r in EVERYTHING for r in rels):
        return ALL
    files = (tmap or {}).get("files") or {}
    why: dict[str, str] = {}

    def add(test: str, reason: str) -> None:
        why.setdefault(test, reason)

    names: set[str] = set()
    for r in rels:
        if module_of(r):
            if r in files:
                for t in files[r]:
                    add(t, f"runs {r}")
            elif (root / r).is_file():  # not in the map (new module, or the map is stale): direct importers
                mod = module_of(r)
                for p in sorted((root / "tests").glob("test_*.py")):
                    if mod in scan(p)[0]:
                        add(p.relative_to(root).as_posix(), f"imports {mod} (not in the test map)")
                print(f"select_tests: {r} is not in the test map; rebuild it", file=sys.stderr)
        elif r.startswith(("config/settings/", "config/instructions/")):
            names.add(Path(r).stem)
        elif r.startswith("tests/test_") and r.endswith(".py") and (root / r).is_file():
            add(r, "changed")
    if names:
        loads = (tmap or {}).get("loads")
        for name in sorted(names):
            if loads is not None and name in loads:
                for t in loads[name]:
                    add(t, f"loads {name}")
            else:  # no map, or no resolvable loader call: tests that ran a module naming it
                for p in sorted((root / "app").rglob("*.py")):
                    rel = p.relative_to(root).as_posix()
                    if name in scan(p)[1]:
                        for t in files.get(rel, []):
                            add(t, f"runs {rel}, which names {name}")
        for p in sorted((root / "tests").glob("test_*.py")):
            if hit := names & loads_in_test(p):
                add(p.relative_to(root).as_posix(), f"loads {sorted(hit)[0]} itself")
        if (root / "tests/test_rules_config.py").is_file():
            add("tests/test_rules_config.py", "config changed")
    out = sorted(t for t in why if (root / t).is_file())
    if explain:
        for t in out:
            print(f"{t}: {why[t]}", file=sys.stderr)
    return out


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("build", "select"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[0] == "build":
        args = argv[1:]
        head = "unknown"
        data = None
        for flag in ("--head", "--from-coverage"):
            if flag in args:
                i = args.index(flag)
                head, data = (args[i + 1], data) if flag == "--head" else (head, Path(args[i + 1]))
                args = args[:i] + args[i + 2:]
        out = build(head, args, data_file=data)
        print(f"test map: {len(out['files'])} app files, pytest exit {out['pytest_exit']}, head {head} -> {map_path()}")
        return int(out["pytest_exit"] or 0)
    explain = "--explain" in argv
    changed = [a for a in argv[1:] if not a.startswith("--")]
    p = map_path()
    tmap = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    if tmap is None:
        print(f"select_tests: no test map at {p}; only settings names and imports are used", file=sys.stderr)
    else:
        print(f"select_tests: map built on {tmap.get('head')} at {tmap.get('built_at')}", file=sys.stderr)
    res = select(changed, tmap, explain=explain)
    print("tests" if res == ALL else " ".join(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
