"""D8 Settings and Instructions loader.

Every rule value used by the scoring/planning code lives in config/settings/*.json and must name
its source: a Chapter 2 citation of the report, "design decision" or "platform practice"
(report §3.1.2). Files without a valid source are rejected.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_env

# References of the project report. A source string may combine several of them.
ALLOWED_CITATIONS = {
    "Cohen (1968)",
    "Datta et al. (2006)",
    "Davis et al. (2006)",
    "Elsen et al. (2016)",
    "Gilardi et al. (2023)",
    "Hevner et al. (2004)",
    "Lakens (2017)",
    "Lakkaraju et al. (2013)",
    "Landis and Koch (1977)",
    "Peffers et al. (2007)",
    "Quesenberry and Coolsen (2014)",
    "Resnik and Stern (1977)",
    "Russell (1980)",
    "Smith (2012)",
    "Teixeira et al. (2010)",
    "Teixeira et al. (2012)",
    "Tellis et al. (2019)",
    "Wu et al. (2023)",
    "Xue et al. (2026)",
    "Zhang et al. (2025)",
}
ALLOWED_LABELS = {"design decision", "platform practice"}
_CITATION_RE = re.compile(r"[A-Z][A-Za-z\-]+(?: (?:et al\.|and [A-Z][A-Za-z\-]+))? \(\d{4}\)")


class RuleConfigError(ValueError):
    pass


def validate_source(source: Any, where: str) -> None:
    if not isinstance(source, str) or not source.strip():
        raise RuleConfigError(f"{where}: missing 'source'")
    cited = _CITATION_RE.findall(source)
    unknown = [c for c in cited if c not in ALLOWED_CITATIONS]
    if unknown:
        raise RuleConfigError(f"{where}: unknown citation(s) {unknown}; add to core/rules.py ALLOWED_CITATIONS first")
    if not cited and not any(lbl in source.lower() for lbl in ALLOWED_LABELS):
        raise RuleConfigError(f"{where}: source must cite Chapter 2 or say 'design decision'/'platform practice'")


def validate_document(doc: Any, name: str) -> None:
    if not isinstance(doc, dict):
        raise RuleConfigError(f"{name}: document must be an object")
    if not isinstance(doc.get("version"), str):
        raise RuleConfigError(f"{name}: 'version' (string) is required")
    items = doc.get("items")
    if not isinstance(items, dict) or not items:
        raise RuleConfigError(f"{name}: 'items' must be a non-empty object")
    for key, item in items.items():
        where = f"{name}.items.{key}"
        if not isinstance(item, dict):
            raise RuleConfigError(f"{where}: must be an object")
        if "value" not in item:
            raise RuleConfigError(f"{where}: missing 'value'")
        if not isinstance(item.get("ref"), str) or not item["ref"].strip():
            raise RuleConfigError(f"{where}: missing 'ref' (report section/table)")
        validate_source(item.get("source"), where)


def settings_dir() -> Path:
    return Path(get_env().config_root) / "settings"


def instructions_dir() -> Path:
    return Path(get_env().config_root) / "instructions"


def list_settings() -> list[dict]:
    out = []
    for p in sorted(settings_dir().glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        out.append({"name": p.stem, "version": doc.get("version"), "description": doc.get("description", ""),
                    "item_count": len(doc.get("items", {}))})
    return out


def read_document(name: str) -> dict:
    p = settings_dir() / f"{name}.json"
    if not p.is_file() or not re.fullmatch(r"[a-z0-9_]+", name):
        raise FileNotFoundError(name)
    doc = json.loads(p.read_text(encoding="utf-8"))
    validate_document(doc, name)
    return doc


@dataclass(frozen=True)
class Settings:
    name: str
    version: str
    items: dict[str, dict]

    def get(self, key: str) -> Any:
        return self.items[key]["value"]

    def source(self, key: str) -> str:
        return self.items[key]["source"]

    def ref(self, key: str) -> str:
        return self.items[key]["ref"]


@lru_cache(maxsize=64)
def load_settings(name: str) -> Settings:
    doc = read_document(name)
    return Settings(name=name, version=doc["version"], items=doc["items"])


def write_document(name: str, doc: dict) -> dict:
    """UC28: validate, keep the previous file in .history, write the new version."""
    validate_document(doc, name)
    path = settings_dir() / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(name)
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("version") == doc["version"]:
        raise RuleConfigError(f"{name}: bump 'version' when changing settings (current {old.get('version')})")
    hist = settings_dir() / ".history"
    hist.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy2(path, hist / f"{name}.{stamp}.json")
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_settings.cache_clear()
    return doc


@dataclass(frozen=True)
class Instruction:
    name: str
    version: str
    text: str

    @property
    def tag(self) -> str:
        return f"{self.name}.md@{self.version}"


def load_instruction(name: str) -> Instruction:
    raw = (instructions_dir() / f"{name}.md").read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.S)
    if not m:
        raise RuleConfigError(f"instructions/{name}.md: front-matter with 'version:' required")
    vm = re.search(r"^version:\s*(\S+)", m.group(1), re.M)
    if not vm:
        raise RuleConfigError(f"instructions/{name}.md: 'version:' missing in front-matter")
    return Instruction(name=name, version=vm.group(1), text=m.group(2).strip())
