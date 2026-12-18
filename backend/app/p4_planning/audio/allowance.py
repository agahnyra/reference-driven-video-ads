"""Per-plan allowance ledger for the audio spend caps.

An allowance granted on top of a per-plan cap is an entry appended to plan_meta.audio.<kind>_allowances, never a
running value that overwrites the last one. The cap is the setting plus the sum of the entries, so the spent counter
stays true (R8). An older single <kind>_cap_allowance dict (with its ``previous`` chain) is read as entries and moved
into the list on the next grant. ``voiceover_spend.scripts`` records what each distinct script cost, so the cap is
reported against the number of scripts paid."""
from __future__ import annotations

import hashlib
import re

LEDGER = {"voiceover": "voiceover_allowances", "music": "music_allowances"}
LEGACY = {"voiceover": "voiceover_cap_allowance", "music": "music_cap_allowance"}


def _legacy_entries(d: dict | None) -> list[dict]:
    """A running-value dict and its ``previous`` chain as raises, oldest first (raise = usd - previous usd)."""
    chain = []
    while isinstance(d, dict) and d.get("usd") is not None:
        chain.append(d)
        d = d.get("previous")
    out = []
    for i, x in enumerate(reversed(chain)):
        prev = float(chain[len(chain) - i]["usd"]) if i else 0.0
        out.append({"usd": round(float(x["usd"]) - prev, 4), "reason": x.get("reason"), "by": x.get("by"),
                    "at": x.get("at"), "legacy": True})
    return out


def entries(meta: dict, kind: str) -> list[dict]:
    """The plan's allowance entries of ``kind`` (``meta`` = plan_meta.audio): the ledger, else the legacy value."""
    led = meta.get(LEDGER[kind])
    if isinstance(led, list):
        return [dict(e) for e in led]
    return _legacy_entries(meta.get(LEGACY[kind]))


def total(meta: dict, kind: str) -> float:
    return round(sum(float(e.get("usd") or 0.0) for e in entries(meta, kind)), 4)


def summary(meta: dict, kind: str) -> dict | None:
    """{usd, entries} for status records; None without an allowance."""
    es = entries(meta, kind)
    return {"usd": total(meta, kind), "entries": es} if es else None


def script_key(texts) -> str:
    """The key of a script: its distinct spoken texts without bracketed tags, in order (seeds of one take share it)."""
    parts = list(dict.fromkeys(re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", t or "")).strip() for t in texts))
    return hashlib.md5("\n".join(p for p in parts if p).encode("utf-8")).hexdigest()[:8]


def add_spend(spend: dict, usd: float, calls: int, key: str | None) -> dict:
    """The voiceover spend after a synthesis: the true counter plus what this script cost (scripts {key: usd})."""
    out = {**spend, "spent_usd": round(float(spend.get("spent_usd") or 0.0) + float(usd or 0.0), 5),
           "calls": int(spend.get("calls") or 0) + int(calls or 0)}
    if key and usd:
        sc = dict(spend.get("scripts") or {})
        sc[key] = round(float(sc.get(key) or 0.0) + float(usd), 5)
        out["scripts"] = sc
    return out


def grant(meta: dict, kind: str, usd: float, reason: str, by: str, at: str, script: str | None = None) -> dict:
    """The new plan_meta.audio fields after one allowance: the ledger with this entry appended (a legacy value moved
    in first). ``usd`` is this raise only. The caller writes them (service._set_meta) and logs allowance_granted."""
    if not (usd and float(usd) > 0):
        raise ValueError("an allowance needs a positive usd")
    if not (reason or "").strip() or not (by or "").strip():
        raise ValueError("an allowance needs a reason and who granted it")
    led = entries(meta, kind)
    e = {"usd": round(float(usd), 4), "reason": reason.strip(), "by": by.strip(), "at": at,
         **({"script": script} if script else {})}
    e["total_after"] = round(sum(float(x["usd"]) for x in led) + e["usd"], 4)
    return {LEDGER[kind]: led + [e]}


def report(meta: dict, cap_usd: float) -> dict:
    """The voiceover cap against the scripts paid: {cap_usd, allowance_usd, allowances, effective_cap_usd, spent_usd,
    scripts, rewrites, by_script}. Spend recorded before per-script tracking has no script entry and is not counted."""
    sp = meta.get("voiceover_spend") or {}
    sc = sp.get("scripts") or {}
    al = total(meta, "voiceover")
    return {"cap_usd": cap_usd, "allowance_usd": al, "allowances": len(entries(meta, "voiceover")),
            "effective_cap_usd": round(cap_usd + al, 4), "spent_usd": round(float(sp.get("spent_usd") or 0.0), 5),
            "scripts": len(sc), "rewrites": max(0, len(sc) - 1), "by_script": sc}
