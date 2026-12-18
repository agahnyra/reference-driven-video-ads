"""A deterministic checker for the voiceover script's copy.

Warnings only, pure code, no model: the model never scores; these rules point the editor at a line
to read again. selection.json script_copy holds every list and limit; service.script_copy_issues builds the context
and shows the rows in recheck. copycheck.py is the on-screen text fact check; this module reads the spoken script.

- false_link: a reason connector ("because", "çünkü") joins two clauses that share no content word, the second not
  opening on a pronoun that points back: two separate facts dressed as cause and effect ("... a friendly cat ...
  because rain can turn the ground to mud"); or a result connector ("so", "bu yüzden") leads straight into the call
  to action, making an unrelated fact the reason to act ("because your road starts here, so go ahead and try the
  demo on Steam").
- filler: a listed phrase that only fills length ("go ahead and", "along the way").
- unseen: a word of the project's visual vocabulary (a word analysis used in at most unseen_max_share of the
  project's clip descriptions, so a concrete thing rather than a common verb) that the clips under the sentence do
  not show (their descriptions and on-screen text), and no fact, brief name or call to action holds.
- set_lead: the first half of the script (where instruction 3.3 puts the ad's own lead fact) carries a sibling ad's
  lead fact: at least set_lead_min_words and set_lead_min_share of its content words that this ad's own lead fact
  does not hold — the set-variety rule that each ad leads with its own message."""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from app.p4_planning.set_variety import norm

SETTING = "script_copy"


@dataclass
class CopyContext:
    """What the checker reads, built by the caller (no DB here)."""
    lang: str
    texts: list[str]  # the script's sentences, in order
    covers: list[list[str]]  # per sentence: what its slots show (clip descriptions and on-screen text)
    known: list[str] = field(default_factory=list)  # facts, product/brand/category names, CTA, lead fact
    vocabulary: dict[str, float] = field(default_factory=dict)  # visual word key -> share of project clips naming it
    lead_fact: str | None = None
    cta: str | None = None  # the brief's call to action
    sibling_leads: list[tuple[int, str]] = field(default_factory=list)  # (plan_id, lead fact) of the set's others


def _lang(lang: str) -> str:
    return (lang or "").split("-")[0].lower()


def key(word: str, n: int) -> str:
    """A word's match key: its first n letters (Turkish suffixes, English plurals), as QA N-13 keys fact words."""
    return word[:n]


def keys(text: str | None, cfg: dict, lang: str) -> set[str]:
    stop = {norm(w) for w in (cfg.get("stopwords") or {}).get(_lang(lang), [])}
    n, mn = int(cfg["key_letters"]), int(cfg["min_letters"])
    return {key(w, n) for w in norm(text).split() if len(w) >= mn and w not in stop and not w.isdigit()}


def _split_on(text: str, pattern: str) -> tuple[str, str] | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    return text[:m.start()], text[m.end():]


def _strip_filler(text: str, ctx: CopyContext, cfg: dict) -> str:
    t = f" {norm(text)} "
    for p in (cfg["filler"] or {}).get(_lang(ctx.lang), []):
        t = t.replace(f" {norm(p)} ", " ")
    return t.strip()


def false_links(ctx: CopyContext, cfg: dict) -> list[dict]:
    """A reason connector ("because", "çünkü") whose two sides share no content word and whose second side does not
    open on a pronoun pointing back; a result connector ("so", "bu yüzden") that leads straight into the call to
    action, so an unrelated fact is made the reason to act."""
    out, lc = [], _lang(ctx.lang)
    back = {norm(w) for w in (cfg.get("pronouns") or {}).get(lc, [])}
    cta = [w for w in norm(ctx.cta).split() if w not in {norm(x) for x in (cfg.get("stopwords") or {}).get(lc, [])}]
    for i, t in enumerate(ctx.texts):
        hit = None
        for pat in (cfg["reason"] or {}).get(lc, []):
            parts = _split_on(t, pat)
            if parts is None:
                continue
            before, after = parts
            if not norm(before) and i > 0:  # a sentence that opens on the connector gives the reason for the last
                before = ctx.texts[i - 1]
            a, b = keys(before, cfg, ctx.lang), keys(after, cfg, ctx.lang)
            first = (norm(after).split() or [""])[0]
            if a and b and not (a & b) and first not in back:
                hit = re.search(pat, t, flags=re.IGNORECASE).group(0).strip()
                break
        if hit is None and cta:
            for pat in (cfg["result"] or {}).get(lc, []):
                parts = _split_on(t, pat)
                if parts is not None and _strip_filler(parts[1], ctx, cfg).startswith(" ".join(cta[:2])):
                    hit = re.search(pat, t, flags=re.IGNORECASE).group(0).strip(" ,;")
                    break
        if hit:
            out.append({"rule": "false_link", "sentence": i + 1,
                        "detail": f"'{hit}' joins two things that do not follow from each other: if one does not "
                                  "really cause the other, make them two sentences"})
    return out


def fillers(ctx: CopyContext, cfg: dict) -> list[dict]:
    out = []
    for i, t in enumerate(ctx.texts):
        low = f" {norm(t)} "
        hits = [p for p in (cfg["filler"] or {}).get(_lang(ctx.lang), []) if f" {norm(p)} " in low]
        if hits:
            out.append({"rule": "filler", "sentence": i + 1,
                        "detail": f"filler {', '.join(repr(h) for h in hits)}: say one more true thing the picture "
                                  "shows, or cut it"})
    return out


def unseen(ctx: CopyContext, cfg: dict) -> list[dict]:
    out, cap = [], float(cfg["unseen_max_share"])
    known = set().union(*(keys(k, cfg, ctx.lang) for k in ctx.known)) if ctx.known else set()
    n, mn = int(cfg["key_letters"]), int(cfg["unseen_min_letters"])
    stop = {norm(w) for w in (cfg.get("stopwords") or {}).get(_lang(ctx.lang), [])}
    for i, t in enumerate(ctx.texts):
        shown = set().union(*(keys(c, cfg, ctx.lang) for c in ctx.covers[i])) if ctx.covers[i] else set()
        words = [w for w in norm(t).split() if len(w) >= mn and w not in stop]
        miss = sorted({w for w in words if 0 < ctx.vocabulary.get(key(w, n), 0.0) <= cap
                       and key(w, n) not in shown and key(w, n) not in known})
        if miss:
            out.append({"rule": "unseen", "sentence": i + 1,
                        "detail": f"{', '.join(repr(w) for w in miss)}: not in what the clips under this sentence "
                                  "show; name only what the viewer sees there or what the facts state"})
    return out


def set_leads(ctx: CopyContext, cfg: dict) -> list[dict]:
    half = ctx.texts[:(len(ctx.texts) + 1) // 2]  # the lead fact lives in the first half (instruction 3.3)
    script = set().union(*(keys(t, cfg, ctx.lang) for t in half)) if half else set()
    own = keys(ctx.lead_fact, cfg, ctx.lang)
    out = []
    for pid, lead in ctx.sibling_leads:
        theirs = keys(lead, cfg, ctx.lang) - own
        hit = sorted(script & theirs)
        if len(hit) >= int(cfg["set_lead_min_words"]) and len(hit) >= float(cfg["set_lead_min_share"]) * len(theirs):
            out.append({"rule": "set_lead", "sentence": None,
                        "detail": f"the script carries plan {pid}'s lead fact ('{lead}': {', '.join(hit)}): "
                                  "each ad in the set leads with its own message"})
    return out


def copy_warnings(ctx: CopyContext, cfg: dict) -> list[dict]:
    """Every rule, in script order; [] for an empty script."""
    if not ctx.texts:
        return []
    rows = false_links(ctx, cfg) + fillers(ctx, cfg) + unseen(ctx, cfg) + set_leads(ctx, cfg)
    return sorted(rows, key=lambda r: (r["sentence"] is None, r["sentence"] or 0))


def vocabulary(descriptions: Iterable[str | None], cfg: dict, lang: str) -> dict[str, float]:
    """Share of the descriptions naming each word key (analysis CLIP.description; the vocabulary is the language of
    the descriptions, English)."""
    descs = [d for d in descriptions if d]
    if not descs:
        return {}
    count: dict[str, int] = {}
    vcfg = {**cfg, "min_letters": cfg["unseen_min_letters"]}
    for d in descs:
        for k in keys(d, vcfg, lang):
            count[k] = count.get(k, 0) + 1
    return {k: round(c / len(descs), 4) for k, c in count.items() if c >= int(cfg["unseen_min_count"])}


def covers_of(anchors: Sequence[int | None], slot_text: Sequence[list[str]]) -> list[list[str]]:
    """Per sentence, the texts of the slots it can be heard over: from its group's anchor slot up to the slot before
    the next anchor (the last group runs to the end). anchors: slot number (1-based) or None (flows on)."""
    starts = [a for a in anchors if a is not None]
    out, cur = [], None
    for a in anchors:
        cur = a if a is not None else cur
        if cur is None:
            out.append([])
            continue
        nxt = next((s for s in starts if s > cur), len(slot_text) + 1)
        out.append([t for k in range(cur, nxt) for t in slot_text[k - 1]])
    return out
