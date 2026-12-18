"""Voiceover delivery: emotion control, so the read does not sound monotone.

Pure rules; the values are in audio.json ``voiceover_delivery``:

- a closed catalogue of ElevenLabs audio tags per language and model: the planning narration model picks a
  sentence's tags from it along a delivery arc (hook, features, payoff, CTA); code keeps only catalogue tags;
- punctuation emphasis: at most one CAPITALISED keyword and one ellipsis beat per sentence; extra ones are
  undone (code, not the model, enforces the limit);
- best of N takes: several seeds of the same read; code picks the take from measured values only (Whisper
  character error, syllable rate, pitch movement, between-sentence variation). The model never scores."""

from __future__ import annotations

import re

TAG_RE = re.compile(r"\[([^\[\]\n]{1,40})\]")
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def tr_lower(s: str, lang: str = "tr") -> str:
    """Lower case with the Turkish dotted / dotless i (I -> ı, İ -> i) for Turkish."""
    return (s.translate(_TR_LOWER) if (lang or "tr")[:2] in ("tr", "az") else s).lower()


def catalogue(cfg: dict, lang: str, model: str | None) -> dict[str, dict]:
    """Tags usable for ``lang`` on ``model``: {tag: {"use", "stages"}}. Empty when the model reads no tags
    (``tags_supported``) or the language has no tested tags."""
    if model is not None and not (cfg.get("tags_supported") or {}).get(model):
        return {}
    return {t: v for t, v in (cfg.get("tags") or {}).items() if (lang or "")[:2] in (v.get("langs") or [])}


def clean_tags(tags: list | None, cfg: dict, lang: str, model: str | None) -> tuple[list[str], list[str]]:
    """A sentence's tags ("excited" or "[excited]") kept when in the catalogue, at most ``max_tags_per_sentence``,
    in order, without repeats. Returns (tags as sent, e.g. ["[excited]"], notes on what was dropped)."""
    cat = catalogue(cfg, lang, model)
    keep: list[str] = []
    notes: list[str] = []
    for t in tags or []:
        name = str(t).strip().strip("[]").strip().lower()
        if not name:
            continue
        if name not in cat:
            notes.append(f"tag [{name}] is not in the {lang} catalogue for {model}: dropped")
        elif name in keep:
            continue
        elif len(keep) >= cfg["max_tags_per_sentence"]:
            notes.append(f"tag [{name}] dropped: at most {cfg['max_tags_per_sentence']} per sentence")
        else:
            keep.append(name)
    return [f"[{t}]" for t in keep], notes


def _is_caps(w: str, min_len: int) -> bool:
    core = re.sub(r"[^\w]", "", w)
    return len(core) >= min_len and not core.isdigit() and core.upper() == core and core.lower() != core


def tempo_fit_for(dcfg: dict, lang: str | None) -> dict:
    """``voiceover_delivery.tempo_fit`` for one language: its ``by_lang`` entry (two-letter code)
    overrides the shared values (target, floor, max ratio), which stay the default for any other language."""
    tf = dict(dcfg.get("tempo_fit") or {})
    by = tf.pop("by_lang", None) or {}
    return {**tf, **(by.get((lang or "")[:2]) or {})}


def limit_emphasis(text: str, cfg: dict, lang: str = "tr", names: list[str] | tuple = ()) -> tuple[str, list[str]]:
    """One sentence's emphasis within the limits: at most ``max_caps_words`` capitalised keywords (words of at
    least ``caps_min_len`` letters in capitals; later ones go back to lower case) and at most ``max_ellipses``
    ellipsis beats ("..." or "…"; later ones become a comma). The words of ``names`` (the brief's product and brand
    names, matched word by word and case folded, as ``narration.caps_words`` counts them)
    keep their capitals and are not emphasis. Returns (text, notes)."""
    e = cfg["emphasis"]
    skip = {n.casefold() for name in names for n in re.findall(r"\w+", name or "")}
    notes: list[str] = []
    out, caps = [], 0
    for w in text.split(" "):
        if _is_caps(w, e["caps_min_len"]) and re.sub(r"[^\w]", "", w).casefold() not in skip:
            caps += 1
            if caps > e["max_caps_words"]:
                notes.append(f"emphasis on {w!r} undone: at most {e['max_caps_words']} capitalised word(s)")
                w = tr_lower(w, lang)
        out.append(w)
    s = " ".join(out)
    n = 0

    def ell(m: re.Match) -> str:
        nonlocal n
        n += 1
        if n > e["max_ellipses"]:
            notes.append(f"ellipsis beat {n} replaced by a comma: at most {e['max_ellipses']}")
            return ","
        return m.group(0)

    s = re.sub(r"\.\.\.|…", ell, s)
    return s, notes


_TR_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TR_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_TR_SCALES = [(10 ** 9, "milyar"), (10 ** 6, "milyon"), (1000, "bin")]


def tr_number(n: int) -> str:
    """A whole number in Turkish words (360 -> "üç yüz altmış"; 1000 -> "bin", not "bir bin")."""
    if n == 0:
        return "sıfır"
    out = []
    for size, name in _TR_SCALES:
        if n >= size:
            k, n = divmod(n, size)
            out += ([] if size == 1000 and k == 1 else [tr_number(k)]) + [name]
    h, n = divmod(n, 100)
    if h:
        out += ([] if h == 1 else [_TR_ONES[h]]) + ["yüz"]
    t, o = divmod(n, 10)
    out += [w for w in (_TR_TENS[t], _TR_ONES[o]) if w]
    return " ".join(out)


def spell_numbers(s: str, lang: str = "tr") -> str:
    """Numbers written in digits as words, so a script that spells a number out and a transcript that writes it in
    digits (or the other way round) compare equal; otherwise "üç yüz altmış" against Whisper's "360" adds several
    points of character error to every take. Turkish: 1.000 (grouping dots) as one number, 3,5 as "üç virgül
    beş", %50 or 50% as "yüzde elli". Other languages are returned as they are."""
    if (lang or "tr")[:2] != "tr":
        return s

    def num(m: re.Match) -> str:
        whole, frac = m.group("whole").replace(".", ""), m.group("frac")
        w = tr_number(int(whole)) + (f" virgül {' '.join(tr_number(int(c)) for c in frac)}" if frac else "")
        return f" {w} "

    s = re.sub(r"(\d[\d.,]*)\s*%", r"%\1", s)        # 50% -> %50
    s = re.sub(r"%\s*(?=\d)", " yüzde ", s)
    return re.sub(r"(?P<whole>\d{1,3}(?:\.\d{3})+(?!\d)|\d+)(?:,(?P<frac>\d+))?", num, s)


def cer(ref: str, hyp: str, lang: str = "tr") -> float:
    """Character error rate of a transcript against the script (letters and digits, case and punctuation
    ignored; numbers compared as words, ``spell_numbers``; Levenshtein distance over the reference length)."""
    def norm(s: str) -> str:
        s = re.sub(r"[^\w ]+", " ", tr_lower(spell_numbers(s, lang), lang))
        return re.sub(r"\s+", " ", s).strip()

    a, b = norm(ref), norm(hyp)
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return round(d[len(b)] / max(1, len(a)), 4)


def choose_take(cands: list[dict], cfg: dict, rate: tuple[float, float] | None,
                floors: dict[str, float] | None = None) -> tuple[int, list[dict]]:
    """Best of N (pure). Each candidate holds measured values: ``cer``, ``syllables_per_sec``, ``f0_std_st``,
    ``between_pitch_std_st``, ``between_energy_std_db``. A take passes when its character error is at most
    ``pick.max_cer``, its rate lies in ``rate`` (N-2) and every measure in ``floors`` (the gating N-5 floors, as
    read, so a take just under a floor loses to takes that clear it) is at least its floor; among passing takes
    (else all) the highest score wins:
    the sum of each variation measure over its reference (``pick.weights`` / ``pick.refs``) minus the character
    error over its reference. Ties: the earlier take. Returns (index, rows with pass, score and reason)."""
    p = cfg["pick"]
    rows = []
    for i, c in enumerate(cands):
        why = []
        if c.get("cer") is None or c["cer"] > p["max_cer"]:
            why.append(f"character error {c.get('cer')} over {p['max_cer']}")
        r = c.get("syllables_per_sec")
        if rate and (r is None or not rate[0] - 1e-9 <= r <= rate[1] + 1e-9):
            why.append(f"rate {r} outside {rate[0]}-{rate[1]} syllables/s")
        for k, lo in (floors or {}).items():
            if c.get(k) is not None and c[k] < lo - 1e-9:
                why.append(f"{k} {c[k]} under {lo} (N-5)")
        score = 0.0
        for k, w in p["weights"].items():
            v = c.get(k)
            if v is not None:
                score += w * (v / p["refs"][k])
        rows.append({"take": i, "pass": not why, "score": round(score, 3), "reason": "; ".join(why) or "passes"})
    return rank(rows)[0], rows


def rank(rows: list[dict]) -> list[int]:
    """Take indices in pick order: passing takes first, then by score (higher first), then the earlier take."""
    return [r["take"] for r in sorted(rows, key=lambda r: (not r["pass"], -r["score"], r["take"]))]
