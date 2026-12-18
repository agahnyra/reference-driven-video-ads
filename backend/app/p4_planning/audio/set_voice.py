"""Set variety, audio side: the ads of one set must not sound identical.

Each ad of a set gets its own music lane (genre family, energy, BPM band), a voice from the tested pool (at most
``selection.json set_variety.max_ads_per_voice`` ads per voice, never under the script's read floor) and an SFX
profile. The lists live in ``audio.json set_variety_audio``; the planning ``set_variety`` settings point to them.
Planning picks the lane at template build, before ``grid.choose_grid`` (the lane's band is the grid's tempo range);
the audio build picks the voice and the SFX profile and writes what it used into ``plan_meta.set_ledger``
(``*_used``), which render QA PQ-17 reads. Without a set ledger nothing here runs (RQ2). Everything is pure except
``write_ledger``, ``plan_siblings`` and ``assign_at_build``."""
from __future__ import annotations

import statistics
from typing import Any

from app.core.rules import load_settings

VERSION = "set_voice@1.2"  # 1.1: the clamped band when no whole-beat tempo fits a band; 1.2: hint_honoured


def cfg() -> dict:
    return load_settings("audio").get("set_variety_audio")


def _get(rec: Any, key: str):
    """A sibling's field: an AdRecord attribute or a ledger dict (its ``*_used`` value first, else the plan)."""
    if isinstance(rec, dict):
        return rec.get(f"{key}_used") or rec.get(key)
    return getattr(rec, key, None)


# ----------------------------------------------------------------------------- music lane
def band_range(label: str, c: dict | None = None) -> tuple[float, float]:
    lo, hi = (c or cfg())["music_lane"]["bpm_bands"][label]
    return float(lo), float(hi)


def band_of(bpm: float | None, c: dict | None = None) -> str | None:
    """The band a tempo sits in (None: outside every band)."""
    if bpm is None:
        return None
    return next((k for k, (lo, hi) in (c or cfg())["music_lane"]["bpm_bands"].items() if lo <= bpm <= hi), None)


def lane_bands_for(slot_lengths: list[float], c: dict | None = None) -> list[str]:
    """The BPM bands a template's slots can sit on: the grid rule (``music_prompt.target_bpm``) puts the median slot
    on a whole number of beats (``music_generation.beats_per_cut``); a band is open when one of those tempos is inside
    it (the grid then takes it as ``cut_grid``, not clamped). No slots: every band. No whole-beat tempo inside any
    band (a median slot of about 1.5-1.7 s: 2 beats are under 80 BPM, 4 beats over 140, outside the global range
    too): the band of the tempo the grid clamps to with the global range (planned band = used band, same tempo)."""
    bands = (c or cfg())["music_lane"]["bpm_bands"]
    lengths = [x for x in slot_lengths if x > 0]
    if not lengths:
        return list(bands)
    g = load_settings("audio").get("music_generation")
    med = statistics.median(lengths)
    cands = [60.0 * k / med for k in g["beats_per_cut"]]
    ok = [b for b, (lo, hi) in bands.items() if any(lo <= x <= hi for x in cands)]
    if ok:
        return ok
    from app.p4_planning.audio import music_prompt

    bpm, _how = music_prompt.target_bpm(lengths, tuple(g["bpm_range"]), g["beats_per_cut"], g["bpm_preferred"])
    clamped = band_of(bpm, c)
    return [clamped] if clamped else []


def band_clamped(slot_lengths: list[float], c: dict | None = None) -> bool:
    """True when ``lane_bands_for`` fell back to the clamped tempo's band: no whole-beat tempo in any band and the
    grid clamps with the global range (a whole-beat tempo between two bands, e.g. 96 BPM, is not clamped: no band)."""
    from app.p4_planning.audio import music_prompt

    lengths = [x for x in slot_lengths if x > 0]
    if not lengths:
        return False
    g = load_settings("audio").get("music_generation")
    med = statistics.median(lengths)
    cands = [60.0 * k / med for k in g["beats_per_cut"]]
    if any(lo <= x <= hi for lo, hi in (c or cfg())["music_lane"]["bpm_bands"].values() for x in cands):
        return False
    _bpm, how = music_prompt.target_bpm(lengths, tuple(g["bpm_range"]), g["beats_per_cut"], g["bpm_preferred"])
    return how == "clamped"


def _hint_lane(hint: Any) -> dict:
    if isinstance(hint, str):
        return {"genre": hint}
    return dict(hint) if isinstance(hint, dict) else {}


def pick_lane(siblings: list | None, hint: Any, slot_lengths: list[float], c: dict | None = None) -> dict | None:
    """The music lane of one ad (pure). ``siblings``: the other ads of the set (AdRecords or ledger records, in build
    order); None (no set) returns None and the grid keeps its global range. The genre is the hint's when it is listed
    and unused in the set, else the first unused genre in list order (all used: the least used, first in list
    order); the energy and the band likewise, the band among ``lane_bands_for(slot_lengths)``. Returns {lane, hint,
    honoured, reason, bands_ok} (R8)."""
    if siblings is None:
        return None
    c = c or cfg()
    ml = c["music_lane"]
    lanes = [_get(s, "music_lane") or {} for s in siblings]
    h = _hint_lane(hint)

    def choose(options: list[str], key: str, want: str | None) -> tuple[str | None, str | None]:
        if not options:
            return None, f"no {key} fits"
        used = [ln.get(key) for ln in lanes]
        if want is not None:
            if want not in options:
                why = f"{key} hint '{want}' is not listed or not allowed"
            elif want in used:
                why = f"{key} hint '{want}' is already used in the set"
            else:
                return want, None
        else:
            why = None
        free = [o for o in options if o not in used]
        return (free[0] if free else min(options, key=lambda o: (used.count(o), options.index(o)))), why

    bands_ok = lane_bands_for(slot_lengths, c)
    genre, g_why = choose(list(ml["genres"]), "genre", h.get("genre"))
    energy, e_why = choose(list(ml["energy"]), "energy", h.get("energy"))
    band, b_why = choose(bands_ok, "bpm_band", h.get("bpm_band"))
    whys = [w for w in (g_why, e_why, b_why if h.get("bpm_band") or not bands_ok else None) if w]
    notes = list(whys)  # the clamp note goes to the reason only: it is not a hint refusal, so honoured stays true
    if band and band_clamped(slot_lengths, c):
        notes.append(f"bpm_band clamped: no whole-beat tempo in any band, {band} holds the clamped grid tempo")
    return {"lane": {"genre": genre, "energy": energy, "bpm_band": band}, "hint": h or None,
            "honoured": (not whys) if h else None, "reason": "; ".join(notes) or None, "bands_ok": bands_ok}


def lane_styles(lane: dict, c: dict | None = None) -> list[str]:
    ml = (c or cfg())["music_lane"]
    return list(ml["genres"].get(lane.get("genre") or "", {}).get("styles") or []) + list(
        ml["energy"].get(lane.get("energy") or "", {}).get("styles") or [])


def lane_prompt_line(lane: dict, c: dict | None = None) -> str:
    """The line added to the music prompt of a set ad (the model writes the description inside the lane)."""
    return ("Set variety (code decision): this ad's music lane is " + ", ".join(lane_styles(lane, c))
            + ". Write the whole description inside this genre and energy; do not use another genre.")


def lane_errors(answer: dict, lane: dict, c: dict | None = None) -> list[str]:
    """Correction errors for the music description of a set ad: the genre's first style word must be in it."""
    gs = (c or cfg())["music_lane"]["genres"].get(lane.get("genre") or "", {}).get("styles") or []
    if not gs:
        return []
    key = gs[0].lower()
    have = " | ".join(str(s).lower() for s in (answer.get("global_styles") or []))
    return [] if key in have else [f"global_styles must name this ad's genre '{gs[0]}' (set variety lane)"]


def apply_lane(answer: dict, lane: dict, max_styles: int, c: dict | None = None) -> dict:
    """The lane's style words first in global_styles (code decides), the model's after them, at most ``max_styles``."""
    words = lane_styles(lane, c)
    low = {w.lower() for w in words}
    rest = [s for s in answer.get("global_styles") or [] if str(s).lower() not in low]
    return {**answer, "global_styles": (words + rest)[:max_styles]}


# ----------------------------------------------------------------------------- voice
def pool(lang: str, c: dict | None = None) -> list[dict]:
    return list(((c or cfg())["voices"] or {}).get((lang or "")[:2]) or [])


def voice_pace(lang: str, voice: str | None, c: dict | None = None) -> float:
    """The voice's as-read rate against the control voice of the language
    (set_variety_audio voices[].pace, by id or name); 1.0 for the control voice, an unknown voice or none."""
    c = c or cfg()
    return next((float(v.get("pace") or 1.0) for v in pool(lang, c) if voice and voice in (v["voice"], v.get("name"))),
                1.0)


def read_floor(lang: str, voice: str | None = None, c: dict | None = None) -> float | None:
    """The as-read rate (syllables per second, pause-inclusive, the N-2 gate's counter) the control voice's estimate
    of a script must reach for ``voice`` to pass N-2: N-2 min (naturalness, by language) / the language's tempo_fit
    max_ratio / the voice's pace against the control voice x (1 + read_floor_margin). None: no N-2 floor."""
    from app.p4_planning.audio import delivery as dl
    from app.p4_planning.audio import naturalness as nat

    c = c or cfg()
    aud = load_settings("audio")
    lo = (nat.limits_for(aud.get("naturalness")["limits"], lang).get("syllables_per_sec") or {}).get("min")
    if lo is None:
        return None
    tf = dl.tempo_fit_for(aud.get("voiceover_delivery"), lang)
    ratio = float(tf.get("max_ratio") or 1.0) if tf.get("enabled") else 1.0
    pace = voice_pace(lang, voice, c)
    return round(lo / ratio / pace * (1.0 + float(c.get("read_floor_margin") or 0.0)), 3)


def _voice_key(v: str | None, lang: str, c: dict) -> str | None:
    """A pool entry's id for a voice named by id or by name (None: not in the pool)."""
    return next((p["voice"] for p in pool(lang, c) if v in (p["voice"], p.get("name"))), None)


def pick_voice(lang: str, siblings: list, hint: str | None, est_rate: float | None, max_per_voice: int,
               c: dict | None = None) -> dict:
    """The voice of one ad (pure): the hint first when it is in the pool, then the pool in order; a voice at
    ``max_per_voice`` ads of the set, or one whose read floor the script's estimate (``est_rate``, the control voice
    as read) does not reach, is skipped. No estimate: no floor skip (noted). Returns {voice, name, hint, honoured,
    skipped [{voice, reason}], reason}; voice None when every pool voice is skipped."""
    c = c or cfg()
    entries = pool(lang, c)
    counts: dict[str, int] = {}
    for s in siblings:
        k = _voice_key(_get(s, "voice"), lang, c)
        if k:
            counts[k] = counts.get(k, 0) + 1
    hk = _voice_key(hint, lang, c) if hint else None
    order = ([e for e in entries if e["voice"] == hk] + [e for e in entries if e["voice"] != hk]) if hk else entries
    skipped = []
    if hint and hk is None:
        skipped.append({"voice": hint, "reason": "hint is not in the pool"})
    for e in order:
        if counts.get(e["voice"], 0) >= max_per_voice:
            skipped.append({"voice": e.get("name") or e["voice"], "reason": f"already {max_per_voice} ads in the set"})
            continue
        fl = read_floor(lang, e["voice"], c) if est_rate is not None else None
        if fl is not None and est_rate < fl - 1e-9:
            skipped.append({"voice": e.get("name") or e["voice"],
                            "reason": f"script estimate {est_rate} under the read floor {fl}"})
            continue
        honoured = (e["voice"] == hk) if hint else None
        return {"voice": e["voice"], "name": e.get("name"), "hint": hint, "honoured": honoured, "skipped": skipped,
                "est_rate": est_rate, "read_floor": fl,
                "reason": None if est_rate is not None else "no estimate (set_ledger.est_read_rate): no floor check"}
    return {"voice": None, "name": None, "hint": hint, "honoured": False if hint else None, "skipped": skipped,
            "est_rate": est_rate, "reason": "every pool voice is skipped"}


# ----------------------------------------------------------------------------- SFX profile
def pick_sfx_profile(siblings: list, c: dict | None = None) -> dict:
    """The SFX profile of one ad (pure): the least used in the set, first in ``sfx_profile_order``; the variant
    offset is the ad's place in the set (its sibling count)."""
    c = c or cfg()
    order = list(c["sfx_profile_order"])
    used = [_get(s, "sfx_profile") for s in siblings]
    prof = min(order, key=lambda o: (used.count(o), order.index(o)))
    return {"profile": prof, "variant_offset": len(siblings)}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def profiled(sfx_cfg: dict, profile: str | None, variant_offset: int = 0, c: dict | None = None) -> dict:
    """``sfx_layer`` with a profile's overrides (nested dicts merged key by key) and the variant offset for
    ``variant_offset_sounds``. No profile: unchanged (RQ2)."""
    if not profile:
        return sfx_cfg
    c = c or cfg()
    out = _merge(sfx_cfg, c["sfx_profiles"].get(profile) or {})
    if variant_offset:
        out["variant_offset"] = {s: int(variant_offset) for s in c.get("variant_offset_sounds") or []}
    return out


# ----------------------------------------------------------------------------- plan state
def ledger(plan) -> dict | None:
    led = (plan.plan_meta or {}).get("set_ledger")
    return led if isinstance(led, dict) and led.get("set") else None


def write_ledger(plan, **kv) -> None:
    m = dict(plan.plan_meta or {})
    m["set_ledger"] = {**(m.get("set_ledger") or {}), **kv}
    plan.plan_meta = m


def plan_siblings(db, plan) -> list[dict]:
    """The other ads of the plan's set as ledger records, in build order (as planning ``set_variety.siblings``)."""
    from sqlalchemy import select

    from app.models import Brief, Plan
    from app.p4_planning import set_variety as sv

    led = ledger(plan)
    if led is None:
        return []
    project_id = db.get(Brief, plan.brief_id).project_id
    plans = db.scalars(select(Plan).join(Brief, Brief.brief_id == Plan.brief_id)
                       .where(Brief.project_id == project_id)).all()
    return [rec for _, rec in sv.siblings(plans, led["set"], exclude_plan_id=plan.plan_id)]


def assign_at_build(db, plan, lang: str, user_id: int | None = None) -> dict | None:
    """At audio build: the voice and the SFX profile of a set ad, kept once chosen (a rebuild keeps them), written
    into ``set_ledger`` (planned and ``_used``) and the change log. None without a set ledger (RQ2)."""
    from app.p4_planning.audio.service import _log

    led = ledger(plan)
    if led is None:
        return None
    c = cfg()
    out: dict = {}
    sibs = None
    if not led.get("voice_used"):
        sibs = plan_siblings(db, plan)
        req = (plan.plan_meta or {}).get("requested") or {}
        sv_cfg = load_settings("selection").get("set_variety")
        pv = pick_voice(lang, sibs, req.get("voice_hint"), led.get("est_read_rate"),
                        int(sv_cfg["max_ads_per_voice"]), c)
        if pv["voice"]:
            write_ledger(plan, voice=pv["voice"], voice_used=pv["voice"], voice_hint=pv["hint"],
                         hint_honoured={**(led.get("hint_honoured") or {}), "voice": pv["honoured"]})
        _log(plan, user_id, "set_voice", **{k: v for k, v in pv.items() if v is not None})
        out["voice"] = pv
    if not led.get("sfx_profile_used"):
        sibs = plan_siblings(db, plan) if sibs is None else sibs
        sp = pick_sfx_profile(sibs, c)
        write_ledger(plan, sfx_profile=sp["profile"], sfx_profile_used=sp["profile"],
                     sfx_variant_offset=sp["variant_offset"])
        _log(plan, user_id, "set_sfx_profile", **sp)
        out["sfx_profile"] = sp
    led = ledger(plan) or {}
    out["voice_used"] = led.get("voice_used")
    return out
