"""Set variety (Ç-92): the ads of one set must read as different videos.

Pure functions, one source for the planning set ledger (before render) and render QA PQ-17 (after render); the
limits are selection.json set_variety, each with its source.

- window: a slot's source interval (media_id, t0, t1, role) in media seconds; two windows are shared when they
  overlap by at least min_overlap_sec (clip ids are not enough: the clips of a one-video project are cuts of it);
- scene: a run of clips of one media in source order with the same observed signature (CLIP.tags product_in_use and
  the set of features_visible), continued across at most bridge_clips clips of another signature within
  bridge_gap_sec; analysis near-duplicate groups (L6) join their scenes. No new semantic field: it is derived from the
  tags analysis already stores;
- copy: normalised headlines (brand, product name, category noun and offer texts exempt) and the content words of
  the hook (hook headline and first sentence; stopwords per language exempt).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Window:
    media_id: int
    t0: float
    t1: float
    role: str = ""
    clip_id: int | None = None
    slot: int | None = None
    scene: int | None = None


@dataclass(frozen=True)
class SceneClip:
    clip_id: int
    media_id: int
    start: float
    end: float
    product_in_use: str | None = None
    features: tuple[str, ...] = ()
    dup_group: int | None = None


@dataclass
class AdRecord:
    """One ad of the set as the ledger and QA see it (plan_meta.set_ledger)."""
    plan_id: int
    windows: list[Window]
    concept: str | None = None
    lead_fact: str | None = None
    hook_headline: str | None = None
    first_sentence: str | None = None
    headlines: list[str] = field(default_factory=list)
    music_lane: dict | None = None
    voice: str | None = None
    sfx_profile: str | None = None
    copy_only: bool = False  # a delivered reference: counts for opening and copy, not for middle footage

    @property
    def opening(self) -> Window | None:
        return min(self.windows, key=lambda w: (w.slot if w.slot is not None else 0)) if self.windows else None


def who(plan_id: int) -> str:
    """How a sibling is named in notes and issues: a reserved opening (negative id, the clip id) or a plan."""
    return f"reserved opening clip {-plan_id}" if plan_id < 0 else f"plan {plan_id}"


def reserved_record(clip_id: int, media_id: int, start: float, end: float, scene: int | None) -> AdRecord:
    """A planned opening another ad of the set will take (PLAN request reserved_openings): one slot-0 window over
    the clip, counted like a delivered reference (copy_only: its opening scene and footage, not middle footage
    limits); plan id = -clip id."""
    return AdRecord(-clip_id, [Window(media_id, round(start, 3), round(end, 3), "hook", clip_id, 0, scene)],
                    copy_only=True)


# ----------------------------------------------------------------------------- windows
def overlap(a: Window, b: Window) -> float:
    """Seconds two windows share (0 for different media)."""
    if a.media_id != b.media_id:
        return 0.0
    return round(max(0.0, min(a.t1, b.t1) - max(a.t0, b.t0)), 3)  # milliseconds, as the plan stores times


def shared_windows(a: Sequence[Window], b: Sequence[Window], cfg: dict) -> list[tuple[Window, Window, float]]:
    """The window pairs of two ads that overlap by at least cfg['min_overlap_sec'] (each window of ``a`` counted
    once, with its largest overlap)."""
    out = []
    for wa in a:
        best = max(((wb, overlap(wa, wb)) for wb in b), key=lambda x: x[1], default=(None, 0.0))
        if best[0] is not None and best[1] >= cfg["min_overlap_sec"] - 1e-9:
            out.append((wa, best[0], round(best[1], 3)))
    return out


def source_overlap(a: Sequence[Window], b: Sequence[Window]) -> float:
    """Share of the shorter ad's footage seconds that the other ad also shows (same media, overlapping time)."""
    la, lb = sum(w.t1 - w.t0 for w in a), sum(w.t1 - w.t0 for w in b)
    short = min(la, lb)
    if short <= 0:
        return 0.0
    both = sum(overlap(wa, wb) for wa in a for wb in b)
    return round(min(1.0, both / short), 4)


def clip_share(a: Sequence[Window], b: Sequence[Window]) -> float:
    ca, cb = {w.clip_id for w in a if w.clip_id is not None}, {w.clip_id for w in b if w.clip_id is not None}
    short = min(len(ca), len(cb))
    return round(len(ca & cb) / short, 4) if short else 0.0


# ----------------------------------------------------------------------------- scenes
def signature(c: SceneClip) -> tuple:
    return (c.product_in_use == "yes", frozenset(c.features))


def scene_key(clips: Iterable[SceneClip], cfg: dict) -> dict[int, int]:
    """{clip_id: scene id}: runs of one media in source order with one signature, continued across at most
    cfg['bridge_clips'] clips of another signature within cfg['bridge_gap_sec']; near-duplicate groups join their
    scenes (the scene id is the smallest member's run index)."""
    cs = sorted(clips, key=lambda c: (c.media_id, c.start, c.clip_id))
    runs: list[list[SceneClip]] = []
    bridge, gap = int(cfg["bridge_clips"]), float(cfg["bridge_gap_sec"])
    for c in cs:
        hit = None
        for r in reversed(runs[-(bridge + 1):]):
            last = r[-1]
            if last.media_id == c.media_id and signature(last) == signature(c) and c.start - last.end <= gap + 1e-9:
                hit = r
                break
        if hit is not None:
            hit.append(c)
        else:
            runs.append([c])
    sid = {c.clip_id: k for k, r in enumerate(runs) for c in r}
    groups: dict[int, set[int]] = {}
    for c in cs:
        if c.dup_group is not None:
            groups.setdefault(c.dup_group, set()).add(sid[c.clip_id])
    for g in groups.values():
        m = min(g)
        for cid, s in sid.items():
            if s in g:
                sid[cid] = m
    return sid


# ----------------------------------------------------------------------------- copy
def norm(t: str | None) -> str:
    t = unicodedata.normalize("NFC", t or "").replace("İ", "i").replace("I", "ı").lower()
    t = re.sub(r"[^\w\s°]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def exempt_words(exempt: Iterable[str | None]) -> set[str]:
    return {w for e in exempt for w in norm(e).split()}


def content_words(text: str | None, stopwords: Iterable[str], exempt: Iterable[str | None] = ()) -> set[str]:
    stop = {norm(s) for s in stopwords} | exempt_words(exempt)
    return {w for w in norm(text).split() if w not in stop and not w.isdigit() and len(w) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    return round(len(a & b) / len(a | b), 4) if (a or b) else 0.0


def hook_words(ad: AdRecord, stopwords: Iterable[str], exempt: Iterable[str | None]) -> set[str]:
    return content_words(" ".join(x for x in (ad.hook_headline, ad.first_sentence) if x), stopwords, exempt)


def repeated_headlines(ads: Sequence[AdRecord], exempt: Iterable[str | None]) -> dict[str, list[int]]:
    """Normalised headlines that appear in two or more ads ({text: [plan ids]}); an exempt text (brand, product
    name, category noun, offer) does not count."""
    ex = {norm(e) for e in exempt if e}
    seen: dict[str, list[int]] = {}
    for ad in ads:
        for h in {norm(x) for x in ad.headlines if norm(x)}:
            if h not in ex:
                seen.setdefault(h, []).append(ad.plan_id)
    return {h: p for h, p in seen.items() if len(p) > 1}


# ----------------------------------------------------------------------------- frames (QA PQ-17 and pre-render)
def grid_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation of two grey grids (flat); 0 when either is flat."""
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (va * vb) ** 0.5


def dhash_bits(grid: Sequence[float], w: int) -> list[int]:
    """Difference hash of a grey grid ``w`` columns wide: 1 where a pixel is brighter than its right neighbour."""
    rows = [grid[i:i + w] for i in range(0, len(grid), w)]
    return [1 if r[k] > r[k + 1] else 0 for r in rows for k in range(w - 1)]


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(1 for x, y in zip(a, b, strict=True) if x != y)


# ----------------------------------------------------------------------------- the set report
def shared_scene_ok(oa: Window, ob: Window, cfg: dict, frames: Callable[[Window, Window], dict | None] | None
                    ) -> dict | None:
    """Apply set_variety.opening_scene_exception to two openings on one scene; the measurement, or None.

    A project with a single source video can hold fewer product-in-use scenes than ads. Two openings on one scene
    then pass only when their windows do not overlap and the frame comparison (``frames``: render PQ-17's
    opening_of / opening_pair on the two source windows) finds every probe row distinct at the same-scene
    threshold (corr < alike_open_corr and dHash > same_open_dhash). None when the exception does not apply."""
    ex = cfg.get("opening_scene_exception") or {}
    if not ex.get("enabled") or frames is None or overlap(oa, ob) >= cfg["min_overlap_sec"] - 1e-9:
        return None
    r = frames(oa, ob)
    if not r or not r.get("measured") or not r.get("corr"):
        return None
    ok = all(c < cfg["alike_open_corr"] - 1e-9 for c in r["corr"]) and all(
        d > cfg["same_open_dhash"] + 1e-9 for d in r["dhash"])
    return r if ok else None


def pair_issues(a: AdRecord, b: AdRecord, cfg: dict, scenes: dict[int, int] | None = None,
                stopwords: Iterable[str] = (), exempt: Iterable[str | None] = (),
                frames: Callable[[Window, Window], dict | None] | None = None) -> list[dict]:
    """The limits two ads of a set break ({part, detail}); ``b`` may be a delivered reference (copy_only).
    ``frames`` measures two opening windows (opening_scene_exception); without it a shared scene is an error."""
    out = []
    oa, ob = a.opening, b.opening
    if oa is not None and ob is not None:
        sa = oa.scene if oa.scene is not None else (scenes or {}).get(oa.clip_id)
        sb = ob.scene if ob.scene is not None else (scenes or {}).get(ob.clip_id)
        if sa is not None and sa == sb:
            ok = shared_scene_ok(oa, ob, cfg, frames)
            if ok is None:
                out.append({"part": "opening_scene",
                            "detail": f"both open on scene {sa} (clips {oa.clip_id}, {ob.clip_id})"})
            else:
                out.append({"part": "opening_scene_shared",
                            "detail": f"both open on scene {sa} (clips {oa.clip_id}, {ob.clip_id}), windows apart "
                                      f"and every frame row distinct (corr {ok['corr']}, dHash {ok['dhash']})"})
    for x, y in ((a, b), (b, a)):  # an opening window is shown in no sibling (a delivered ad: its opening only)
        ox, shown = x.opening, ([y.opening] if y.copy_only else y.windows)
        if ox is not None and any(w is not None and overlap(ox, w) >= cfg["min_overlap_sec"] - 1e-9 for w in shown):
            out.append({"part": "opening_window",
                        "detail": f"plan {x.plan_id}'s opening window is shown in plan {y.plan_id}"})
    ha, hb = hook_words(a, stopwords, exempt), hook_words(b, stopwords, exempt)
    wh, j = ha & hb, jaccard(ha, hb)
    if wh and (j > cfg["hook_jaccard_max"] + 1e-9 or cfg.get("hook_no_shared_word")):
        out.append({"part": "hook_copy", "detail": f"shared hook words {sorted(wh)} (Jaccard {j})"})
    if b.copy_only or a.copy_only:
        return out
    sw = shared_windows(a.windows, b.windows, cfg)
    if len(sw) > cfg["max_shared_windows"]:
        out.append({"part": "shared_windows", "detail": f"{len(sw)} shared windows > {cfg['max_shared_windows']}"})
    same_role = [(x.slot, y.slot, x.role) for x, y, _ in sw if x.role and x.role == y.role]
    if same_role:
        out.append({"part": "same_role", "detail": f"shared windows in the same role: {same_role}"})
    for role in cfg["role_overlap_roles"]:
        for x in (w for w in a.windows if w.role == role):
            for y in (w for w in b.windows if w.role == role):
                if overlap(x, y) > cfg["role_overlap_sec"] + 1e-9:
                    out.append({"part": "role_overlap", "detail": f"{role} windows overlap {overlap(x, y):.2f} s"})
    cs, so = clip_share(a.windows, b.windows), source_overlap(a.windows, b.windows)
    if cs > cfg["clip_share_max"] + 1e-9:
        out.append({"part": "clip_share", "detail": f"clip share {cs} > {cfg['clip_share_max']}"})
    if so > cfg["source_overlap_max"] + 1e-9:
        out.append({"part": "source_overlap", "detail": f"source overlap {so} > {cfg['source_overlap_max']}"})
    if a.concept and a.concept == b.concept:
        out.append({"part": "concept", "detail": f"both use concept {a.concept}"})
    if a.lead_fact and norm(a.lead_fact) == norm(b.lead_fact):
        out.append({"part": "lead_fact", "detail": f"both lead with '{a.lead_fact}'"})
    if a.music_lane and a.music_lane == b.music_lane:
        out.append({"part": "music_lane", "detail": f"same music lane {a.music_lane}"})
    return out


def ad_issues(a: AdRecord, cfg: dict, scenes: dict[int, int] | None = None) -> list[dict]:
    """Limits inside one ad: at most per_scene_max slots of one scene."""
    count: dict[int, int] = {}
    for w in a.windows:
        s = w.scene if w.scene is not None else (scenes or {}).get(w.clip_id)
        if s is not None:
            count[s] = count.get(s, 0) + 1
    over = {s: n for s, n in count.items() if n > cfg["per_scene_max"]}
    return [{"part": "per_scene", "detail": f"scene {s}: {n} slots > {cfg['per_scene_max']}"} for s, n in over.items()]


def set_issues(ads: Sequence[AdRecord], cfg: dict, scenes: dict[int, int] | None = None,
               stopwords: Iterable[str] = (), exempt: Iterable[str | None] = (),
               frames: Callable[[Window, Window], dict | None] | None = None) -> list[dict]:
    """Every limit the set breaks: per ad, per pair and across the set (headline repeats, voices)."""
    out = [{"plans": [a.plan_id], **x} for a in ads if not a.copy_only for x in ad_issues(a, cfg, scenes)]
    for i, a in enumerate(ads):
        for b in ads[i + 1:]:
            if a.copy_only and b.copy_only:
                continue
            out += [{"plans": [a.plan_id, b.plan_id], **x}
                    for x in pair_issues(a, b, cfg, scenes, stopwords, exempt, frames)]
    rep = repeated_headlines(ads, exempt)
    if len(rep) > cfg["max_repeated_headlines"]:
        out.append({"plans": sorted({p for v in rep.values() for p in v}), "part": "headlines",
                    "detail": f"{len(rep)} headlines repeat > {cfg['max_repeated_headlines']}: {sorted(rep)}"})
    voices: dict[str, list[int]] = {}
    for a in ads:
        if a.voice and not a.copy_only:
            voices.setdefault(a.voice, []).append(a.plan_id)
    for v, ps in voices.items():
        if len(ps) > cfg["max_ads_per_voice"]:
            out.append({"plans": ps, "part": "voice",
                        "detail": f"voice {v} in {len(ps)} ads > {cfg['max_ads_per_voice']}"})
    return out


# ----------------------------------------------------------------------------- script density
def stop_counts(text: str | None) -> tuple[int, int]:
    """(sentence stops, commas) of a narration: . ! ? end a sentence (an ellipsis counts once); , and ; are clause
    marks."""
    t = re.sub(r"\.{2,}|…", ".", text or "")
    return len(re.findall(r"[.!?]+", t)), len(re.findall(r"[,;]", t))


def density_issues(text: str | None, lang: str | None, syllables: int, cfg: dict) -> list[dict]:
    """set_variety.script_density: a narration with more stops per syllable than the voice-probe calibration text
    (scaled to its length) reads slower than the voices were measured at; a warning, before audio builds."""
    rule = (cfg.get("script_density") or {}).get(lang or "")
    if not rule or syllables <= 0:
        return []
    scale = syllables / rule["per_syllables"]
    stops, commas = stop_counts(text)
    out = []
    if stops > rule["max_sentence_stops"] * scale + 1e-9:
        out.append({"part": "script_density", "detail": f"{stops} sentence stops in {syllables} syllables > "
                    f"{rule['max_sentence_stops']} per {rule['per_syllables']}"})
    if commas > rule["max_commas"] * scale + 1e-9:
        out.append({"part": "script_density", "detail": f"{commas} commas in {syllables} syllables > "
                    f"{rule['max_commas']} per {rule['per_syllables']}"})
    return out


def join_hint(texts: list[str], need: int, join: str = "") -> str:
    """Which sentences to join to drop ``need`` stops (manager decision, plan 181: generic advice was
    ignored for two rounds): the shortest neighbouring pairs whose first sentence ends on a stop, the call to action
    (the last sentence) aside, without reusing a sentence."""
    ends = [i for i in range(len(texts) - 2) if re.search(r"[.!?…]\s*$", texts[i].strip())]
    used, picks = set(), []
    for i in sorted(ends, key=lambda k: (len(texts[k].split()) + len(texts[k + 1].split()), k)):
        if len(picks) == need:
            break
        if i not in used and i + 1 not in used:
            picks.append(i)
            used |= {i, i + 1}
    if not picks:
        return ""
    return ": join " + ", and ".join(f"sentences {i + 1} and {i + 2}" for i in sorted(picks)) + \
        f" (end the first without a stop and carry on with a connector{join})"


def density_errors(texts: list[str], lang: str | None, syllables: int, cfg: dict, join: str = "") -> list[str]:
    """Narration errors from script_density with enforce, before audio, for the correction round and a UC12 edit.

    Stops and commas are scaled to the script's syllables (the N-2 counter) and never go below min_allowed_stops /
    min_allowed_commas. At most max_questions questions, only in the first sentence (questions_only_hook), and at
    most max_colons colons."""
    rule = (cfg.get("script_density") or {}).get((lang or "")[:2])
    if not rule or rule.get("enforce") != "narration" or syllables <= 0:
        return []
    scale = syllables / rule["per_syllables"]
    joined = " ".join(t.strip() for t in texts)
    stops, commas = stop_counts(joined)
    max_stops = int(max(rule.get("min_allowed_stops", 0), rule["max_sentence_stops"] * scale) + 1e-9)
    max_commas = int(max(rule.get("min_allowed_commas", 0), rule["max_commas"] * scale) + 1e-9)
    out = []
    if stops > max_stops:
        out.append(f"the script has {stops} sentence stops in {syllables} syllables; at most {max_stops} (it reads "
                   "as separate fragments): join sentences into plain flowing ones, a sentence may run on over the "
                   "next slot's start without a stop" + join_hint(texts, stops - max_stops, join))
    if commas > max_commas:
        out.append(f"the script has {commas} commas; at most {max_commas}: use 'and' or a new plain sentence "
                   "instead of comma lists")
    qs = [i + 1 for i, t in enumerate(texts) if "?" in t]
    if len(qs) > rule.get("max_questions", len(qs)) or (rule.get("questions_only_hook") and [q for q in qs if q > 1]):
        out.append(f"questions in sentence(s) {qs}: at most {rule.get('max_questions')}"
                   + (", only in the hook sentence" if rule.get("questions_only_hook") else ""))
    colons = joined.count(":")
    if colons > rule.get("max_colons", colons):
        out.append(f"the script has {colons} colon(s); at most {rule.get('max_colons')}: say it as a plain sentence")
    return out


# ----------------------------------------------------------------------------- ledger records (audio set_voice, QA)
def ledger_of(meta: dict | None) -> dict | None:
    """The set ledger record a plan stores (plan_meta.set_ledger), or None."""
    return (meta or {}).get("set_ledger")


def record_of(plan_id: int, rec: dict, copy_only: bool = False) -> AdRecord:
    """An AdRecord from a stored ledger record (plan_meta.set_ledger)."""
    ws = [Window(int(w["media_id"]), float(w["t0"]), float(w["t1"]), w.get("role") or "", w.get("clip_id"),
                 w.get("slot"), w.get("scene")) for w in rec.get("windows") or []]
    return AdRecord(plan_id, ws, rec.get("concept"), rec.get("lead_fact"), rec.get("hook_headline"),
                    rec.get("first_sentence"), list(rec.get("headlines") or []),
                    rec.get("music_lane_used") or rec.get("music_lane"), rec.get("voice_used") or rec.get("voice"),
                    rec.get("sfx_profile_used") or rec.get("sfx_profile"), copy_only)


def siblings(plans: Iterable, label: str | None, exclude_plan_id: int | None = None) -> list[tuple[int, dict]]:
    """(plan id, ledger record) of the other plans of a set, in plan id order (the build order). ``plans`` are the
    project's plans (objects with plan_id and plan_meta); a plan of the set has the same hook_set label and a ledger
    (Plan.status is draft or approved; there is no rejected status to skip)."""
    out = []
    for p in sorted(plans, key=lambda p: p.plan_id):
        m = p.plan_meta or {}
        lab = (m.get("requested") or {}).get("hook_set") or (m.get("variant") or {}).get("hook_set")
        rec = ledger_of(m)
        if label and lab == label and rec and p.plan_id != exclude_plan_id:
            out.append((p.plan_id, rec))
    return out


# ----------------------------------------------------------------------------- from planning objects
def scene_clips(clips: Iterable) -> list[SceneClip]:
    """SceneClips from library clips (objects with clip_id, media_id, start, end, tags, dup_group): the observed
    in-use tag and the verified facts the clip visibly demonstrates (analysis clip_state)."""
    return [SceneClip(c.clip_id, c.media_id, float(c.start), float(c.end), (c.tags or {}).get("product_in_use"),
                      tuple(sorted((c.tags or {}).get("features_visible") or [])), getattr(c, "dup_group", None))
            for c in clips]


def windows_of(planned: Iterable, media_of: dict[int, int], scenes: dict[int, int] | None = None) -> list[Window]:
    """The source windows of planned slots (objects with index, role, clip_id, in_point, out_point)."""
    return [Window(int(media_of[p.clip_id]), round(float(p.in_point), 3), round(float(p.out_point), 3), p.role,
                   p.clip_id, p.index, (scenes or {}).get(p.clip_id)) for p in planned if p.clip_id in media_of]


def ledger_record(set_label: str | None, ad: AdRecord, delivered_refs: list[int] | None = None) -> dict:
    """plan_meta.set_ledger (R8): what selection saw of this ad. The audio module adds music_lane / voice /
    sfx_profile and their _used fields at build (audio set_voice)."""
    op = ad.opening
    w = [{"slot": x.slot, "role": x.role, "clip_id": x.clip_id, "media_id": x.media_id, "t0": x.t0, "t1": x.t1,
          "scene": x.scene} for x in ad.windows]
    return {"set": set_label, "concept": ad.concept, "lead_fact": ad.lead_fact,
            "opening": next((x for x in w if op is not None and x["slot"] == op.slot), None), "windows": w,
            "hook_headline": ad.hook_headline, "first_sentence": ad.first_sentence, "headlines": list(ad.headlines),
            "delivered_refs": list(delivered_refs or [])}
