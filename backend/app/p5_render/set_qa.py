"""PQ-17 set variety: the rendered ads of one set must read as different videos.

A set-level check next to PQ-14, run by ``python -m app.p5_render.qa`` on several creatives.

The limits are selection.json set_variety, judged with the pure module p4_planning/set_variety.py (one source for
the ledger before render and for this check after it). qa.json pq17_set_variety holds only the measurement method
of the one part planning cannot see: the rendered opening frames.

What QA judges is what was rendered:
- windows: each slot's rendered source window (render_in to render_out, which carry the retime), cut where the end
  card covers it (``shown_window``);
- scenes: the ids planning recorded in plan_meta.set_ledger, recomputed from today's tags with set_variety.scene_key
  (a difference is information only: tags can change after planning);
- copy: the rendered headlines (slot 1's is the hook headline) and the first sentence of the stored narration;
- concept and lead fact: the ledger;
- music lane, voice and sfx profile: what audio recorded it used (set_ledger music_lane_used / voice_used /
  sfx_profile_used), the voice also from the edit report's voiceover source;
- music file reuse: the edit report's music source;
- openings: grey grids of the rendered footage rows at qa.json pq17_set_variety probe_sec.

A creative of a set (its plan has a request hook_set label) without plan_meta.set_ledger is missing, which blocks the
set. A plan with no set label has no set: PQ-17 is not applicable to it. An empty delivered_refs list means no
reference ads.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.p4_planning import set_variety as sv
from app.p4_planning.rules import retried

PART_ERROR = "error"
PART_INFO = "info"  # e.g. opening_scene_shared


# ---------------------------------------------------------------------------------------------------------------
# pure: windows and records
# ---------------------------------------------------------------------------------------------------------------
def shown_window(slot: dict, card_start: float | None) -> tuple[float, float] | None:
    """The source seconds a rendered slot shows: render_in to render_out (the retimed cut), cut where the end card
    starts; a retimed slot's source is scaled by its source-per-output rate (render span / output span). None when
    the slot is wholly under the card or has no rendered window."""
    try:
        r0, r1 = float(slot["render_in"]), float(slot["render_out"])
        o0, o1 = float(slot["output_in"]), float(slot["output_out"])
    except (KeyError, TypeError):
        return None
    if card_start is None or card_start >= o1 - 1e-9:
        return round(r0, 3), round(r1, 3)
    if card_start <= o0 + 1e-9 or o1 <= o0:
        return None
    rate = (r1 - r0) / (o1 - o0)
    return round(r0, 3), round(r0 + (card_start - o0) * rate, 3)


def ledger_scenes(ledger: dict | None) -> dict[int, int]:
    """{clip_id: scene} as the ledger recorded them."""
    out: dict[int, int] = {}
    for w in (ledger or {}).get("windows") or []:
        if w.get("clip_id") is not None and w.get("scene") is not None:
            out[int(w["clip_id"])] = int(w["scene"])
    return out


def voice_of_report(rep: dict) -> str | None:
    """The voice id of the rendered voiceover: the source 'fal:<voice>:<model>' of its audio item."""
    for it in (rep.get("audio") or {}).get("items") or []:
        if (it.get("kind") or it.get("type")) == "voiceover" and isinstance(it.get("source"), str):
            parts = it["source"].split(":")
            return parts[1] if len(parts) >= 3 and parts[0] == "fal" else it["source"]
    return None


def music_of_report(rep: dict) -> str | None:
    """The music file the render used: its fal generation source or its audio file id."""
    for it in (rep.get("audio") or {}).get("items") or []:
        if (it.get("kind") or it.get("type")) == "music":
            if it.get("source"):
                return str(it["source"])
            if it.get("audio_file_id") is not None:
                return f"audio_file:{it['audio_file_id']}"
    return None


def rendered_ad(plan_id: int, rep: dict, ledger: dict, card_start: float | None, scenes: dict[int, int],
                first_sentence: str | None) -> sv.AdRecord:
    """The ad as rendered: windows from the edit report, scenes from the ledger (else recomputed), copy from the
    drawn headlines and the narration, concept / lead fact / lane / voice / sfx from the ledger (the values audio
    reports as used come first)."""
    by_ledger = ledger_scenes(ledger)
    ws = []
    for k, s in enumerate(rep.get("slots") or []):
        win = shown_window(s, card_start)
        if win is None or s.get("media_id") is None:
            continue
        cid = s.get("clip_id")
        sc = by_ledger.get(cid, scenes.get(cid)) if cid is not None else None
        ws.append(sv.Window(int(s["media_id"]), win[0], win[1], s.get("role") or "", cid, k, sc))
    heads = [str(s["on_screen_text"]) for s in rep.get("slots") or [] if s.get("on_screen_text")]
    slots = rep.get("slots") or []
    return sv.AdRecord(plan_id, ws, ledger.get("concept"), ledger.get("lead_fact"),
                       (slots[0].get("on_screen_text") if slots else None), first_sentence, heads,
                       ledger.get("music_lane_used") or None, ledger.get("voice_used") or voice_of_report(rep),
                       ledger.get("sfx_profile_used") or None)


def scene_mismatch(ledger: dict, scenes: dict[int, int]) -> list[dict]:
    """Clips whose recorded scene differs from today's scene key (information: tags can change after planning)."""
    rec = ledger_scenes(ledger)
    return [{"clip_id": c, "ledger": s, "now": scenes.get(c)} for c, s in sorted(rec.items()) if scenes.get(c) != s]


def planned_vs_used(ledger: dict) -> dict[str, dict]:
    """What planning planned against what audio used (information unless the used value breaks a limit)."""
    out = {}
    for k in ("music_lane", "voice", "sfx_profile"):
        p, u = ledger.get(k), ledger.get(f"{k}_used")
        if p is not None and u is not None and p != u:
            out[k] = {"planned": p, "used": u}
    return out


# ---------------------------------------------------------------------------------------------------------------
# pure: opening frames
# ---------------------------------------------------------------------------------------------------------------
def grid_of(grey: np.ndarray, cols: int, rows: int) -> list[float]:
    """Mean grey of a rows x cols grid over a 2-D image (row-major, flat)."""
    out = []
    for band in np.array_split(np.asarray(grey, np.float64), rows, axis=0):
        for cell in np.array_split(band, cols, axis=1):
            out.append(float(cell.mean()) if cell.size else 0.0)
    return out


@dataclass
class Opening:
    """The rendered opening of one ad: per probe time, the correlation grid and the dHash grid."""
    plan_id: int
    corr: list[list[float]] = field(default_factory=list)
    dhash: list[list[int]] = field(default_factory=list)
    times: list[float] = field(default_factory=list)


def opening_of(plan_id: int, greys: list[tuple[float, np.ndarray]], m: dict) -> Opening:
    """Opening grids from the grey footage rows at each probe time (qa.json pq17_set_variety corr_grid / dhash_grid,
    [cols, rows])."""
    cc, cr = m["corr_grid"]
    hc, hr = m["dhash_grid"]
    op = Opening(plan_id)
    for t, g in greys:
        op.times.append(t)
        op.corr.append(grid_of(g, cc, cr))
        op.dhash.append(sv.dhash_bits(grid_of(g, hc, hr), hc))
    return op


def opening_verdict(mean_corr: float, mean_dhash: float, sc: dict) -> str | None:
    """'same shot' when corr >= same_open_corr or dHash <= same_open_dhash; 'alike' (another clip of the same
    scene) when corr >= alike_open_corr; None for different openings (selection.json set_variety)."""
    if mean_corr >= sc["same_open_corr"] - 1e-9 or mean_dhash <= sc["same_open_dhash"] + 1e-9:
        return "same shot"
    return "alike" if mean_corr >= sc["alike_open_corr"] - 1e-9 else None


def opening_pair(a: Opening, b: Opening, sc: dict) -> dict:
    """Two rendered openings: mean grid correlation and mean dHash over the probe times both have. Same shot when
    corr >= same_open_corr or dHash <= same_open_dhash; alike (another clip of the same scene) when corr >=
    alike_open_corr. Either verdict fails an opening."""
    n = min(len(a.corr), len(b.corr))
    if n == 0:
        return {"plans": [a.plan_id, b.plan_id], "measured": False}
    corr = [round(sv.grid_corr(a.corr[i], b.corr[i]), 3) for i in range(n)]
    dh = [sv.hamming(a.dhash[i], b.dhash[i]) for i in range(n)]
    mc, md = round(sum(corr) / n, 3), round(sum(dh) / n, 2)
    return {"plans": [a.plan_id, b.plan_id], "measured": True, "corr": corr, "dhash": dh, "mean_corr": mc,
            "mean_dhash": md, "verdict": opening_verdict(mc, md, sc)}


# ---------------------------------------------------------------------------------------------------------------
# pure: the set check
# ---------------------------------------------------------------------------------------------------------------
def _ok(flag: bool, **d: Any) -> dict:
    return {"pass": bool(flag), **d}


def _missing(what: str, **d: Any) -> dict:
    return {"pass": None, "why": f"missing: {what}", "missing": True, **d}


@dataclass
class SetEntry:
    """One rendered creative of a set, with what QA read for it."""
    creative_id: int
    plan_id: int
    ad: sv.AdRecord | None  # None: the plan has a set label but no ledger
    ledger: dict | None
    music_source: str | None = None
    report_voice: str | None = None
    opening: Opening | None = None
    scene_mismatch: list[dict] = field(default_factory=list)


def rendered_frames(entries: list[SetEntry], sc: dict) -> Callable[[sv.Window, sv.Window], dict | None]:
    """Answer the set_variety frame comparison of two opening windows from the rendered openings.

    This backs selection.json opening_scene_exception. Each ad's opening window (the AdRecord.opening object) maps
    to its rendered Opening and the pair is measured with ``opening_pair``, the measure the opening_frames part
    uses, so the set_variety and opening_frames parts judge the same frames. A delivered reference has no rendered
    opening in this run: None, and its shared scene stays an error."""
    by_win = {id(e.ad.opening): e.opening for e in entries
              if e.ad is not None and e.ad.opening is not None and e.opening is not None}

    def frames(a: sv.Window, b: sv.Window) -> dict | None:
        oa, ob = by_win.get(id(a)), by_win.get(id(b))
        return None if oa is None or ob is None else opening_pair(oa, ob, sc)

    return frames


def pq17_parts(entries: list[SetEntry], refs: list[sv.AdRecord], sc: dict, scenes: dict[int, int],
               stopwords: list[str], exempt: list[str]) -> dict[str, dict]:
    """The parts of PQ-17 for one set (pure): the set_variety limits on the rendered ads, the rendered
    openings, the music file and genre, and what is recorded as information."""
    parts: dict[str, dict] = {}
    no_ledger = [e.creative_id for e in entries if e.ad is None]
    if no_ledger:
        parts["ledger"] = _missing(f"plan_meta.set_ledger on creatives {no_ledger}")
    ads = [e.ad for e in entries if e.ad is not None]
    if len(ads) + len(refs) < 2:  # nothing to compare: the parts are not applicable, a missing ledger still holds
        parts["set_variety"] = {"pass": None, "why": f"{len(ads)} ad(s) with a ledger and {len(refs)} reference(s)"}
        return parts
    cid_of = {e.plan_id: e.creative_id for e in entries}
    rows = sv.set_issues([*ads, *refs], sc, scenes, stopwords, exempt, rendered_frames(entries, sc))
    errs, warns, notes = [], [], []
    for r in rows:
        lvl = sc["levels"].get(r["part"], sc["levels"]["default"])
        row = {**r, "creatives": [cid_of.get(p) for p in r["plans"]]}
        # Retried levels (selection.json issue_levels.retried) fail the part; whether a failed PQ-17 holds the set
        # is decided by qa.json advisory.
        (errs if retried(lvl) else notes if lvl == PART_INFO else warns).append(row)
    parts["set_variety"] = _ok(not errs, issues=errs, warnings=warns, info=notes, ads=[a.plan_id for a in ads],
                               refs=[a.plan_id for a in refs])
    # the rendered openings (frame measure): both rules must pass, the scene key above and this
    ops = [e.opening for e in entries if e.opening is not None]
    if len(ops) < len([e for e in entries if e.ad is not None]):
        parts["opening_frames"] = _missing("rendered opening frames of creatives "
                                           f"{[e.creative_id for e in entries if e.opening is None]}")
    else:
        pairs = [opening_pair(a, b, sc) for i, a in enumerate(ops) for b in ops[i + 1:]]
        bad = [p for p in pairs if p.get("verdict")]
        parts["opening_frames"] = _ok(not bad, failing=bad, pairs=pairs)
    # music: the same file in two ads fails; the same genre family fails, the same energy and BPM band warns
    src: dict[str, list[int]] = {}
    for e in entries:
        if e.music_source:
            src.setdefault(e.music_source, []).append(e.creative_id)
    parts["music_source"] = _ok(all(len(v) < 2 for v in src.values()),
                                shared={k: v for k, v in src.items() if len(v) > 1})
    lanes = {e.creative_id: e.ad.music_lane for e in entries if e.ad is not None}
    no_lane = [c for c, ln in lanes.items() if not ln]
    if no_lane:
        parts["music_genre"] = _missing(f"set_ledger music_lane_used on creatives {no_lane}")
    else:
        cids = sorted(lanes)
        same_genre, same_feel = [], []
        for i, a in enumerate(cids):
            for b in cids[i + 1:]:
                la, lb = lanes[a], lanes[b]
                if la.get("genre") and la.get("genre") == lb.get("genre"):
                    same_genre.append({"creatives": [a, b], "genre": la["genre"]})
                elif (la.get("energy") and la.get("energy") == lb.get("energy") and la.get("bpm_band")
                      and la.get("bpm_band") == lb.get("bpm_band")):  # an unbanded tempo (None) matches nothing
                    same_feel.append({"creatives": [a, b], "energy": la.get("energy"), "bpm_band": la.get("bpm_band")})
        parts["music_genre"] = _ok(not same_genre, failing=same_genre, warnings=same_feel, lanes=lanes)
    no_voice = [e.creative_id for e in entries if e.ad is not None and not e.ad.voice]
    if no_voice:
        parts["voice"] = _missing(f"the voice used on creatives {no_voice}")
    parts["info"] = {
        "pass": None, "why": "information only",
        "sfx_profiles": {e.creative_id: e.ad.sfx_profile for e in entries if e.ad is not None},
        "voices": {e.creative_id: e.ad.voice for e in entries if e.ad is not None},
        "voice_report_differs": {e.creative_id: {"ledger": e.ad.voice, "report": e.report_voice} for e in entries
                                 if e.ad is not None and e.report_voice and e.ad.voice != e.report_voice},
        "planned_vs_used": {e.creative_id: d for e in entries if e.ledger and (d := planned_vs_used(e.ledger))},
        "scene_mismatch": {e.creative_id: e.scene_mismatch for e in entries if e.scene_mismatch},
    }
    return parts


def set_deliverable(releases: dict[int, dict], pq14: dict, pq17: dict, advisory: set[str] | None = None) -> dict:
    """SET DELIVERABLE: every creative's own release (N-12) and the set checks PQ-14 and PQ-17 pass; a PQ-17 that is
    not applicable (no set label in the run) does not hold the set, a missing part does. With an advisory set
    that names PQ-17, a failed or missing PQ-17 is listed under "advisory" and does not hold the set."""
    blocking = [f"c{c}" for c, r in sorted(releases.items()) if not r.get("deliverable")]
    if pq14.get("pass") is not True:
        blocking.append("PQ-14")
    pq17_open = pq17.get("pass") is False or (pq17.get("pass") is None and pq17.get("missing"))
    if pq17_open and "PQ-17" not in (advisory or ()):
        blocking.append("PQ-17")
    out = {"deliverable": not blocking, "blocking": blocking}
    if advisory is not None:
        out["advisory"] = ["PQ-17"] if pq17_open and "PQ-17" in advisory else []
    return out


# ---------------------------------------------------------------------------------------------------------------
# IO: the rendered openings and the set context
# ---------------------------------------------------------------------------------------------------------------
def opening_greys(path: str, rep: dict, m: dict) -> list[tuple[float, np.ndarray]]:
    """Grey footage rows of the rendered opening at each probe time inside slot 1: the picture rect without the
    progress bar, slot 1's headline layer and the caption block when a phrase shows (the PQ-15 row rule)."""
    from app.core.rules import load_settings
    from app.p5_render import qa as Q

    video = Q.probe(path)
    W, H, fps = video.width, video.height, video.fps
    slots = rep.get("slots") or []
    if not slots:
        return []
    end0 = float(slots[0]["output_out"])
    ec = Q.end_card_start(rep)
    lim = min(end0, ec) if ec is not None else end0
    times = [float(t) for t in m["probe_sec"] if float(t) < lim - 1.0 / fps]
    rect = Q.picture_rect(rep)
    top, height = rect if rect else (0, H)
    bar = ((rep.get("editing") or {}).get("edit") or {}).get("progress_bar") or {}
    box, until = bar.get("box_px"), float(bar.get("until") or 0.0)
    tl = Q.text_layer(slots[0])
    hbox = tl["layer"].get("box") if tl else None
    capb = Q.caption_block(rep, load_settings("qa").get("captions")["max_lines"])
    out: dict[float, np.ndarray] = {}
    want: dict[int, list[Callable[[np.ndarray], None]]] = {}
    for t in times:
        cut = ([(int(box[1]), int(box[3]))] if box and t < until else []) + (
            [(int(hbox[1]), int(hbox[3]))] if hbox else []) + Q.caption_rows_in(capb, t, t + 1.0 / fps)
        rows = Q.rows_without(top, top + height, cut)

        def fn(fr: np.ndarray, t: float = t, rows: np.ndarray = rows) -> None:
            out[t] = Q.gray(fr[rows]) if len(rows) >= 3 else Q.gray(fr[top:top + height])
        want.setdefault(min(max(0, int(round(t * fps))), max(0, int(video.duration * fps) - 1)), []).append(fn)
    for i, fr in Q.iter_frames(path, W, H, want):
        for fn in want[i]:
            fn(fr)
    return [(t, out[t]) for t in times if t in out]


def pq17_set(db, reports: dict[int, dict]) -> dict:
    """PQ-17 for the creatives of one QA run, by set (the plans' request hook_set label). Not applicable when no
    creative belongs to a set; one set's parts are prefixed with its label when the run holds several sets."""
    from app.core import storage
    from app.core.rules import load_settings
    from app.models import Brief, Creative, Plan
    from app.p4_planning import narration as nar
    from app.p4_planning.service import library_clips, set_context
    from app.p5_render import qa as Q

    sel = load_settings("selection")
    if "set_variety" not in sel.items:
        return {"pass": None, "why": "selection.json has no set_variety"}
    m = load_settings("qa").get("pq17_set_variety")
    sets: dict[str, dict] = {}
    for cid, rep in sorted(reports.items()):
        c = db.get(Creative, cid)
        plan = db.get(Plan, c.plan_id) if c is not None else None
        if plan is None:
            continue
        brief = db.get(Brief, plan.brief_id)
        sctx = set_context(db, brief, plan, library_clips(db, brief.project_id), sel)
        if sctx is None:
            continue
        s = sets.setdefault(sctx.label, {"sctx": sctx, "entries": [], "refs": {}})
        for r in sctx.siblings:
            if r.copy_only:
                s["refs"][r.plan_id] = r
        ledger = sv.ledger_of(plan.plan_meta)
        if ledger is None:
            s["entries"].append(SetEntry(cid, plan.plan_id, None, None))
            continue
        v = nar.stored(plan) or {}
        first = next((str(x.get("text") or "").strip() for x in v.get("sentences") or [] if x.get("text")), None)
        ad = rendered_ad(plan.plan_id, rep, ledger, Q.end_card_start(rep), sctx.scenes, first)
        path = str(storage.abspath(c.file_path))
        s["entries"].append(SetEntry(cid, plan.plan_id, ad, ledger, music_of_report(rep), voice_of_report(rep),
                                     opening_of(plan.plan_id, opening_greys(path, rep, m), m),
                                     scene_mismatch(ledger, sctx.scenes)))
    if not sets:
        return {"pass": None, "why": "no creative of the run belongs to a set (no request hook_set label)"}
    parts: dict[str, dict] = {}
    for label, s in sets.items():
        sctx = s["sctx"]
        if len(s["entries"]) + len(s["refs"]) < 2:
            parts[f"{label}"] = {"pass": None, "why": f"set {label}: one ad and no references in this run"}
            continue
        for k, p in pq17_parts(s["entries"], list(s["refs"].values()), sctx.cfg, sctx.scenes, sctx.stopwords,
                               sctx.exempt).items():
            parts[k if len(sets) == 1 else f"{label}.{k}"] = p
    return Q.combine(parts, sets={lab: [e.creative_id for e in s["entries"]] for lab, s in sets.items()})
