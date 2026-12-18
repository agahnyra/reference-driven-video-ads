"""F3x-4: a small curated SFX pack generated once through the fal client
(ElevenLabs sound effects), measured and selected in code. The procedural pack (sfx.py) stays the fallback.

- ``generate``: every candidate prompt of ``audio.json`` ``sfx_generation`` not yet in the manifest is generated,
  priced before the call (requested seconds × unit price) and stopped at the hard cap ``max_usd`` (whole run,
  manifest spend included). Files: ``audio_library/sfx_gen/``; manifest ``manifest.json`` with provider, endpoint,
  request id, prompt, cost, licence/terms note (R8, R9).
- ``prepare``: DC removed, leading silence trimmed, short fade-in, end fade, then the same level normalisation as
  the procedural pack (sfx.py ``normalise``), written as 48 kHz WAV.
- ``measure`` (pure): crest factor, spectral centroid (and its rise), attack time / onset sharpness, peak
  position, DC offset and edge clicks of the raw file.
- ``select`` (pure): role criteria from ``sfx_selection``; candidates that fail the hygiene gate (DC, clicks after
  preparation) are never chosen; per role the best ``keep`` by criteria met, then closeness to the role's target,
  and a reason is recorded for each choice."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from app.core import storage
from app.core.rules import load_settings

CODE_VERSION = "sfx_library@1.0"
DIR = "audio_library/sfx_gen"
SR = 48000


def _cfg() -> dict:
    return load_settings("audio").get("sfx_generation")


def manifest_path() -> Path:
    return storage.abspath(f"{DIR}/manifest.json")


def load_manifest() -> dict:
    p = manifest_path()
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"code": CODE_VERSION, "candidates": {}, "selection": None, "spent_usd": 0.0}


def save_manifest(m: dict) -> None:
    p = manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def cand_id(role: str, prompt: str, dur: float, infl: float) -> str:
    return f"{role}_" + hashlib.sha1(f"{role}|{prompt}|{dur}|{infl}".encode()).hexdigest()[:8]


# ----------------------------------------------------------------------------- generation (paid, capped)
def generate(dry_run: bool = False) -> dict:
    """Generate the missing candidates within the cap. Returns {"generated", "skipped", "spent_usd", "planned_usd"}."""
    from app.core.fal import get_fal

    c = _cfg()
    m = load_manifest()
    todo = []
    for role, items in c["candidates"].items():
        for it in items:
            cid = cand_id(role, it["prompt"], it["sec"], c["prompt_influence"])
            if cid not in m["candidates"]:
                todo.append((cid, role, it))
    planned = round(sum(it["sec"] * c["usd_per_sec"] for _, _, it in todo), 4)
    out = {"generated": [], "skipped": [], "spent_usd": m["spent_usd"], "planned_usd": planned}
    if dry_run:
        return out
    fal = get_fal()
    for cid, role, it in todo:
        est = round(it["sec"] * c["usd_per_sec"], 4)
        if m["spent_usd"] + est > c["max_usd"] + 1e-9:
            out["skipped"].append({"id": cid, "reason": f"cap ${c['max_usd']:.2f} (spent ${m['spent_usd']:.4f})"})
            continue
        args = {"text": it["prompt"], "duration_seconds": it["sec"], "prompt_influence": c["prompt_influence"],
                "output_format": c["output_format"]}
        res = fal.run(c["endpoint"], args, task="sfx_generation", download_dir=DIR)
        m["spent_usd"] = round(m["spent_usd"] + est, 4)
        raw = res.files[0].local_path if res.files else None
        m["candidates"][cid] = {"role": role, "prompt": it["prompt"], "sec": it["sec"], "raw": raw,
                                "provider": "fal", "endpoint": c["endpoint"], "request_id": res.request_id,
                                "model_version": res.model_version, "cost_usd": est,
                                "price_source": c["price_source"], "license": "generated",
                                "terms": c["terms"]}
        save_manifest(m)
        out["generated"].append(cid)
    out["spent_usd"] = m["spent_usd"]
    return out


# ----------------------------------------------------------------------------- audio helpers
def read_audio(path: Path) -> np.ndarray:
    """Any file → float stereo (n, 2) at 48 kHz via FFmpeg."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2).astype(np.float64)


def _env_db(mono: np.ndarray, win: int) -> np.ndarray:
    n = len(mono) // win
    if n == 0:
        return np.array([-120.0])
    frames = mono[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


def measure(x: np.ndarray, sr: int = SR, attack_within_db: float = 6.0, edge_ms: float = 0.5) -> dict:
    """Measurements of one sound (pure). Times in seconds, levels in dB. ``attack_ms``: from the start of the active
    part (40 dB under the loudest 5 ms) to the first 5 ms within ``attack_within_db`` of it (onset sharpness: an
    impact's transient counts, not its later boom maximum). Edges: the loudest sample in the first/last ``edge_ms``
    re the peak (a sound that starts or stops at full level clicks). ``click_db``: the largest sample-to-sample step
    over the 99.5th percentile step (a single-sample glitch stands out by 30 dB or more; sharp musical transients
    stay under about 15 dB)."""
    mono = x.mean(axis=1)
    peak = float(np.abs(mono).max()) + 1e-12
    rms = float(np.sqrt(np.mean(mono ** 2))) + 1e-12
    win = int(0.005 * sr)
    env = _env_db(mono, win)
    top = float(env.max())
    active = np.where(env > top - 40)[0]
    a0, a1 = (int(active[0]), int(active[-1])) if len(active) else (0, len(env) - 1)
    ipk = int(np.argmax(env))
    first = int(np.argmax(env[a0:] >= top - attack_within_db)) + a0
    attack = (first - a0) * win / sr
    slope = float(np.max(np.diff(env[a0: ipk + 1]))) if ipk > a0 else float(top - env[max(0, a0 - 1)])
    # spectral centroid over the active part, and its rise (last third vs first third)
    seg = mono[a0 * win: (a1 + 1) * win]

    def centroid(s: np.ndarray) -> float:
        if len(s) < 256:
            return 0.0
        f = np.fft.rfftfreq(len(s), 1 / sr)
        mag = np.abs(np.fft.rfft(s * np.hanning(len(s))))
        return float((f * mag).sum() / (mag.sum() + 1e-12))

    thirds = np.array_split(seg, 3) if len(seg) >= 768 else [seg, seg, seg]
    edge = max(1, int(edge_ms / 1000 * sr))
    step = np.abs(np.diff(mono))
    click = 20 * math.log10(float(step.max()) / (float(np.percentile(step, 99.5)) + 1e-12)) if len(step) else 0.0
    return {
        "click_db": round(click, 1),
        "duration": round(len(mono) / sr, 3), "active_sec": round((a1 - a0 + 1) * win / sr, 3),
        "crest_db": round(20 * math.log10(peak / rms), 2),
        "centroid_hz": round(centroid(seg), 1),
        "centroid_rise": round(centroid(thirds[2]) / (centroid(thirds[0]) + 1e-9), 3),
        "attack_ms": round(attack * 1000, 1), "onset_slope_db": round(slope, 1),
        "peak_share": round((ipk - a0) / max(1, a1 - a0), 3), "peak_sec": round(ipk * win / sr, 3),
        "dc_share": round(abs(float(mono.mean())) / peak, 5),
        "edge_start_db": round(20 * math.log10(float(np.abs(mono[:edge]).max()) / peak + 1e-12), 1),
        "edge_end_db": round(20 * math.log10(float(np.abs(mono[-edge:]).max()) / peak + 1e-12), 1),
    }


def prepare(x: np.ndarray, role: str, pack: dict, sr: int = SR) -> np.ndarray:
    """DC removed, leading silence trimmed (to ``trim_db`` under the peak, minus a short pre-roll; a riser keeps its
    swell), trailing silence trimmed, fades, level-normalised like the procedural pack."""
    from app.p4_planning.audio.sfx import end_fade, normalise

    c = _cfg()["prepare"]
    x = x - x.mean(axis=0, keepdims=True)
    mono = np.abs(x).max(axis=1)
    peak = float(mono.max()) + 1e-12
    loud = np.where(mono > peak * 10 ** (c["trim_db"].get(role, c["trim_db"]["default"]) / 20))[0]
    if len(loud):
        a = max(0, int(loud[0]) - int(c["pre_roll_ms"] / 1000 * sr))
        b = min(len(x), int(loud[-1]) + int(c["tail_ms"] / 1000 * sr))
        x = x[a:b]
    k = max(1, int(c["fade_in_ms"] / 1000 * sr))
    x = x.copy()
    x[:k] *= np.linspace(0, 1, k)[:, None]
    x = end_fade(x, sr, c["fade_out_ms"])
    nm = pack["normalise"]
    return normalise(x, sr, nm["rms_dbfs"], nm["peak_dbfs"], nm["window_sec"])


# ----------------------------------------------------------------------------- selection (pure)
def _crit(meas: dict, rules: dict) -> tuple[int, float, list[str]]:
    """Criteria met, distance to the role target, and the lines of the reason."""
    met, dist, why = 0, 0.0, []
    for key, (lo, hi) in rules["ranges"].items():
        v = meas[key]
        ok = lo <= v <= hi
        met += ok
        why.append(f"{key} {v} {'in' if ok else 'outside'} [{lo}, {hi}]")
        mid, span = (lo + hi) / 2, max(1e-9, (hi - lo) / 2)
        dist += abs(v - mid) / span
    return met, dist, why


def hygiene(raw: dict, prepared: dict, gate: dict) -> tuple[list[str], list[str]]:
    """(blocking problems of the prepared sound, notes on the raw file)."""
    block = [f"{k.split('_')[1]} edge at {prepared[k]} dB re peak (click)" for k in ("edge_start_db", "edge_end_db")
             if prepared[k] > gate["edge_db_max"]]
    if prepared["click_db"] > gate["click_db_max"]:
        block.append(f"click inside the sound ({prepared['click_db']} dB step)")
    if prepared["dc_share"] > gate["dc_share_max"]:
        block.append(f"DC offset {prepared['dc_share']} after preparation")
    notes = []
    if raw["dc_share"] > gate["dc_share_max"]:
        notes.append(f"raw DC offset {raw['dc_share']} removed")
    notes += [f"raw {k.split('_')[1]} edge {raw[k]} dB faded" for k in ("edge_start_db", "edge_end_db")
              if raw[k] > gate["edge_db_max"]]
    if raw["click_db"] > gate["click_db_max"]:
        notes.append(f"raw click {raw['click_db']} dB removed by the fade")
    return block, notes


def select(cands: dict, rules: dict) -> dict:
    """{role: [{"id", "reason", ...}]} — per role the ``keep`` best that pass the hygiene gate."""
    out = {}
    gate = rules["gate"]
    for role, rr in rules["roles"].items():
        pool = []
        for cid, c in cands.items():
            if c["role"] != role or "measure" not in c:
                continue
            block, h = hygiene(c["measure"]["raw"], c["measure"]["prepared"], gate)
            if block:
                continue
            met, dist, why = _crit(c["measure"]["prepared"], rr)
            if met < rr["min_met"]:
                continue
            pool.append((-met, dist, cid, why, h))
        pool.sort()
        out[role] = [{"id": cid, "criteria_met": -m, "of": len(rr["ranges"]), "distance": round(d, 3),
                      "reason": "; ".join(why + h)} for m, d, cid, why, h in pool[: rr["keep"]]]
    return out


# ----------------------------------------------------------------------------- build the curated pack
def build(db=None) -> dict:
    """Prepare and measure every generated candidate, select per role, write the prepared WAVs and the selection
    into the manifest. Returns the manifest."""
    from scipy.io import wavfile

    from app.p4_planning.audio.sfx import peak_offset

    pack = load_settings("audio").get("sfx_pack")
    rules = load_settings("audio").get("sfx_selection")
    m = load_manifest()
    for cid, c in m["candidates"].items():
        if not c.get("raw"):
            continue
        x = read_audio(storage.abspath(c["raw"]))
        y = prepare(x, c["role"], pack)
        rel = f"{DIR}/prepared/{cid}.wav"
        dst = storage.abspath(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(dst), SR, y.astype(np.float32))
        c["prepared"] = rel
        c["peak_sec"] = peak_offset(y, SR) if c["role"] != "riser" else round(len(y) / SR, 3)
        c["duration"] = round(len(y) / SR, 3)
        mk = rules["measure"]
        c["measure"] = {"raw": measure(x, SR, mk["attack_within_db"], mk["edge_ms"]),
                        "prepared": measure(y, SR, mk["attack_within_db"], mk["edge_ms"])}
    m["selection"] = {"code": CODE_VERSION, "rules_version": load_settings("audio").version,
                      "roles": select(m["candidates"], rules)}
    save_manifest(m)
    return m


def curated_sounds(exclude_terms: list[str] | tuple[str, ...] = ()) -> dict[str, list[dict]] | None:
    """Selected variants per role from the manifest ({role: [{"path", "peak_sec", "duration", "id", ...}]}), or None
    when there is no selection (the procedural pack is used). A variant whose generation prompt names one of
    ``exclude_terms`` (whole word, any case) is left out (e.g. no game UI sounds in a physical-product ad)."""
    m = load_manifest()
    sel = (m.get("selection") or {}).get("roles") or {}
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in exclude_terms) + r")\b", re.I) if exclude_terms else None
    out: dict[str, list[dict]] = {}
    for role, picks in sel.items():
        vs = []
        for p in picks:
            c = m["candidates"].get(p["id"]) or {}
            if pat is not None and pat.search(c.get("prompt") or ""):
                continue
            if c.get("prepared") and storage.abspath(c["prepared"]).exists():
                vs.append({"id": p["id"], "path": storage.abspath(c["prepared"]), "rel": c["prepared"],
                           "peak_sec": c["peak_sec"], "duration": c["duration"], "request_id": c["request_id"],
                           "endpoint": c["endpoint"], "terms": c["terms"]})
        if vs:
            out[role] = vs
    return out or None
