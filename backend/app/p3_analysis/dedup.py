"""Near-duplicate candidate clips by perceptual hash (code, not the model).

Each clip gets a 64-bit DCT hash of a frame every ``step_sec`` (preprocess.json near_duplicate). Two clips are near
duplicates when they share footage: at the best time alignment of their frame sequences, at least
``min_shared_frames`` aligned frames and ``min_shared_share`` of the shorter clip's frames are within ``max_hamming``
bits. Aligning the sequences finds the same footage in clips with different in/out points, which comparing a few
frames at fixed shares of each clip misses. Groups are connected
components over the project's active clips. Stored per clip as CLIP.analysis_meta["phash"] = {"step", "frames"} and
analysis_meta["near_dup"] = {"group", "members"}; planning reads ``near_duplicate_groups`` so a plan does not use the
same picture twice.
"""
from __future__ import annotations

import logging

import numpy as np
from sqlalchemy import select

from app.core import storage
from app.core.rules import load_settings

log = logging.getLogger(__name__)


def dct_hash(g: np.ndarray) -> int:
    """64-bit perceptual hash of a luma image: 8x8 lowest DCT frequencies of a 32x32 resize vs their median."""
    import cv2

    small = cv2.resize(g.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small)[:8, :8].flatten()
    med = np.median(low[1:])  # the DC term carries only the brightness
    bits = 0
    for v in low:
        bits = (bits << 1) | int(v > med)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _bits(hexes: list[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def shared_frames(h1: list[str], h2: list[str], max_hamming: int) -> int:
    """Most aligned frame pairs within max_hamming over every time offset of the two sequences."""
    if not h1 or not h2:
        return 0
    x = _bits(h1)[:, None] ^ _bits(h2)[None, :]
    dist = np.unpackbits(x.view(np.uint8).reshape(len(h1), len(h2), 8), axis=2).sum(axis=2)
    match = (dist <= max_hamming).astype(np.int32)
    if not match.any():
        return 0
    return int(max(np.trace(match, offset=d) for d in range(-(len(h1) - 1), len(h2))))


def near_duplicate(h1: list[str], h2: list[str], cfg: dict) -> bool:
    n = shared_frames(h1, h2, cfg["max_hamming"])
    return n >= cfg["min_shared_frames"] and n >= cfg["min_shared_share"] * min(len(h1), len(h2))


def groups(hashes: dict[int, list[str]], cfg: dict) -> dict[int, list[int]]:
    """clip_id -> sorted members of its near-duplicate group (only clips with at least one near duplicate)."""
    ids = sorted(hashes)
    parent = {i: i for i in ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if find(a) != find(b) and near_duplicate(hashes[a], hashes[b], cfg):
                parent[find(a)] = find(b)
    comp: dict[int, list[int]] = {}
    for i in ids:
        comp.setdefault(find(i), []).append(i)
    return {i: members for members in comp.values() if len(members) > 1 for i in members}


def clip_hashes(proxy, start: float, end: float, step: float, max_frames: int) -> list[str]:
    """One hash every ``step`` seconds of the clip (at most max_frames, spread evenly), one ffmpeg read."""
    from app.p2_preprocess.clip_motion import read_luma

    dur = max(end - start, 0.05)
    fps = min(1.0 / step, max_frames / dur)
    return [f"{dct_hash(g):016x}" for g in read_luma(proxy, start, dur, fps, (128, 72))][:max_frames]


def hash_media_clips(db, media_id: int) -> int:
    """phash for the active clips of a media that do not have one (idempotent)."""
    from app.models import Clip, Media, Shot
    from app.p3_analysis.pipeline import is_superseded

    media = db.get(Media, media_id)
    cfg = load_settings("preprocess").get("near_duplicate")
    proxy = storage.abspath(media.proxy_path)
    n = 0
    for c in db.scalars(select(Clip).join(Shot).where(Shot.media_id == media_id)):
        meta = dict(c.analysis_meta or {})
        old = meta.get("phash")
        if is_superseded(c) or (isinstance(old, dict) and old.get("step") == cfg["step_sec"]):
            continue  # hashed with the current rules (a plain list is the old format and is hashed again)
        meta["phash"] = {"step": cfg["step_sec"],
                         "frames": clip_hashes(proxy, c.start_time, c.end_time, cfg["step_sec"], cfg["max_frames"])}
        c.analysis_meta = meta
        n += 1
    db.commit()
    return n


def update_project_groups(db, project_id: int) -> dict[int, list[int]]:
    """Recompute the near-duplicate groups of the project's active hashed clips and store them per clip."""
    from app.models import Clip, Media, Shot
    from app.p3_analysis.pipeline import is_superseded

    cfg = load_settings("preprocess")
    clips = [c for c in db.scalars(select(Clip).join(Shot).join(Media).where(Media.project_id == project_id))
             if not is_superseded(c) and isinstance((c.analysis_meta or {}).get("phash"), dict)]
    g = groups({c.clip_id: c.analysis_meta["phash"]["frames"] for c in clips}, cfg.get("near_duplicate"))
    for c in clips:
        meta = dict(c.analysis_meta)
        new = {"group": min(g[c.clip_id]), "members": g[c.clip_id],
               "rules": f"preprocess@{cfg.version}"} if c.clip_id in g else None
        if meta.get("near_dup") != new:
            if new is None:
                meta.pop("near_dup", None)
            else:
                meta["near_dup"] = new
            c.analysis_meta = meta
    db.commit()
    return g


def near_duplicate_groups(db, project_id: int) -> dict[int, list[int]]:
    """For planning: clip_id -> members of its near-duplicate group, from the stored analysis_meta."""
    from app.models import Clip, Media, Shot

    out = {}
    for c in db.scalars(select(Clip).join(Shot).join(Media).where(Media.project_id == project_id)):
        nd = (c.analysis_meta or {}).get("near_dup")
        if nd:
            out[c.clip_id] = nd["members"]
    return out
