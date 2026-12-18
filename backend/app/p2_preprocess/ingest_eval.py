"""Score the long-footage ingest of a media against a synthetic ground truth (F3x-5 design, Gate 1).

Used by scripts/eval_synthetic_ingest.py. Everything here only reads: quality.json (reject report), SHOT rows
(hard cuts), active CLIP rows (coverage per part, long-shot windows, speech cuts, near-duplicate groups) and
MEDIA.processing_progress (LLM cost of the run). The ground truth is the builder's JSON
(scripts/make_synthetic_mixed.py), never used to set a threshold (§3.3.5).

Rejection: time-based precision / recall against ``reject_intervals``, plus per part: a reject part is found when
>= 50% of it is rejected; a keep part is a false rejection when >= 1 s of it is rejected.
"""
from __future__ import annotations

import json
from pathlib import Path


def overlap(a: list | tuple, b: list | tuple) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def total_overlap(x: list | tuple, ivs: list) -> float:
    return sum(overlap(x, iv) for iv in ivs)


def score_rejection(gt: dict, rejected: list[dict]) -> dict:
    gt_rej = [(r["start"], r["end"]) for r in gt["reject_intervals"]]
    got = [(r["start"], r["end"]) for r in rejected]
    rej_sec = sum(e - s for s, e in got)
    gt_sec = sum(e - s for s, e in gt_rej)
    tp = sum(total_overlap(g, gt_rej) for g in got)
    parts = []
    for p in gt["parts"]:
        span = (p.get("reject_from", p["start"]), p["end"]) if p["label"] in ("reject", "reject_tail") else \
            (p["start"], p["end"])
        cov = total_overlap(span, got)
        reasons = sorted({r["reason"] for r in rejected if overlap((r["start"], r["end"]), span) > 0})
        if p["label"] in ("reject", "reject_tail"):
            ok = cov >= 0.5 * (span[1] - span[0])
            parts.append({"part": p["index"], "kind": p["kind"], "expected": "reject", "reason": p["reason"],
                          "rejected_sec": round(cov, 2), "of_sec": round(span[1] - span[0], 2),
                          "found": ok, "reason_match": p["reason"] in reasons, "got_reasons": reasons})
        else:
            parts.append({"part": p["index"], "kind": p["kind"], "expected": "keep", "rejected_sec": round(cov, 2),
                          "false_rejection": cov >= 1.0, "got_reasons": reasons})
    rej_parts = [x for x in parts if x["expected"] == "reject"]
    keep_parts = [x for x in parts if x["expected"] == "keep"]
    return {"time": {"rejected_sec": round(rej_sec, 2), "gt_reject_sec": round(gt_sec, 2), "true_pos_sec": round(tp, 2),
                     "precision": round(tp / rej_sec, 3) if rej_sec else None,
                     "recall": round(tp / gt_sec, 3) if gt_sec else None},
            "parts": {"reject_found": sum(x["found"] for x in rej_parts), "reject_total": len(rej_parts),
                      "reason_match": sum(x["found"] and x["reason_match"] for x in rej_parts),
                      "false_rejections": sum(x["false_rejection"] for x in keep_parts), "keep_total": len(keep_parts)},
            "per_part": parts}


def score_cuts(gt: dict, shots: list[tuple[float, float]], tol: float = 0.5) -> dict:
    """Hard cuts between parts must be found (inner cuts come from the source footage and are only counted)."""
    found = [s for s, _ in shots[1:]]
    part_cuts = [p["start"] for p in gt["parts"][1:]]
    hit = [c for c in part_cuts if any(abs(c - f) <= tol for f in found)]
    return {"part_boundaries": len(part_cuts), "found": len(hit), "missed": [c for c in part_cuts if c not in hit],
            "detected_cuts": len(found)}


def score_clips(gt: dict, clips: list[dict]) -> dict:
    """``clips``: active clips as {clip_id, start, end, included, meta}."""
    gt_rej = [(r["start"], r["end"]) for r in gt["reject_intervals"]]
    per_part = []
    for p in gt["parts"]:
        inside = [c for c in clips if overlap((c["start"], c["end"]), (p["start"], p["end"])) > 0.5 * (
            c["end"] - c["start"])]
        per_part.append({"part": p["index"], "kind": p["kind"], "label": p["label"], "clips": len(inside),
                         "included": sum(c["included"] for c in inside)})
    keep_parts = [x for x in per_part if x["label"] not in ("reject", "reject_tail")]
    leaked = [c for c in clips if c["included"] and total_overlap((c["start"], c["end"]), gt_rej)
              > 0.2 * (c["end"] - c["start"])]

    longs = []
    for a, b in gt.get("long_single_shots", []):
        inside = [c for c in clips if overlap((c["start"], c["end"]), (a, b)) > 0]
        wins = {(c["meta"].get("source_window") or {}).get("k") for c in inside}
        longs.append({"span": [a, b], "clips": len(inside), "included": sum(c["included"] for c in inside),
                      "windows_with_a_clip": len(wins - {None}),
                      "windows": max([(c["meta"].get("source_window") or {}).get("of", 0) for c in inside] or [0]),
                      "ranked": sum("rank_in_shot" in (c["meta"].get("source_window") or {}) for c in inside),
                      "best": [c["clip_id"] for c in inside
                               if (c["meta"].get("source_window") or {}).get("rank_in_shot") == 1]})

    lines = [(s["start"], s["end"]) for s in gt.get("speech", [])]

    def mid_line(t: float) -> bool:
        return any(a + 0.15 < t < b - 0.15 for a, b in lines)

    talking = [c for c in clips if total_overlap((c["start"], c["end"]), lines) > 0]
    speech = {"clips_with_speech": len(talking),
              "edge_inside_a_line": sum(mid_line(c["start"]) or mid_line(c["end"]) for c in talking),
              "flagged_cut_mid_sentence": sum(any(((c["meta"].get("speech") or {}).get("cut_mid_sentence") or {})
                                                  .values()) for c in talking),
              "snapped": sum(any("sentence boundary" in n for n in c["meta"].get("rule_notes") or []) for c in talking),
              "has_speech_flag": sum(bool((c["meta"].get("speech") or {}).get("has_speech")) for c in talking)}

    dups = []
    for d in gt.get("duplicates", []):
        copy = [c for c in clips if overlap((c["start"], c["end"]), d["copy"]) > 0.5 * (c["end"] - c["start"])]
        orig = [c for c in clips if overlap((c["start"], c["end"]), d["original"]) > 0.5 * (c["end"] - c["start"])]
        pairs = [(a["clip_id"], b["clip_id"]) for a in copy for b in orig
                 if b["clip_id"] in ((a["meta"].get("near_dup") or {}).get("members") or [])]
        dups.append({"kind": d["kind"], "copy_clips": len(copy), "original_clips": len(orig),
                     "linked_pairs": pairs, "found": bool(pairs)})
    groups = {tuple((c["meta"].get("near_dup") or {}).get("members") or []) for c in clips} - {()}
    return {"clips": len(clips), "included": sum(c["included"] for c in clips),
            "keep_parts_with_clip": sum(x["clips"] > 0 for x in keep_parts), "keep_parts": len(keep_parts),
            "included_in_rejected_footage": [c["clip_id"] for c in leaked],
            "long_shots": longs, "speech": speech,
            "duplicates": {"found": sum(x["found"] for x in dups), "total": len(dups), "per_pair": dups,
                           "groups": len(groups)},
            "per_part": per_part}


def score_media(media_id: int, gt: dict) -> dict:
    from sqlalchemy import select

    from app.core import storage
    from app.core.db import SessionLocal
    from app.models import Clip, Media, Shot
    from app.p3_analysis.pipeline import is_superseded

    db = SessionLocal()
    try:
        media = db.get(Media, media_id)
        base = Path(media.proxy_path).parent
        rep = json.loads(storage.abspath(base / "quality.json").read_text(encoding="utf-8"))
        shots = [(s.start_time, s.end_time) for s in
                 db.scalars(select(Shot).where(Shot.media_id == media_id).order_by(Shot.order_index))]
        clips = [{"clip_id": c.clip_id, "start": c.start_time, "end": c.end_time,
                  "included": c.library_status == "included", "meta": c.analysis_meta or {}}
                 for c in db.scalars(select(Clip).join(Shot).where(Shot.media_id == media_id)
                                     .order_by(Clip.start_time)) if not is_superseded(c)]
        summ_path = storage.abspath(base / "analysis_summary.json")
        summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.is_file() else {}
        prog = media.processing_progress or {}
        return {"mode": "media", "media_id": media_id, "status": media.processing_status,
                "settings": rep["measurements"].get("settings"), "rejection": score_rejection(gt, rep["rejected"]),
                "cuts": score_cuts(gt, shots), "quality_summary": rep.get("summary"),
                "clip_scores": score_clips(gt, clips),
                "requests": {"total": prog.get("total"), "done": prog.get("done"),
                             "errors": [s for s in prog.get("segments", []) if s["status"] == "error"],
                             "correction_rounds": sum(s.get("correction_rounds") or 0
                                                      for s in summ.get("segments", []))},
                "llm_cost": {"run_usd": prog.get("cost_usd"), "reportable": "run_usd (every model call of the run)",
                             "by_pass": prog.get("cost_by_pass"), "cap_usd": prog.get("cost_cap_usd"),
                             "per_request": [s.get("cost_usd") for s in prog.get("segments", [])],
                             "ledger": prog.get("llm_cost"),
                             "ledger_note": "ledger snapshot after the last analysis request: analysis calls only, "
                                            "without the overlay and screen-content passes of the finish stage"},
                "rejected": rep["rejected"]}
    finally:
        db.close()
