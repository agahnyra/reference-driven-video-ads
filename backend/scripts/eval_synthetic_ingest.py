"""Score the long-footage ingest against the synthetic video's ground truth (Gate 1 of the ingest tests).

Two modes:
- ``--measure-only <video>``: runs the L1 measurements and the L2 rejection directly on the file (no model, no
  database) and scores the rejection.
- ``--media <media_id>``: scores a media that went through the pipeline: the reject report (quality.json), the
  shot detection (hard cuts), the clips (long shot coverage, speech cuts, near duplicates) and the LLM cost.

Rejection scores: time-based precision / recall against ground_truth.json reject_intervals, plus per part: a reject
part is found when >= 50% of it is rejected; a keep part is a false rejection when >= 1 s of it is rejected.

Usage (api container): python scripts/eval_synthetic_ingest.py --gt synthetic/mixed_v1/ground_truth.json
                       (--measure-only synthetic/mixed_v1/mixed.mp4 | --media <id>) [--out <file>]
"""
from __future__ import annotations

import argparse
import json

from app.core import storage
from app.p2_preprocess.ingest_eval import score_cuts, score_rejection


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="synthetic/mixed_v1/ground_truth.json")
    ap.add_argument("--measure-only")
    ap.add_argument("--media", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()
    gt = json.loads(storage.abspath(args.gt).read_text(encoding="utf-8"))
    report: dict = {"ground_truth": args.gt}
    if args.measure_only:
        from app.core.rules import load_settings
        from app.p2_preprocess import analyzers, media_io, quality

        path = storage.abspath(args.measure_only)
        info = media_io.probe(path)
        pcfg = load_settings("preprocess")
        shots = analyzers.detect_shots(path, pcfg.get("shot_detection_footage"), info["duration_sec"])
        meas = quality.measure_media(path, info["duration_sec"], info["width"], info["height"], info["has_audio"],
                                     [s for s, _ in shots])
        rej = quality.reject_intervals(meas)
        report.update({"mode": "measure-only", "settings": meas["settings"], "rejection": score_rejection(gt, rej),
                       "cuts": score_cuts(gt, shots), "rejected": rej,
                       "silence": meas["silence"], "black": meas["black"], "frozen": meas["frozen"]})
    else:
        from app.p2_preprocess.ingest_eval import score_media

        report.update(score_media(args.media, gt))
    text = json.dumps(report, indent=1, ensure_ascii=False, default=str)
    if args.out:
        storage.abspath(args.out).write_text(text, encoding="utf-8")
    r = report["rejection"]
    print(json.dumps({"time": r["time"], "parts": r["parts"], "cuts": report.get("cuts")}, indent=1))
    if "clip_scores" in report:
        cs = report["clip_scores"]
        print(json.dumps({k: cs[k] for k in ("clips", "included", "keep_parts_with_clip", "keep_parts",
                                             "included_in_rejected_footage", "long_shots", "speech")}, indent=1))
        print(json.dumps({"duplicates": {k: cs["duplicates"][k] for k in ("found", "total", "groups")},
                          "requests": {k: v for k, v in report["requests"].items() if k != "errors"},
                          "request_errors": len(report["requests"]["errors"]),
                          "llm_cost": {k: v for k, v in report["llm_cost"].items() if k != "ledger"}}, indent=1))
    for p in r["per_part"]:
        bad = (p["expected"] == "reject" and not p["found"]) or p.get("false_rejection")
        print(("!! " if bad else "   ") + json.dumps({k: v for k, v in p.items() if k != "expected"}))


if __name__ == "__main__":
    main()
