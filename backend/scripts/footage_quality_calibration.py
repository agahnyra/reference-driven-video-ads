"""Calibration check of the L1 footage measurements and the L2 pre-model rejection.

Calibration data is kept separate from evaluation data (§3.7). Measures every rights-cleared video of a project
with footage_quality.json and lists what the pre-LLM rejection would reject. On a library of usable footage the
expected answer is nothing. No model call, no database write. Writes storage/<out>/calibration_<project>.json.

Usage (api container): python scripts/footage_quality_calibration.py <project_id> [--out synthetic/calibration]
"""
from __future__ import annotations

import argparse
import json

from sqlalchemy import select

from app.core import storage
from app.core.db import SessionLocal
from app.core.rules import load_settings
from app.models import Media, Shot
from app.p2_preprocess import quality


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("project_id", type=int)
    ap.add_argument("--out", default="synthetic/calibration")
    args = ap.parse_args()
    db = SessionLocal()
    cfg = load_settings(quality.SETTINGS)
    rows = []
    media = db.scalars(select(Media).where(Media.project_id == args.project_id, Media.type == "video",
                                           Media.rights_cleared.is_(True), Media.proxy_path.is_not(None))
                       .order_by(Media.media_id)).all()
    for m in media:
        manifest = json.loads(storage.abspath(m.proxy_path).with_name("preprocess.json").read_text(encoding="utf-8"))
        info = manifest["probe"]
        shots = db.scalars(select(Shot).where(Shot.media_id == m.media_id).order_by(Shot.order_index)).all()
        cuts = [s.start_time for s in shots]
        w, h = (int(x) for x in m.resolution.split("x"))
        meas = quality.measure_media(storage.abspath(m.proxy_path), m.duration_sec, w, h, info["has_audio"], cuts,
                                     cfg)
        rej = quality.reject_intervals(meas, cfg)
        bins = meas["bins"]

        def col(k: str, bins=bins) -> list[float]:
            return sorted(b[k] for b in bins if b.get(k) is not None)

        def pct(v: list[float], p: float) -> float | None:
            return round(v[min(len(v) - 1, int(p * len(v)))], 4) if v else None

        need = max(1, round(cfg.get("reject")["min_reject_sec"] / cfg.get("measure")["bin_sec"]))
        o = cfg.get("reject")["overexposed"]
        runs = [sorted(b["sharp"] for b in bins[i:i + need] if b["sharp"] is not None) for i in range(len(bins))]
        run_meds = [v[len(v) // 2] for v in runs if len(v) == need]
        def run_floor(k: str, bins=bins, need=need) -> float | None:  # highest level a run of `need` bins holds
            vals = [min(b[k] for b in bins[i:i + need]) for i in range(len(bins) - need + 1)
                    if all(b.get(k) is not None for b in bins[i:i + need])]
            return round(max(vals), 4) if vals else None

        washed = [min(min(b["clipped"] / o["clipped_min"], b["luma"] / o["luma_min"]) for b in bins[i:i + need])
                  for i in range(len(bins) - need + 1)
                  if all(b.get("clipped") is not None and b.get("luma") is not None for b in bins[i:i + need])]
        row = {"media_id": m.media_id, "sharp_abs_min_run": round(min(run_meds), 4) if run_meds else None,
               "clipped_max_run": run_floor("clipped"), "luma_max_run": run_floor("luma"),
               "overexposed_margin_max": round(max(washed), 4) if washed else None,  # >= 1 would be rejected
               "file": m.original_filename, "duration": m.duration_sec,
               "rejected": [{k: x[k] for k in ("start", "end", "reason", "value", "threshold")} for x in rej],
               "sharp_rel_p02": pct(col("sharp_rel"), 0.02), "jitter_p98": pct(col("jitter"), 0.98),
               "crushed_p98": pct(col("crushed"), 0.98), "clipped_p98": pct(col("clipped"), 0.98),
               "black": meas["black"], "frozen": meas["frozen"], "silence": meas["silence"]}
        rows.append(row)
        print(f"media {m.media_id:3d} {m.duration_sec:5.1f}s rejected {len(rej)} "
              f"sharp_abs_min_run {row['sharp_abs_min_run']} "
              f"sharp_rel_p02 {row['sharp_rel_p02']} jitter_p98 {row['jitter_p98']} "
              f"crushed_p98 {row['crushed_p98']} clipped_p98 {row['clipped_p98']} "
              f"over_margin {row['overexposed_margin_max']} "
              f"frozen {meas['frozen']} black {meas['black']}", flush=True)
    out = storage.abspath(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = sum(r["duration"] for r in rows)
    rej_sec = sum(x["end"] - x["start"] for r in rows for x in r["rejected"])
    summary = {"project_id": args.project_id, "settings": f"{quality.SETTINGS}@{cfg.version}", "media": len(rows),
               "duration_sec": round(total, 1), "rejected_sec": round(rej_sec, 2),
               "media_with_rejections": [r["media_id"] for r in rows if r["rejected"]], "rows": rows}
    (out / f"calibration_{args.project_id}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                                             encoding="utf-8")
    print(f"{len(rows)} media, {total:.1f} s, rejected {rej_sec:.2f} s in media {summary['media_with_rejections']}")


if __name__ == "__main__":
    main()
