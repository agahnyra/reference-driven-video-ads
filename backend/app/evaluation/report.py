"""Reproducible result tables (and figures, if matplotlib is installed) for the final report.

    python -m app.evaluation.report [--rq1 SAMPLE_ID] [--rq2 SAMPLE_ID] [--out DIR] [--no-ci]

Without ids the most recent RQ1 and RQ2 samples are used. Output: CSV (all numbers), Markdown tables per
category (report §3.7: results per category, not generalised) and metadata.json (seed, settings version,
model and instruction versions) so that every table can be traced and regenerated.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import storage
from app.evaluation import service
from app.evaluation.models import EvalSample


def _f(v, digits: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _prev(option: str | None, share: float | None) -> str:
    return "" if share is None else f"{_f(share)} ({option})"


def rq1_markdown(res: dict) -> str:
    lines = [f"# RQ1 — indicator agreement (sample {res['sample_id']})", "",
             f"Target: kappa >= {res['target']} (T3.7; Landis and Koch, 1977). Coders: {', '.join(res['coders'])}. "
             f"Items: {res['items']}. Pending consensus units: {res['pending_consensus_units']}.", "",
             f"Model versions: `{json.dumps(res['meta'].get('model_versions'))}` · instructions: "
             f"`{json.dumps(res['meta'].get('instruction_versions'))}` · seed {res['meta']['seed']} · "
             f"settings {res['meta']['settings_version']}", ""]
    lines += ["## Summary", "", _md_table(
        ["Category", "Indicators", "Evaluable", "Meeting target", "Median κ model", "Median κ coders"],
        [[s["category"], s["indicators"], s["evaluable"], s["meeting_target"], s["median_kappa_model"],
          s["median_kappa_intercoder"]] for s in res["summary"]]), ""]
    for cat in [s["category"] for s in res["summary"]]:
        rows = [r for r in res["rows"] if r["category"] == cat]
        title = "All categories (descriptive)" if cat == "all" else f"Category: {cat}"
        lines += [f"## {title}", "", _md_table(
            ["Item", "Indicator", "Measure", "n", "κ coders", "% agree coders", "κ model–consensus", "95% CI",
             "% agree model", "Prevalence (consensus)", "Prevalence (model)", "PABAK model", "≥ target", "Band"],
            [[r["item_type"], r["indicator"], r["measure"], r["n_model"], r["kappa_intercoder"],
              r["agreement_intercoder"], r["kappa_model"],
              f"{_f(r['kappa_model_ci_low'])}–{_f(r['kappa_model_ci_high'])}", r["agreement_model"],
              _prev(r.get("majority_option"), r.get("prevalence_consensus")), r.get("prevalence_model"),
              r.get("pabak_model"), r["meets_target"], r["band"]] for r in rows]), ""]
    lines += ["Notes: " + " ".join(res["notes"]), ""]
    return "\n".join(lines)


def rq2_markdown(res: dict) -> str:
    lines = [f"# RQ2 — edit quality and production time (sample {res['sample_id']})", "",
             f"One-sided paired non-inferiority t-test, margin Δ = {res['margin']} (Lakens, 2017), "
             f"α = {res['alpha']}; briefs: {res['meta']['n_briefs']}; seed {res['meta']['seed']}; "
             f"settings {res['meta']['settings_version']}.",
             ""]
    rows = []
    for r in res["results"]:
        ni = r["noninferiority"] or {}
        ci = f"{_f(ni.get('ci_low'))}–{_f(ni.get('ci_high'))}" if ni else "–"
        rows.append([r["category"] + (" (primary)" if r["primary"] else ""), r["briefs"], r["mean_auto"],
                     r["mean_manual"], ni.get("mean_diff"), ci, ni.get("t"), ni.get("df"), _f(ni.get("p"), 4),
                     ni.get("verdict"), r["median_auto_seconds"], r["median_manual_seconds"],
                     r["ratio_auto_to_manual"]])
    lines += ["## Results", "", _md_table(
        ["Category", "Briefs", "Mean auto", "Mean manual", "Diff", "CI (1−2α)", "t", "df", "p", "Verdict",
         "Median s auto", "Median s manual", "Time ratio"], rows), ""]
    icc = res["icc"]
    vals = icc["values"] or {}
    lines += ["## Rater reliability", "",
              f"Raters with complete ratings: {icc['raters_complete']} of {icc['raters']}; edits: {icc['edits']}. "
              + (", ".join(f"{k} = {_f(v)}" for k, v in vals.items()) or "ICC not computable yet."), ""]
    lines += ["## Pairs", "", _md_table(
        ["Brief", "Category", "Auto mean", "Manual mean", "Diff", "n auto", "n manual", "s auto", "s manual"],
        [[p["brief_id"], p["category"], p["auto_mean"], p["manual_mean"], p["diff"], p["auto_n"], p["manual_n"],
          p["auto_seconds"], p["manual_seconds"]] for p in res["pairs"]]), ""]
    lines += ["Notes: " + " ".join(res["notes"]), ""]
    return "\n".join(lines)


def _figures(out: Path, rq1: dict | None, rq2: dict | None) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    if rq1:
        for s in rq1["summary"]:
            rows = [r for r in rq1["rows"] if r["category"] == s["category"] and r["kappa_model"] is not None]
            if not rows:
                continue
            fig, ax = plt.subplots(figsize=(8, max(3, 0.22 * len(rows))))
            ax.barh([f"{r['item_type'][0]}:{r['indicator']}" for r in rows], [r["kappa_model"] for r in rows],
                    color="#4f46e5")
            ax.axvline(rq1["target"], color="#b91c1c", linestyle="--", label=f"target {rq1['target']}")
            ax.set_xlabel("kappa (model vs consensus)")
            ax.set_title(f"RQ1 — {s['category']}")
            ax.legend(loc="lower right")
            fig.tight_layout()
            name = f"rq1_sample{rq1['sample_id']}_kappa_{s['category']}.png".replace(" ", "_")
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            made.append(name)
    if rq2 and rq2["pairs"]:
        ok = [p for p in rq2["pairs"] if p["diff"] is not None]
        if ok:
            fig, ax = plt.subplots(figsize=(6, 4))
            for p in ok:
                ax.plot([0, 1], [p["manual_mean"], p["auto_mean"]], color="#94a3b8", marker="o")
            ax.set_xticks([0, 1], ["manual", "automatic"])
            ax.set_ylabel("mean rating")
            ax.set_title("RQ2 — paired mean ratings per brief")
            fig.tight_layout()
            name = f"rq2_sample{rq2['sample_id']}_pairs.png"
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            made.append(name)
    return made


def _latest(db: Session, kind: str) -> EvalSample | None:
    return db.scalars(select(EvalSample).where(EvalSample.kind == kind).order_by(EvalSample.sample_id.desc())).first()


def build(db: Session, out: Path, rq1_id: int | None = None, rq2_id: int | None = None,
          with_ci: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    meta: dict = {"generated_at": datetime.now(UTC).isoformat(), "settings_version": service.cfg().version}
    rq1 = rq2 = None
    s1 = db.get(EvalSample, rq1_id) if rq1_id else _latest(db, "rq1")
    s2 = db.get(EvalSample, rq2_id) if rq2_id else _latest(db, "rq2")
    if s1 is not None:
        rq1 = service.rq1_analysis(db, s1, with_ci=with_ci)
        base = f"rq1_sample{s1.sample_id}"
        for table, rows in (("indicators", rq1["rows"]), ("summary", rq1["summary"])):
            (out / f"{base}_{table}.csv").write_text(service.to_csv(rows), encoding="utf-8")
            files.append(f"{base}_{table}.csv")
        (out / f"{base}.md").write_text(rq1_markdown(rq1), encoding="utf-8")
        files.append(f"{base}.md")
        meta["rq1"] = {"sample_id": s1.sample_id, **rq1["meta"]}
    if s2 is not None:
        rq2 = service.rq2_analysis(db, s2)
        base = f"rq2_sample{s2.sample_id}"
        for table in ("pairs", "results"):
            (out / f"{base}_{table}.csv").write_text(service.to_csv(service.export_rows(db, s2, table)),
                                                     encoding="utf-8")
            files.append(f"{base}_{table}.csv")
        (out / f"{base}.md").write_text(rq2_markdown(rq2), encoding="utf-8")
        files.append(f"{base}.md")
        meta["rq2"] = {"sample_id": s2.sample_id, **rq2["meta"], "icc": rq2["icc"]}
    files += _figures(out, rq1, rq2)
    meta["files"] = files
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", type=int, help="RQ1 sample id (default: most recent)")
    ap.add_argument("--rq2", type=int, help="RQ2 sample id (default: most recent)")
    ap.add_argument("--out", type=Path, help="output directory (default: <storage>/evaluation/results/<time>)")
    ap.add_argument("--no-ci", action="store_true", help="skip the bootstrap confidence intervals")
    a = ap.parse_args(argv)
    from app.core.db import SessionLocal

    out = a.out or storage.root() / "evaluation" / "results" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    db = SessionLocal()
    try:
        meta = build(db, out, a.rq1, a.rq2, with_ci=not a.no_ci)
    finally:
        db.close()
    print(f"wrote {len(meta['files'])} files to {out}")
    for f in meta["files"]:
        print(f"  {f}")


if __name__ == "__main__":
    main()
