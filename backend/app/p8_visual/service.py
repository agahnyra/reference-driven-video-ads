"""DFD 8.0 Generate Visual (UC14): library clips (D3) → candidate frames (code) → frame observations, headline and
CTA (model) → frame chosen by code → layout template (D8, Ç-18) → one static visual per format (C3) in D5 (CREATIVE
type = visual), approved or rejected by the user. Only real frames of the project's rights-cleared media are used."""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import shutil
import time
import traceback

from PIL import Image, ImageStat
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.db import SessionLocal
from app.core.llm.base import LLMError
from app.core.llm.registry import get_provider, task_config
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Category, Creative, Media, Profile, Project
from app.p1_brief.context import brief_context, language_info, with_brief_context
from app.p2_preprocess import media_io
from app.p4_planning.service import _brief_ctx, library_clips, now_iso
from app.p5_render.service import _logo_of, brand_kit_of
from app.p5_render.style import case_names, resolve
from app.p8_visual.adcopy import COPY_FIELDS, TASK, request_copy
from app.p8_visual.frames import FrameCandidate, choose_cta, drop_dark, frame_time, pick_frame, rank_candidates
from app.p8_visual.layout import render_visual

log = logging.getLogger(__name__)
SETTINGS_USED = ("visual", "render", "selection", "llm")


class VisualError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- job status (storage, per brief)
def _job_path(brief_id: int):
    return storage.abspath(f"visuals/{brief_id}/job.json")


def job_status(brief_id: int) -> dict:
    p = _job_path(brief_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"status": None}


def set_job(brief_id: int, **kv) -> None:
    p = _job_path(brief_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**kv, "at": now_iso()}, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- frames
def mean_luma(path) -> float:
    with Image.open(path) as im:
        return round(ImageStat.Stat(im.convert("L")).mean[0], 1)


def _thumb_data_uri(path, width: int = 320) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((width, width * 4))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def extract_candidates(db: Session, ranked, vcfg, workdir) -> list[FrameCandidate]:
    ev = load_settings("selection").get("in_point")["evidence_features"]
    out = []
    for i, (clip, role, rs) in enumerate(ranked):
        t, basis = frame_time(clip, role, vcfg.get("frame_time"), ev)
        media = db.get(Media, clip.media_id)
        src = storage.abspath(media.file_path)
        try:
            width = int(str(media.resolution).lower().split("x")[0])
        except (ValueError, AttributeError):
            width = 1920
        full, small = workdir / f"F{i + 1}.png", workdir / f"F{i + 1}.jpg"
        media_io.extract_frame(src, t, full, width)
        media_io.extract_frame(src, t, small, 1024)
        out.append(FrameCandidate(label=f"F{i + 1}", clip=clip, role=role, role_score=rs, time_sec=t,
                                  time_basis=basis, luma=mean_luma(full), image=full, model_image=small))
    return out


def _profile_ctx(db: Session, brief: Brief) -> dict | None:
    pr = db.get(Profile, brief.profile_id) if brief.profile_id else None
    if pr is None or pr.approval_status != "approved":
        return None
    return {"dominant_hook_type": pr.dominant_hook_type, "dominant_emotion": pr.dominant_emotion,
            "summary_sentence": pr.summary_sentence}


# ----------------------------------------------------------------------------- UC14
def build_visuals(db: Session, brief: Brief, ratios: list[str] | None = None) -> list[Creative]:
    vcfg, rcfg = load_settings("visual"), load_settings("render")
    formats = rcfg.get("formats")
    ratios = ratios or vcfg.get("aspect_ratios")
    bad = [r for r in ratios if r not in formats or r not in vcfg.get("layouts")]
    if bad:
        raise VisualError(f"unknown aspect ratio(s) {bad}; use {sorted(formats)}")
    project = db.get(Project, brief.project_id)
    category = db.get(Category, project.category_id)
    ranked = rank_candidates(library_clips(db, project.project_id), vcfg.get("candidates"))
    if not ranked:
        cc = vcfg.get("candidates")
        raise VisualError(f"no library clip with a {'/'.join(cc['roles'])} role score ≥ {cc['min_role_score']}")
    started = now_iso()
    work = storage.abspath(f"visuals/{brief.brief_id}/work_{int(time.time())}")
    try:
        cands = extract_candidates(db, ranked, vcfg, work)
        cands, notes = drop_dark(cands, vcfg.get("min_mean_luma"))

        ctx = {**_brief_ctx(brief, category, (brief.channels or [None])[0]),
               "reference_profile": _profile_ctx(db, brief)}
        instruction = load_instruction(TASK)
        # Ç-34: the brief_context.md partial and the user's brief/project text, only when the user wrote
        # some (else byte-identical, tag None); then the copy is fact-checked (R9)
        system, ctx_tag = with_brief_context(instruction.text, brief, project)
        fact_ctx = brief_context(brief, project) if ctx_tag else None
        cta_by_model = choose_cta(brief.cta_text, "", vcfg.get("cta_source"))[1] == "model"  # Ç-19 source only
        fact_fields = COPY_FIELDS if cta_by_model else tuple(f for f in COPY_FIELDS if f != "cta")
        rounds = load_settings("llm").get("max_correction_rounds")
        claim_terms = load_settings("selection").get("claim_terms")
        res, used_fb, primary_error = None, False, None
        for fb in (False, True):
            try:
                res = request_copy(get_provider(TASK, fb), system, cands, ctx, vcfg.get("headline"),
                                   claim_terms, vcfg.get("cta_max_chars"),
                                   task_config(TASK, fb).get("max_tokens", 8000), rounds, fact_ctx, fact_fields)
                used_fb = fb
                break
            except LLMError as e:
                primary_error = f"{task_config(TASK, fb)['provider']}: {e}"
                log.warning("visual copy with %s failed: %s", "fallback" if fb else "primary", e)
        if res is None:
            raise VisualError(f"model request failed: {primary_error}")
        if res.errors:
            raise VisualError(f"model answer still invalid after {rounds} corrections: {res.errors[:3]}")

        by_label = {f["label"]: f for f in res.answer["frames"]}
        for c in cands:
            c.answers = {k: v for k, v in by_label[c.label].items() if k != "label"}
        chosen = pick_frame(cands, vcfg.get("frame_score"))
        headline = res.answer["headline"].strip()
        cta, cta_src = choose_cta(brief.cta_text, res.answer["cta"], vcfg.get("cta_source"))
        anchor = float(rcfg.get("crop_anchor").get(chosen.clip.tags.get("product_position", "center"), 0.5))
        kit = brand_kit_of(db, brief)
        logo = _logo_of(db, brief, kit)  # brand-kit logo first, then the brief's (as in the video end card)
        channel = (brief.channels or [None])[0]
        chosen_media = db.get(Media, chosen.clip.media_id)
        thumbs = {c.label: _thumb_data_uri(c.model_image) for c in cands}

        common = {
            "report": "visual report (R8, UC14)", "brief_id": brief.brief_id, "project": project.name,
            "product": brief.product_name, "brand": brief.brand_name, "goal": brief.goal,
            "candidates": [c.as_dict() for c in cands], "candidate_notes": notes,
            "chosen": {**chosen.as_dict(), "source_file": chosen_media.original_filename,
                       "clip_description": chosen.clip.description},
            "headline": headline, "cta": cta, "cta_source": cta_src, "model_cta": res.answer["cta"],
            "selection_rule": "highest frame score (visual.json -> frame_score), ties by role score; the model "
                              "only observes (CLAUDE.md §3)",
            "fact_check": {"applied": fact_ctx is not None, "fields": list(fact_fields) if fact_ctx else [],
                           "warnings": res.fact_issues},
            "model": {"task": TASK, "instruction": instruction.tag,
                      "instructions": {"visual_frames": instruction.tag, "brief_context": ctx_tag},
                      "provider": task_config(TASK, used_fb)["provider"],
                      "model_version": res.model_version, "fallback_used": used_fb,
                      "fallback_reason": primary_error if used_fb else None, "correction_rounds": res.rounds,
                      "llm_logs": res.logs},
            "reference_profile": ctx["reference_profile"],
            "settings_versions": {n: load_settings(n).version for n in SETTINGS_USED},
            "timing": {"started": started},
            "ethics": "Only real frames of the project's own rights-cleared media; no competitor media, no generated "
                      "imagery, the brief's own logo only (R9, §1.5).",
        }
        out: list[Creative] = []
        for r in ratios:
            cr = Creative(brief_id=brief.brief_id, plan_id=None, type="visual",
                          channel=(brief.channels or [None])[0], aspect_ratio=r, approval_status="pending")
            db.add(cr)
            db.flush()
            base = f"visuals/{brief.brief_id}/{cr.creative_id}"
            style = resolve(brief.goal, channel, None, r, kit,  # same text and CTA style as the videos
                            language=language_info(getattr(brief, "language", None))["code"],
                            names=case_names(brief, project))
            lay = render_visual(chosen.image, storage.abspath(f"{base}/visual.png"), tuple(formats[r]), anchor,
                                headline, cta, chosen.answers.get("text_free_area", "none"), vcfg.get("layouts")[r],
                                style, brief.product_name, logo)
            res_str = media_io.probe_image(storage.abspath(f"{base}/visual.png"))["resolution"]  # ffprobe check (C3)
            w, h = (int(x) for x in res_str.split("x"))
            rep = {**common, "creative_id": cr.creative_id, "aspect_ratio": r, "generated_at": now_iso(),
                   "output": {"file": f"{base}/visual.png", "resolution": res_str, "width": w, "height": h,
                              "layout": lay, "layout_template": vcfg.get("layouts")[r]}}
            storage.abspath(f"{base}/visual_report.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            storage.abspath(f"{base}/visual_report.html").write_text(report_html(rep, thumbs), encoding="utf-8")
            cr.file_path, cr.edit_report_path = f"{base}/visual.png", f"{base}/visual_report.json"
            out.append(cr)
        db.commit()
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def report_html(rep: dict, thumbs: dict[str, str]) -> str:
    e = html.escape
    rows = []
    for c in rep["candidates"]:
        a, s = c.get("answers", {}), c.get("frame_score", {})
        mark = " ✔" if c["label"] == rep["chosen"]["label"] else ""
        rows.append(
            f"<tr><td><b>{e(c['label'])}{mark}</b><br><img src='{thumbs.get(c['label'], '')}' width='160'></td>"
            f"<td>clip #{c['clip_id']}<br><small>{c['time_sec']:.2f} s · {e(json.dumps(c['time_basis']))}</small></td>"
            f"<td>{e(c['role'])} {c['role_score']:.2f}</td><td>{c.get('mean_luma')}</td>"
            f"<td>{e(', '.join(f'{k}: {v}' for k, v in a.items() if k != 'rationale'))}<br>"
            f"<small>{e(str(a.get('rationale', '')))}</small></td>"
            f"<td>{s.get('total')}<br><small>{e(json.dumps(s.get('terms', {})))}</small></td></tr>")
    o = rep["output"]
    warns = (rep.get("fact_check") or {}).get("warnings") or []
    fact_txt = "; ".join(f"{w['field']}: {w['message']}" for w in warns)
    fact_html = f"<p style='color:#a40'><b>Fact check (R9):</b> {e(fact_txt)}</p>" if warns else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Visual report #{rep['creative_id']}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}th{{background:#f3f3f3}}
small{{color:#666}}</style></head><body>
<h1>Visual report — creative #{rep['creative_id']} ({e(rep['aspect_ratio'])})</h1>
<p>{e(rep['product'])} · {e(rep['brand'])} · goal {e(rep['goal'])}</p>
<p><b>Headline:</b> {e(rep['headline'])} · <b>CTA:</b> {e(rep['cta'])} <small>(source: {e(rep['cta_source'])};
model suggested “{e(rep['model_cta'])}”)</small></p>
{fact_html}<p><b>Chosen frame:</b> {e(rep['chosen']['label'])} — clip #{rep['chosen']['clip_id']},
{e(str(rep['chosen']['source_file']))}
at {rep['chosen']['time_sec']:.2f} s. {e(rep['selection_rule'])}.</p>
<p><b>Output:</b> {o.get('width')}×{o.get('height')} · headline placed {e(o['layout']['headline_placed'])}
(observed free area: {e(o['layout']['headline_area_observed'])})</p>
<table><tr><th>Frame</th><th>Clip / time (basis)</th><th>Role score</th><th>Mean luma</th>
<th>Observations (model)</th><th>Frame score (code)</th></tr>{''.join(rows)}</table>
<p><small>{e('; '.join(rep['candidate_notes']) or 'no frames dropped')}</small></p>
<h2>Model and settings</h2><pre>{e(json.dumps({'model': rep['model'], 'settings_versions': rep['settings_versions']},
 indent=2, ensure_ascii=False))}</pre><p><small>{e(rep['ethics'])}</small></p></body></html>"""


def build_visuals_job(brief_id: int, ratios: list[str] | None = None) -> None:
    """RQ entry point."""
    db = SessionLocal()
    try:
        brief = db.get(Brief, brief_id)
        if brief is None:
            return
        set_job(brief_id, status="running")
        out = build_visuals(db, brief, ratios)
        set_job(brief_id, status="done", creative_ids=[c.creative_id for c in out])
    except Exception as e:
        db.rollback()
        log.error("visuals for brief %s failed: %s", brief_id, traceback.format_exc())
        set_job(brief_id, status="failed", error=str(e)[:2000])
    finally:
        db.close()


def visual_creatives(db: Session, brief_id: int) -> list[Creative]:
    return list(db.scalars(select(Creative).where(Creative.brief_id == brief_id, Creative.type == "visual")
                           .order_by(Creative.creative_id.desc())))
