"""DFD 7.0 reference analysis (UC17): role per shot, hook types, dominant emotion from the model;
cut frequency and music tempo from code (Table 3.5 reference profile inputs)."""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import jsonschema
from sqlalchemy.orm import Session

from app.core import storage
from app.core.llm.base import ImagePart, LLMError, LLMProvider, Part, TextPart, VideoPart
from app.core.llm.registry import get_provider, task_config
from app.core.rules import load_instruction, load_settings
from app.models import Category, Project, Reference
from app.p2_preprocess import analyzers, media_io

log = logging.getLogger(__name__)
TASK = "reference_analysis"


def reference_schema() -> dict:
    roles = load_settings("role_weights").get("roles")
    hooks = load_settings("clip_tags").get("hook_types")
    emotions = load_settings("feature_scoring").get("indicators")["dominant_emotion"]["options"]
    rat = {"type": "object", "additionalProperties": False, "required": ["text", "at_sec"],
           "properties": {"text": {"type": "string"}, "at_sec": {"type": "number"}}}
    moment = {"type": "object", "additionalProperties": False, "required": ["role", "at_sec", "text"],
              "properties": {"role": {"type": "string", "enum": roles}, "at_sec": {"type": "number"},
                             "text": {"type": "string"}}}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["shots", "hook_types", "dominant_hook_type", "dominant_emotion", "summary", "rationales"],
        "properties": {
            "shots": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["shot", "role"],
                "properties": {"shot": {"type": "integer"}, "role": {"type": "string", "enum": roles},
                               "moments": {"type": "array", "items": moment}}}},
            "hook_types": {"type": "object", "additionalProperties": False, "required": hooks,
                           "properties": {h: {"type": "string", "enum": ["yes", "no"]} for h in hooks}},
            "dominant_hook_type": {"type": "string", "enum": [*hooks, "none"]},
            "dominant_emotion": {"type": "string", "enum": emotions},
            "summary": {"type": "string"},
            "rationales": {"type": "object", "additionalProperties": False, "required": ["roles", "hook", "emotion"],
                           "properties": {"roles": rat, "hook": rat, "emotion": rat}},
        },
    }


def moment_errors(answer_shots: list[dict], shots: list[tuple[float, float]], clip_max: float,
                  cfg: dict) -> list[str]:
    """Role moments (references.json role_moments): only inside shots longer than the clip maximum, at least
    min_segment_sec inside the shot and after the previous moment, each one a change of role, at most
    max_per_shot per shot."""
    errs: list[str] = []
    gap, cap = float(cfg["min_segment_sec"]), int(cfg["max_per_shot"])
    for a, (s, e) in zip(answer_shots, shots, strict=True):
        ms = a.get("moments") or []
        if not ms:
            continue
        n = a["shot"]
        if e - s <= clip_max:
            errs.append(f"shot {n} lasts {e - s:.2f} s: role moments are only for shots longer than {clip_max:g} s")
            continue
        if len(ms) > cap:
            errs.append(f"shot {n}: at most {cap} role moments (got {len(ms)})")
        prev_t, prev_role = s, a["role"]
        for m in ms:
            t = m["at_sec"]
            if not (prev_t + gap <= t <= e - gap):
                errs.append(f"shot {n}: moment at {t:g} s must lie between {prev_t + gap:.2f} and {e - gap:.2f} s "
                            "(inside the shot, after the previous moment)")
            if m["role"] == prev_role:
                errs.append(f"shot {n}: moment at {t:g} s repeats the role '{prev_role}'; a moment changes the role")
            prev_t, prev_role = t, m["role"]
    return errs


def role_segments(answer_shots: list[dict], shots: list[tuple[float, float]]) -> list[tuple[float, float, str]]:
    """Code splits each shot at its validated role moments: (start, end, role) per segment."""
    out: list[tuple[float, float, str]] = []
    for a, (s, e) in zip(answer_shots, shots, strict=True):
        bounds = [s, *(m["at_sec"] for m in a.get("moments") or []), e]
        roles = [a["role"], *(m["role"] for m in a.get("moments") or [])]
        out += [(b0, b1, r) for b0, b1, r in zip(bounds[:-1], bounds[1:], roles, strict=True)]
    return out


def validate_reference_answer(data: dict, n_shots: int, schema: dict | None = None,
                              shots: list[tuple[float, float]] | None = None) -> list[str]:
    v = jsonschema.Draft202012Validator(schema or reference_schema())
    errs = [f"schema: {'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in v.iter_errors(data)][:20]
    if errs:
        return errs
    nums = [s["shot"] for s in data["shots"]]
    if nums != list(range(1, n_shots + 1)):
        errs.append(f"give exactly one role for every shot 1..{n_shots}, in order (got {nums})")
    elif shots is not None:
        errs += moment_errors(data["shots"], shots, float(load_settings("clip_rules").get("duration")["max_sec"]),
                              load_settings("references").get("role_moments"))
    elif any(s.get("moments") for s in data["shots"]):
        errs.append("role moments need the shot list")
    yes = [h for h, a in data["hook_types"].items() if a == "yes"]
    dom = data["dominant_hook_type"]
    if dom == "none" and yes:
        errs.append(f"dominant_hook_type is 'none' but these hook types are 'yes': {yes}")
    if dom != "none" and dom not in yes:
        errs.append(f"dominant_hook_type '{dom}' must be one of the 'yes' hook types {yes or '(none)'}")
    return errs


def derive_structure(shots: list[tuple[float, float]], roles: list[str], duration: float,
                     n_cuts: int | None = None) -> dict:
    """Merge consecutive shots (or role segments) with the same role into role sections (the role order) and
    compute their lengths and the cut frequency (cuts per 10 s) - code, not model. ``n_cuts``: the real cuts when
    ``shots`` are role segments split at role moments (a moment is not a cut)."""
    seq: list[str] = []
    durs: list[float] = []
    for (s, e), r in zip(shots, roles, strict=True):
        if seq and seq[-1] == r:
            durs[-1] += e - s
        else:
            seq.append(r)
            durs.append(e - s)
    cuts = max(0, len(shots) - 1) if n_cuts is None else n_cuts
    return {"role_sequence": seq, "slot_durations": [round(d, 2) for d in durs],
            "cuts_per_10s": round(cuts / duration * 10, 3) if duration > 0 else None}


def refine_long_shots(shots: list[tuple[float, float]], extra_cuts: list[float], clip_max: float,
                      min_len: float) -> tuple[list[tuple[float, float]], list[float]]:
    """Add second-pass cuts only inside shots longer than the clip maximum, at least min_len from the shot's edges
    (references.json reference_shot_detection.long_shot_pass). Returns the shots and the cuts added."""
    out: list[tuple[float, float]] = []
    added: list[float] = []
    for s, e in shots:
        if e - s <= clip_max:
            out.append((s, e))
            continue
        inner = sorted(c for c in set(extra_cuts) if s + min_len <= c <= e - min_len)
        kept: list[float] = []
        for c in inner:
            if not kept or c - kept[-1] >= min_len:
                kept.append(c)
        bounds = [s, *kept, e]
        out += list(zip(bounds[:-1], bounds[1:], strict=True))
        added += kept
    return out, added


def reference_shots(proxy, duration: float) -> tuple[list[tuple[float, float]], dict]:
    """Reference shot list: the own-footage detector, then a lower-threshold pass inside shots longer than the clip
    maximum (soft transitions such as end cards). Own-footage preprocessing is not changed."""
    cfg = load_settings("references")
    rule = cfg.get("reference_shot_detection")
    clip_max = float(load_settings("clip_rules").get("duration")["max_sec"])
    shots = analyzers.detect_shots(proxy, rule["primary"], duration)
    trace = {"rules": f"references@{cfg.version}", "primary_cuts": [s for s, _ in shots[1:]], "added_cuts": []}
    if any(e - s > clip_max for s, e in shots):
        second = analyzers.detect_shots(proxy, rule["long_shot_pass"], duration)
        shots, added = refine_long_shots(shots, [s for s, _ in second[1:]], clip_max,
                                         float(rule["long_shot_pass"]["min_scene_len_sec"]))
        trace["added_cuts"] = added
    return shots, trace


def frame_fingerprint(path, duration: float, cfg: dict | None = None) -> list[str]:
    """Average-hash fingerprint of the video (references.json clone_collapse.fingerprint): a size x size grey frame
    at each relative position, one bit per pixel above the frame mean, as hex."""
    import subprocess

    import numpy as np

    cfg = cfg or load_settings("references").get("clone_collapse")["fingerprint"]
    size = int(cfg["size"])
    out = []
    for pos in cfg["positions"]:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, duration * pos):.3f}", "-i", str(path),
                              "-frames:v", "1", "-vf", f"scale={size}:{size},format=gray", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        px = np.frombuffer(raw, dtype=np.uint8).astype(float)
        if px.size != size * size:
            raise ValueError(f"fingerprint frame at {pos:g} of {path} has {px.size} pixels")
        out.append(np.packbits(px > px.mean()).tobytes().hex())
    return out


def music_tempo(wav, cfg: dict) -> float | None:
    import librosa

    y, sr = librosa.load(str(wav), sr=cfg["sample_rate"], mono=True)
    if y.size == 0:
        return None
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    t = float(tempo[0] if hasattr(tempo, "__len__") else tempo)
    return round(t, 1) if t > 0 else None


def _ask(provider: LLMProvider, system: str, parts: list[Part], shots: list[tuple[float, float]], max_tokens: int,
         rounds: int) -> tuple[dict, int, list[str]]:
    schema = reference_schema()
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=system, parts=parts, schema=schema, max_tokens=max_tokens, task=TASK,
                                     history=history)
        if res.log_path:
            logs.append(res.log_path)
        errs = validate_reference_answer(res.data, len(shots), schema, shots)
        if not errs:
            return res.data, attempt, logs
        if attempt == rounds:
            raise LLMError(f"reference answer invalid after {rounds} corrections: {errs[:3]}")
        history.append((res.raw_text, "Your answer has these errors:\n- " + "\n- ".join(errs)
                        + "\nReturn the complete corrected JSON object, with no other text."))
    raise AssertionError("unreachable")  # pragma: no cover


def _model_inputs(ref: Reference, category: Category, cfg, src, proxy, info: dict,
                  shots: list[tuple[float, float]]) -> tuple[list[tuple[int, float, str]], str, float | None]:
    """Keyframes, the text context (category, shot list, transcript) and the music tempo the model sees."""
    base = f"references/{ref.project_id}/{ref.reference_id}"
    kcfg = cfg.get("keyframes")
    keyframes: list[tuple[int, float, str]] = []
    for i, (s, e) in enumerate(shots):
        for k, t in enumerate(analyzers.keyframe_times(s, e, kcfg)):
            rel = f"{base}/keyframes/shot_{i:03d}_{k}.jpg"
            media_io.extract_frame(proxy, t, storage.abspath(rel), kcfg["width"], kcfg["jpeg_quality"])
            keyframes.append((i, t, rel))
    transcript: dict = {"segments": []}
    bpm = None
    if info["has_audio"]:
        wav = storage.abspath(f"{base}/audio.wav")
        media_io.extract_audio_wav(src, wav, cfg.get("beats")["sample_rate"])
        try:
            transcript = analyzers.transcribe(wav, cfg.get("transcript"))
        except Exception as e:
            log.warning("reference transcription failed: %s", e)
        bpm = music_tempo(wav, cfg.get("beats"))

    ctx_lines = [f"Category: {category.name}; term mapping: {json.dumps(category.term_mapping, ensure_ascii=False)}",
                 f"Duration: {info['duration_sec']:.2f} s", "Shot list:"]
    clip_max = float(load_settings("clip_rules").get("duration")["max_sec"])
    ctx_lines += [f"  shot {i + 1}: {s:.2f}-{e:.2f} s" + (f" (long shot, over {clip_max:g} s: role moments allowed)"
                                                          if e - s > clip_max else "")
                  for i, (s, e) in enumerate(shots)]
    said = transcript.get("segments", [])
    ctx_lines.append("Transcript:" if said else "Transcript: (no speech)")
    ctx_lines += [f"  [{t['start']:.1f}-{t['end']:.1f}] {t['text']}" for t in said]
    return keyframes, "\n".join(ctx_lines), bpm


def _observe(attempts: list, instruction, proxy, keyframes: list[tuple[int, float, str]], context: str,
             shots: list[tuple[float, float]]):
    """Ask the providers in order (task config, provider factory) until one gives a valid answer."""
    rounds = load_settings("llm").get("max_correction_rounds")
    errors: list[str] = []
    for tcfg, make in attempts:
        try:
            provider = make()
        except LLMError as e:
            errors.append(str(e))
            continue
        mode = tcfg["input_mode"] if provider.supports_video() else "keyframes"
        if mode == "video" and proxy.stat().st_size > tcfg.get("video_max_mb", 20) * 1024 * 1024:
            mode = "keyframes"
        parts: list[Part] = [VideoPart(proxy)] if mode == "video" else [
            ImagePart(storage.abspath(rel), label=f"Shot {i + 1}, keyframe at {t:.2f} s") for i, t, rel in keyframes]
        parts.append(TextPart(context))
        try:
            answer, used, logs = _ask(provider, instruction.text, parts, shots, tcfg.get("max_tokens", 8000),
                                      rounds)
            return answer, used, logs, provider, mode
        except LLMError as e:
            errors.append(f"{tcfg['provider']}: {e}")
    raise LLMError("reference analysis failed: " + "; ".join(errors)[:800])


def analyze_reference(db: Session, ref: Reference) -> dict:
    if not ref.media_path:
        raise ValueError("reference has no media; add the video first (Meta snapshot media is added manually)")
    project = db.get(Project, ref.project_id)
    category = db.get(Category, project.category_id)
    cfg = load_settings("preprocess")
    base = f"references/{ref.project_id}/{ref.reference_id}"
    src = storage.abspath(ref.media_path)
    info = media_io.probe(src)
    proxy = storage.abspath(f"{base}/proxy.mp4")
    media_io.make_proxy(src, proxy, cfg.get("proxy"), info["has_audio"])
    shots, shot_trace = reference_shots(proxy, info["duration_sec"])
    fingerprint = {"hashes": frame_fingerprint(proxy, info["duration_sec"]),
                   "rules": f"references@{load_settings('references').version}"}
    instruction = load_instruction(TASK)
    # one video, one observation (references.json clone_observation): a copy of a creative already analysed with
    # this instruction version takes that observation instead of a new model call
    from app.p7_references import service as ref_service
    from app.p7_references.scoring import CloneInfo

    me = CloneInfo(ref.reference_id, f"competitor:{ref.competitor_id}" if ref.competitor_id is not None else None,
                   info["duration_sec"], fingerprint["hashes"])
    sibs = ref_service.analysed_clones(db, ref, me)
    same_version = [o for o in sibs if (o.analysis_meta or {}).get("instruction") == instruction.tag]
    if same_version:
        src_ref = same_version[0]
        ref_service.copy_observation(ref, src_ref)
        ref.analysis_meta = {**ref.analysis_meta, "shot_detection": shot_trace, "fingerprint": fingerprint,
                             "rules": {**((src_ref.analysis_meta or {}).get("rules") or {}),
                                       "references": load_settings("references").version}}
        db.commit()
        return {"role_sequence": ref.role_sequence, "cuts_per_10s": ref.cuts_per_10s,
                "slot_durations": (ref.perceptual_summary or {}).get("slot_durations", []),
                "copied_from": src_ref.reference_id}
    keyframes, context, bpm = _model_inputs(ref, category, cfg, src, proxy, info, shots)
    attempts = []
    for fb in (False, True):
        try:
            attempts.append((task_config(TASK, fb), lambda fb=fb: get_provider(TASK, fb)))
        except LLMError:
            continue
    answer, used, logs, provider, mode = _observe(attempts, instruction, proxy, keyframes, context, shots)

    roles = [s["role"] for s in answer["shots"]]
    segs = role_segments(answer["shots"], shots)
    struct = derive_structure([(s, e) for s, e, _ in segs], [r for _, _, r in segs], info["duration_sec"],
                              n_cuts=max(0, len(shots) - 1))
    ref.role_sequence = struct["role_sequence"]
    ref.cuts_per_10s = struct["cuts_per_10s"]
    ref.music_bpm = bpm
    ref.hook_types = answer["hook_types"]
    ref.dominant_emotion = answer["dominant_emotion"]
    ref.perceptual_summary = {
        "summary": answer["summary"], "dominant_hook_type": answer["dominant_hook_type"],
        "slot_durations": struct["slot_durations"], "rationales": answer["rationales"],
        "shots": [{"shot": i + 1, "start": s, "end": e, "role": r,
                   **({"moments": a["moments"]} if a.get("moments") else {})}
                  for i, ((s, e), r, a) in enumerate(zip(shots, roles, answer["shots"], strict=True))],
        "segments": [{"start": s, "end": e, "role": r} for s, e, r in segs],
        "duration_sec": info["duration_sec"]}
    ref.model_version = provider.model_id()
    ref.analysis_meta = {**(ref.analysis_meta or {}), "instruction": instruction.tag, "provider": provider.name,
                         "input_mode": mode, "correction_rounds": used, "llm_logs": logs,
                         "shot_detection": shot_trace,
                         "fingerprint": fingerprint,
                         "rules": {"preprocess": cfg.version, "role_weights": load_settings("role_weights").version,
                                   "clip_tags": load_settings("clip_tags").version,
                                   "references": load_settings("references").version}}
    ref.analysis_meta.pop("observation_copied_from", None)
    # a new model call on a clone group is copied to its analysed siblings: the group keeps one observation
    for o in sibs:
        ref_service.copy_observation(o, ref)
    db.commit()
    return struct


def cross_annotate(db: Session, ref: Reference, provider_name: str, model: str | None = None) -> dict:
    """A second annotator (references.json cross_check): the same instruction, the same
    shot list and the same inputs as the primary analysis, answered by another provider. The answer is stored apart
    in analysis_meta.cross_check[provider] with its agreement with the primary observation; the primary analysis
    (columns, perceptual_summary) is not changed."""
    from app.core.llm.registry import build_provider, provider_cfg
    from app.p7_references.scoring import annotator_agreement

    ps = ref.perceptual_summary or {}
    if not ref.media_path or not ps.get("shots"):
        raise ValueError("reference has no primary analysis to cross-check")
    project = db.get(Project, ref.project_id)
    category = db.get(Category, project.category_id)
    cfg = load_settings("preprocess")
    src = storage.abspath(ref.media_path)
    info = media_io.probe(src)
    proxy = storage.abspath(f"references/{ref.project_id}/{ref.reference_id}/proxy.mp4")
    if not proxy.exists():
        media_io.make_proxy(src, proxy, cfg.get("proxy"), info["has_audio"])
    shots = [(float(x["start"]), float(x["end"])) for x in ps["shots"]]
    keyframes, context, _ = _model_inputs(ref, category, cfg, src, proxy, info, shots)
    instruction = load_instruction(TASK)
    tcfg = provider_cfg(TASK, provider_name, model)
    answer, used, logs, provider, mode = _observe([(tcfg, lambda: build_provider(tcfg))], instruction, proxy,
                                                  keyframes, context, shots)
    segs = role_segments(answer["shots"], shots)
    struct = derive_structure([(s, e) for s, e, _ in segs], [r for _, _, r in segs], info["duration_sec"],
                              n_cuts=max(0, len(shots) - 1))
    second = {"dominant_hook_type": answer["dominant_hook_type"], "role_sequence": struct["role_sequence"],
              "shot_roles": [x["role"] for x in answer["shots"]], "hook_types": answer["hook_types"]}
    primary = {"dominant_hook_type": ps.get("dominant_hook_type"), "role_sequence": list(ref.role_sequence or []),
               "shot_roles": [x.get("role") for x in ps["shots"]], "hook_types": ref.hook_types or {}}
    record = {**second, "model_version": provider.model_id(), "provider": provider.name,
              "instruction": instruction.tag, "input_mode": mode, "correction_rounds": used, "llm_logs": logs,
              "slot_durations": struct["slot_durations"], "dominant_emotion": answer["dominant_emotion"],
              "summary": answer["summary"], "at": datetime.now(UTC).isoformat(),
              "primary_model_version": ref.model_version,
              "agreement": annotator_agreement(primary, second),
              "rules": f"references@{load_settings('references').version}",
              "llm_settings": f"llm@{load_settings('llm').version}"}
    meta = dict(ref.analysis_meta or {})
    meta["cross_check"] = {**(meta.get("cross_check") or {}), provider_name: record}
    ref.analysis_meta = meta
    db.commit()
    return record


def analyze_reference_job(reference_id: int) -> None:
    from app.core.db import SessionLocal

    db = SessionLocal()
    try:
        ref = db.get(Reference, reference_id)
        if ref is None:
            return
        meta = dict(ref.analysis_meta or {})
        meta.update(status="processing", error=None)
        ref.analysis_meta = meta
        db.commit()
        analyze_reference(db, ref)
        ref = db.get(Reference, reference_id)
        ref.analysis_meta = {**ref.analysis_meta, "status": "ready"}
        db.commit()
    except Exception as e:
        db.rollback()
        ref = db.get(Reference, reference_id)
        if ref is not None:
            ref.analysis_meta = {**(ref.analysis_meta or {}), "status": "failed",
                                 "error": f"{type(e).__name__}: {e}"[:1000]}
            db.commit()
        raise
    finally:
        db.close()
