"""F5 routes: AI audio plan (UC07, UC09), music / sound effect selection and custom uploads (UC08), voiceover
script edits (UC12), subtitles (C1). DFD 4.0 audio flows, store D9."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor
from app.api.media_routes import _check_token
from app.core import storage
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.models import AudioFile, Brief, Plan, Project, User
from app.p4_planning.audio import auto_music, fal_adapter
from app.p4_planning.audio import service as asvc
from app.p4_planning.audio.tts import ElevenLabsTTS, get_tts
from app.p4_planning.service import PlanningError

router = APIRouter(prefix="/api")
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def _plan(db: Session, plan_id: int) -> Plan:
    p = db.get(Plan, plan_id)
    if p is None:
        raise HTTPException(404, "plan not found")
    return p


def _draft(db: Session, plan_id: int) -> Plan:
    """Audio changes are storyboard changes: only a draft plan is edited (C4, reopen first)."""
    p = _plan(db, plan_id)
    if p.status != "draft":
        raise HTTPException(409, "the plan is approved; reopen it before changing the audio (C4)")
    return p


def _af_out(af: AudioFile) -> dict:
    return {"audio_file_id": af.audio_file_id, "type": af.type, "source": af.source, "license": af.license,
            "attribution_text": af.attribution_text, "bpm": af.bpm}


@router.get("/plans/{plan_id}/audio")
def get_audio(plan_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    p = _plan(db, plan_id)
    a = asvc._audio_plan(db, p)
    db.commit()
    meta = (p.plan_meta or {}).get("audio", {})
    from app.p4_planning.audio import libraries

    return {"audio_plan_id": a.audio_plan_id, "mode": a.mode, "source_audio": a.source_audio,
            "lufs_target": a.lufs_target, "subtitle_path": a.subtitle_path, "script": asvc.script_of(a),
            "items": [{"audio_item_id": it.audio_item_id, "start_time": it.start_time, "end_time": it.end_time,
                       "level_db": it.level_db, "file": _af_out(af)} for it, af in asvc.items_of(db, a)],
            "status": meta.get("status"), "error": meta.get("error"), "voiceover": meta.get("voiceover"),
            "subtitle_source": meta.get("subtitle_source"), "subtitles": meta.get("subtitles"),
            "music_search": meta.get("music_search"), "sfx_search": meta.get("sfx_search"),
            "custom_search": meta.get("custom_search"),
            "music_edit": meta.get("music_edit"), "music_generation": meta.get("music_generation"),
            "music_choice": dict(zip(("choice", "source"), auto_music.resolve(db, p), strict=True)),
            "auto_music": meta.get("auto_music"), "music_removed_by_user": bool(meta.get("music_removed_by_user")),
            "providers": {"elevenlabs": ElevenLabsTTS().enabled(), "fal": fal_adapter.enabled(),
                          "tts": get_tts().name,
                          **{lib.name: lib.enabled() for lib in libraries.libraries()}}}


class AIAudio(BaseModel):
    subtitle_source: Literal["auto", "voiceover", "original", "none"] = "auto"


@router.post("/plans/{plan_id}/audio/ai", status_code=202)
def ai_audio(plan_id: int, body: AIAudio | None = None, db: Session = Depends(get_db), _: User = Depends(editor)):
    """UC07/UC09: the model writes the voiceover script and music/SFX queries; code searches the licensed
    libraries, generates the voiceover (ElevenLabs, if configured) and the subtitles."""
    p = _draft(db, plan_id)
    if not (p.plan_meta or {}).get("template"):
        raise HTTPException(409, "the storyboard is not ready")
    asvc._set_meta(p, status="queued")
    db.commit()
    enqueue("app.p4_planning.audio.service.build_ai_audio_job", p.plan_id,
            (body.subtitle_source if body else "auto"), job_timeout=1800)
    return {"status": "queued"}


class SubtitleSource(BaseModel):
    subtitle_source: Literal["voiceover", "original", "none"]


@router.put("/plans/{plan_id}/audio/subtitles")
def set_subtitle_source(plan_id: int, body: SubtitleSource, db: Session = Depends(get_db),
                        user: User = Depends(editor)):
    p = _draft(db, plan_id)
    asvc._set_meta(p, subtitle_source=body.subtitle_source)
    asvc._log(p, user.user_id, "subtitle_source", after=body.subtitle_source)
    db.commit()
    return {"subtitle_source": body.subtitle_source}


class TrackSearch(BaseModel):
    query: str
    category: Literal["music", "sound_effect"] = "music"


@router.post("/plans/{plan_id}/audio/search")
def search(plan_id: int, body: TrackSearch, db: Session = Depends(get_db), _: User = Depends(editor)):
    """UC08: search the royalty-free libraries (licenses allowing commercial use only)."""
    return asvc.search_tracks(db, _draft(db, plan_id), body.query, body.category)


class TrackSelect(BaseModel):
    provider: str | None = None
    external_id: str | None = None
    audio_file_id: int | None = None
    kind: Literal["music", "sfx"] = "music"
    slot_number: int | None = None
    beat_align: bool = True


@router.post("/plans/{plan_id}/audio/tracks")
def select_track(plan_id: int, body: TrackSelect, db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC08: place a library candidate (downloaded with its license record) or an uploaded file."""
    p = _draft(db, plan_id)
    try:
        if body.audio_file_id is not None:
            af = db.get(AudioFile, body.audio_file_id)
            if af is None:
                raise HTTPException(404, "audio file not found")
        else:
            cand = asvc._find_candidate(p, body.provider or "", body.external_id or "")
            if cand is None:
                raise HTTPException(404, "candidate not found in this plan's searches")
            af = asvc.import_candidate(db, cand, body.kind)
        res = asvc.use_track(db, p, af, user.user_id, body.slot_number, body.beat_align)
        if af.type == "music":  # F5b: model observation (GLM + Gemini) runs in the background, code-only until then
            enqueue("app.p4_planning.audio.service.analyze_job", af.audio_file_id, p.plan_id, job_timeout=900)
        return res
    except asvc.AudioError as e:
        raise HTTPException(422, str(e)) from e


@router.delete("/plans/{plan_id}/audio/items/{item_id}")
def delete_item(plan_id: int, item_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    asvc.remove_item(db, _draft(db, plan_id), item_id, user.user_id)
    return {"deleted": item_id}


class ScriptEdit(BaseModel):
    lines: dict[int, str]  # slot_id -> text


@router.patch("/plans/{plan_id}/audio/script")
def patch_script(plan_id: int, body: ScriptEdit, db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC12: edit voiceover lines (word limits and claim terms checked); FEEDBACK + change log (R6)."""
    try:
        return asvc.edit_script(db, _draft(db, plan_id), body.lines, user.user_id)
    except (asvc.AudioError, PlanningError) as e:
        raise HTTPException(422, str(e)) from e


@router.post("/audio-files", status_code=201)
def upload_audio_file(kind: Literal["music", "sfx"] = Form(...), license: str = Form(...),
                      attribution_text: str | None = Form(None), rights_confirmed: bool = Form(False),
                      source: str | None = Form(None), file: UploadFile = File(...),
                      db: Session = Depends(get_db), _: User = Depends(editor)):
    """UC08 custom music / sound effect; a license record is mandatory (R9)."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXT:
        raise HTTPException(422, f"audio type {ext or '(none)'} not allowed; use {sorted(AUDIO_EXT)}")
    import uuid

    rel = f"audio_library/upload_{uuid.uuid4().hex}{ext}"
    storage.save_stream(rel, file.file)
    try:
        af = asvc.upload_audio(db, rel, kind, license.strip().lower(), attribution_text, rights_confirmed, source)
    except asvc.AudioError as e:
        storage.abspath(rel).unlink(missing_ok=True)
        raise HTTPException(422, str(e)) from e
    return _af_out(af)


@router.get("/audio-files")
def list_audio_files(type: Literal["music", "sfx", "voiceover"] | None = None, db: Session = Depends(get_db),
                     _: User = Depends(current_user)):
    """D9 audio library. ``type=music`` returns the music library (uploaded, downloaded, generated) with analysis."""
    if type == "music":
        return asvc.music_library(db)
    q = select(AudioFile).order_by(AudioFile.audio_file_id.desc())
    if type:
        q = q.where(AudioFile.type == type)
    return [_af_out(a) for a in db.scalars(q)]


# ----------------------------------------------------------------------------- F5b music generation
@router.get("/audio/models")
def audio_models(_: User = Depends(current_user)):
    """Fal.AI music and TTS models: the model in use comes from llm.json (ai-providers), request mappings from
    audio.json."""
    a = load_settings("audio")
    fm, ft = a.get("fal_music"), a.get("fal_tts")
    return {"fal_enabled": fal_adapter.enabled(), "music_sources": a.get("music_sources"),
            "music": {"default": _model_or_none("music_generation"), "models": fm["models"]},
            "tts": {"provider": a.get("voiceover").get("provider"), "default": _model_or_none("tts"),
                    "models": ft["models"], "default_voices": ft["default_voices"],
                    # F5c: preset voices per model family (no cloning), price per 1k characters, per-plan cap
                    "voices": ft.get("voices", {}),
                    "price_per_1k_chars": {m: (load_settings("fal").get("pricing").get(m) or {}).get("usd")
                                           for m in ft["models"]},
                    "max_usd_per_plan": a.get("voiceover").get("max_usd_per_plan")}}


def _model_or_none(task: str) -> str | None:
    try:
        return fal_adapter.model_for(task)
    except Exception:  # noqa: BLE001
        return None


class MusicGenerate(BaseModel):
    model: str | None = None


@router.post("/plans/{plan_id}/audio/music/generate", status_code=202)
def music_generate(plan_id: int, body: MusicGenerate | None = None, db: Session = Depends(get_db),
                   user: User = Depends(editor)):
    """Claude writes the music description, code fixes length/BPM/sections, Fal generates, code analyses and
    places the track (licence = generated)."""
    p = _draft(db, plan_id)
    if not (p.plan_meta or {}).get("template"):
        raise HTTPException(409, "the storyboard is not ready")
    model = body.model if body else None
    if model and model not in load_settings("audio").get("fal_music")["models"]:
        raise HTTPException(422, f"unknown music model '{model}'")
    if not fal_adapter.enabled():
        raise HTTPException(409, "FAL_KEY is not set: AI music cannot be generated (library music still works)")
    prev = asvc._meta(p).get("music_generation") or {}
    # a paid track whose run stopped stays referenced, so the job reuses it instead of paying again
    asvc._set_meta(p, music_generation={**prev, "status": "queued"} if asvc.paid_unfinished(db, p)
                   else {"status": "queued", "model": model})
    db.commit()
    enqueue("app.p4_planning.audio.service.generate_music_job", p.plan_id, model, user.user_id,
            job_timeout=auto_music.cfg()["timeouts"]["job_sec"])
    return {"status": "queued"}


class Analyze(BaseModel):
    plan_id: int | None = None


@router.post("/audio-files/{audio_file_id}/analyze", status_code=202)
def analyze_audio_file(audio_file_id: int, body: Analyze | None = None, db: Session = Depends(get_db),
                       _: User = Depends(editor)):
    af = db.get(AudioFile, audio_file_id)
    if af is None or af.type != "music":
        raise HTTPException(404, "music file not found")
    enqueue("app.p4_planning.audio.service.analyze_job", af.audio_file_id, body.plan_id if body else None,
            job_timeout=900)
    return {"status": "queued"}


@router.get("/plans/{plan_id}/audio/files/{audio_file_id}/stream")
def stream_audio_file(plan_id: int, audio_file_id: int, t: str = Query(...), db: Session = Depends(get_db)):
    """Preview of a track used or offered in this plan (internal use only)."""
    p = _plan(db, plan_id)
    _check_token(t, db.get(Brief, p.brief_id).project_id)
    af = db.get(AudioFile, audio_file_id)
    if af is None or not storage.abspath(af.file_path).is_file():
        raise HTTPException(404, "audio file not found")
    return FileResponse(storage.abspath(af.file_path))


@router.get("/plans/{plan_id}/audio/subtitles.srt", response_class=PlainTextResponse)
def subtitles_srt(plan_id: int, t: str = Query(...), db: Session = Depends(get_db)):
    p = _plan(db, plan_id)
    _check_token(t, db.get(Brief, p.brief_id).project_id)
    path = storage.abspath(f"plans/{p.plan_id}/audio/subtitles.srt")
    if not path.is_file():
        raise HTTPException(404, "no subtitles yet")
    return PlainTextResponse(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- F5b music choice (Off / Library / AI)
class MusicChoice(BaseModel):
    choice: Literal["off", "library", "ai"] | None = None  # null clears this level (the next level applies)


def _choice_err(e: Exception) -> HTTPException:
    return HTTPException(422, str(e))


@router.get("/projects/{project_id}/music-choice")
def get_project_music(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    if db.get(Project, project_id) is None:
        raise HTTPException(404, "project not found")
    own = auto_music.choice_of("project", project_id)
    default = auto_music.cfg()["default_choice"]
    return {"project_id": project_id, "own": own, "choice": own or default, "source": "project" if own else "default",
            "choices": auto_music.cfg()["choices"]}


@router.put("/projects/{project_id}/music-choice")
def put_project_music(project_id: int, body: MusicChoice, db: Session = Depends(get_db),
                      user: User = Depends(editor)):
    if db.get(Project, project_id) is None:
        raise HTTPException(404, "project not found")
    try:
        auto_music.set_choice("project", project_id, body.choice, user.user_id)
    except auto_music.MusicChoiceError as e:
        raise _choice_err(e) from e
    return get_project_music(project_id, db, user)


@router.get("/briefs/{brief_id}/music-choice")
def get_brief_music(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    b = db.get(Brief, brief_id)
    if b is None:
        raise HTTPException(404, "brief not found")
    choice, src = auto_music.resolve_brief(b)
    return {"brief_id": brief_id, "own": auto_music.choice_of("brief", brief_id), "choice": choice, "source": src,
            "choices": auto_music.cfg()["choices"]}


@router.put("/briefs/{brief_id}/music-choice")
def put_brief_music(brief_id: int, body: MusicChoice, db: Session = Depends(get_db), user: User = Depends(editor)):
    if db.get(Brief, brief_id) is None:
        raise HTTPException(404, "brief not found")
    try:
        auto_music.set_choice("brief", brief_id, body.choice, user.user_id)
    except auto_music.MusicChoiceError as e:
        raise _choice_err(e) from e
    return get_brief_music(brief_id, db, user)


@router.get("/plans/{plan_id}/audio/music-choice")
def get_plan_music(plan_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    p = _plan(db, plan_id)
    choice, src = auto_music.resolve(db, p)
    meta = (p.plan_meta or {}).get("audio", {})
    return {"plan_id": plan_id, "own": meta.get("music_choice"), "choice": choice, "source": src,
            "choices": auto_music.cfg()["choices"], "auto_music": meta.get("auto_music"),
            "music_removed_by_user": bool(meta.get("music_removed_by_user")),
            "max_usd_per_plan": auto_music.cfg()["max_usd_per_plan"]}


@router.put("/plans/{plan_id}/audio/music-choice")
def put_plan_music(plan_id: int, body: MusicChoice, db: Session = Depends(get_db), user: User = Depends(editor)):
    """The plan's own choice (works on approved plans too: music does not change the storyboard). On an approved
    plan the new choice is applied at once (same idempotent job as after approval)."""
    p = _plan(db, plan_id)
    try:
        auto_music.set_plan_choice(db, p, body.choice, user.user_id)
    except auto_music.MusicChoiceError as e:
        raise _choice_err(e) from e
    if p.status == "approved":
        auto_music.after_approval(db, p, user.user_id)
    return get_plan_music(plan_id, db, user)


@router.post("/plans/{plan_id}/audio/music/auto", status_code=202)
def run_plan_music(plan_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    """Run the plan's music choice now, also when the music was removed earlier (an explicit request)."""
    p = _plan(db, plan_id)
    if not (p.plan_meta or {}).get("template"):
        raise HTTPException(409, "the storyboard is not ready")
    choice, _src = auto_music.resolve(db, p)
    if choice == "ai" and not fal_adapter.enabled():
        raise HTTPException(409, "FAL_KEY is not set: AI music cannot be generated (choose library or off)")
    asvc._set_meta(p, music_removed_by_user=False)
    db.commit()
    return auto_music.after_approval(db, p, user.user_id, force=True)
