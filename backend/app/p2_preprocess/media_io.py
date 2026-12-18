"""FFmpeg/ffprobe helpers for DFD 2.0 (metadata, 720p proxy, frames, segments)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise MediaError(f"{cmd[0]} failed: {p.stderr[-800:]}")
    return p.stdout


def probe(path: Path) -> dict:
    """Duration, frame rate, resolution and whether the file has an audio stream."""
    out = json.loads(_run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                           str(path)]))
    v = next((s for s in out.get("streams", []) if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in out.get("streams", []))
    if v is None:
        raise MediaError("no video stream")
    fps = None
    num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").partition("/")
    if den and float(den) > 0:
        fps = round(float(num) / float(den), 3)
    w, h = int(v.get("width", 0)), int(v.get("height", 0))
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = abs(int(sd["rotation"]))
    if rot in (90, 270):
        w, h = h, w
    dur = float(out.get("format", {}).get("duration") or v.get("duration") or 0)
    return {"duration_sec": round(dur, 3), "frame_rate": fps, "width": w, "height": h,
            "resolution": f"{w}x{h}", "has_audio": has_audio}


def probe_image(path: Path) -> dict:
    out = json.loads(_run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)]))
    v = out["streams"][0]
    return {"resolution": f"{v.get('width')}x{v.get('height')}"}


def make_proxy(src: Path, dst: Path, cfg: dict, has_audio: bool) -> None:
    """Shorter side scaled to cfg['short_side'] (720p proxy, report §3.3.1)."""
    s = cfg["short_side"]
    vf = f"scale='if(lt(iw,ih),{s},-2)':'if(lt(iw,ih),-2,{s})'"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-c:v", cfg["codec"], "-preset", cfg["preset"],
           "-crf", str(cfg["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    cmd += ["-c:a", "aac", "-b:a", cfg["audio_bitrate"]] if has_audio else ["-an"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run([*cmd, str(dst)])


def extract_frame(src: Path, t: float, dst: Path, width: int, quality: int = 85) -> None:
    q = max(2, min(31, round(31 - quality * 0.29)))  # map 0-100 to ffmpeg qscale 31-2
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", "1",
          "-vf", f"scale={width}:-2", "-q:v", str(q), str(dst)])


def cut_segment(src: Path, start: float, end: float, dst: Path) -> None:
    """Re-encoded cut so the segment starts exactly at `start` (timestamps then begin at 0)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-an",
          "-movflags", "+faststart", str(dst)])


def extract_audio_wav(src: Path, dst: Path, sample_rate: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sample_rate), str(dst)])
