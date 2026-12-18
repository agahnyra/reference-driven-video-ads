"""Build the synthetic ~8-minute MIXED test video and its ground truth (Gate 1 of the ingest tests).

The pieces come from rights-cleared project footage (MEDIA.rights_cleared, UC03) and from voiceover lines this
system generated earlier (TTS cache). Deliberate degradations are added with FFmpeg so that the long-footage
ingest (L1 measurements, L2 pre-LLM rejection, L3 long-shot windows, L5 speech, L6 near duplicates, L7 fast cuts)
can be checked against known answers before real long footage is processed.

The degradation strengths below are test-fixture definitions, not pipeline rules: the pipeline never reads them.

Usage (api container):  python scripts/make_synthetic_mixed.py [--out synthetic/mixed_v1] [--threads 4]
Writes storage/<out>/mixed.mp4, storage/<out>/ground_truth.json and the per-part files under storage/<out>/parts/.
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

from sqlalchemy import select

from app.core import storage
from app.core.db import SessionLocal
from app.models import Media, Shot

W, H, FPS, SR = 1280, 720, 30, 48000
BASE_VF = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"

# Degradations (FFmpeg video filters applied after the source is scaled to 1280x720).
SHAKE_HEAVY = ("scale=1440:810,crop=1280:720:x='80+70*sin(n*1.9)+40*sin(n*4.3)':"
               "y='45+35*cos(n*2.7)+20*sin(n*5.1)'")
SHAKE_MILD = "scale=1320:742,crop=1280:720:x='20+8*sin(n*0.35)':y='11+5*cos(n*0.45)'"
DEGRADE = {
    "none": "",
    "blur_heavy": "gblur=sigma=14",
    "blur_mild": "gblur=sigma=1.2",
    "shake_heavy": SHAKE_HEAVY,
    "shake_mild": SHAKE_MILD,
    "dark_heavy": "lutyuv=y='val*0.12'",
    "over_heavy": "lutyuv=y='clip(val*2.6+30,0,255)'",
    "near_dup": f"crop=iw*0.94:ih*0.94,eq=saturation=1.15:brightness=0.02,{BASE_VF}",
}

# kind: what the part is; label: what the ingest should do with it (reject = never sent to the model).
# src: (media_id, in_sec, out_sec); slow: time stretch factor; tail_blur_from: blur only after this part second.
PARTS: list[dict] = [
    {"kind": "fast_zoom_cuts", "label": "keep", "src": (12, 0.0, 19.4),
     "note": "trailer with fast zoom cuts that ContentDetector 27 missed (clip 174, Ç-38)"},
    {"kind": "multi_shot_montage", "label": "keep", "src": (33, 0.0, 33.9)},
    {"kind": "blur_heavy", "label": "reject", "reason": "blur", "src": (40, 0.0, 12.0), "fx": "blur_heavy"},
    {"kind": "clean", "label": "keep", "src": (3, 0.0, 17.0)},
    {"kind": "black", "label": "reject", "reason": "black", "dur": 6.0, "silent": True},
    {"kind": "shake_heavy", "label": "reject", "reason": "shake", "src": (45, 0.0, 12.0), "fx": "shake_heavy"},
    {"kind": "blur_mild", "label": "keep", "src": (36, 0.0, 16.9), "fx": "blur_mild",
     "note": "mild softness must not be rejected"},
    {"kind": "dark_heavy", "label": "reject", "reason": "underexposed", "src": (31, 0.0, 12.0), "fx": "dark_heavy"},
    {"kind": "night_scene", "label": "keep", "src": (27, 0.0, 13.0),
     "note": "intentionally dark night gameplay must not be rejected"},
    {"kind": "frozen", "label": "reject", "reason": "frozen", "still_of": (25, 4.0), "dur": 10.0, "silent": True},
    {"kind": "long_single_shot", "label": "keep", "src": (7, 0.0, 17.4), "slow": 4.3,
     "note": "one continuous ~75 s shot (4.3x slow motion of one gameplay take)"},
    {"kind": "talking", "label": "keep", "src": (15, 0.0, 14.9), "src2": (23, 0.0, 14.2), "speech_lines": 7},
    {"kind": "over_heavy", "label": "reject", "reason": "overexposed", "src": (47, 0.0, 12.0), "fx": "over_heavy"},
    {"kind": "shake_mild", "label": "keep", "src": (43, 0.0, 12.1), "fx": "shake_mild",
     "note": "light handheld-like drift must not be rejected"},
    {"kind": "dead_air", "label": "keep", "src": (5, 0.0, 13.6), "silent": True,
     "note": "menu screen with no sound: silence is measured, not a rejection reason"},
    {"kind": "duplicate_exact", "label": "keep", "src": (33, 5.0, 15.0), "dup_of_part": 1, "dup_src_in": 5.0},
    {"kind": "duplicate_near", "label": "keep", "src": (3, 2.0, 12.0), "fx": "near_dup", "dup_of_part": 3,
     "dup_src_in": 2.0},
    {"kind": "clean", "label": "keep", "src": (20, 0.0, 27.9)},
    {"kind": "clean", "label": "keep", "src": (22, 0.0, 27.9)},
    {"kind": "blur_tail", "label": "reject_tail", "reason": "blur", "src": (42, 0.0, 11.5), "fx": "blur_heavy",
     "tail_blur_from": 5.0, "note": "sharp for 5 s, then heavily blurred inside the same shot"},
    {"kind": "clean", "label": "keep", "src": (13, 0.0, 36.3)},
    {"kind": "clean", "label": "keep", "src": (41, 0.0, 28.5)},
    {"kind": "shake_heavy", "label": "reject", "reason": "shake", "src": (38, 0.0, 10.0), "fx": "shake_heavy"},
    {"kind": "clean", "label": "keep", "src": (21, 0.0, 26.1)},
    {"kind": "talking", "label": "keep", "src": (46, 0.0, 12.0), "speech_lines": 4},
]


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:6])} ... failed: {p.stderr[-1500:]}")
    return p.stdout


def probe_dur(path: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


def has_audio(path: Path) -> bool:
    out = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
               str(path)])
    return bool(out.strip())


def tts_lines(n_needed: int) -> list[Path]:
    files = sorted(glob.glob(str(storage.abspath("audio_library/tts_cache")) + "/*.mp3"))
    durs = sorted(((probe_dur(Path(f)), f) for f in files), reverse=True)
    return [Path(f) for d, f in durs if 1.5 <= d <= 3.7][:n_needed]


def video_part(i: int, p: dict, media: dict[int, Media], parts_dir: Path, threads: int) -> tuple[Path, float]:
    """Video-only part with an exact frame count."""
    out = parts_dir / f"v_{i:02d}.mp4"
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
           "-threads", str(threads), "-an"]
    if p["kind"] == "black":
        n = round(p["dur"] * FPS)
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={FPS}",
             "-frames:v", str(n), *enc, str(out)])
        return out, n / FPS
    if "still_of" in p:
        mid, t = p["still_of"]
        png = parts_dir / f"still_{i:02d}.png"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(storage.abspath(media[mid].file_path)),
             "-frames:v", "1", "-vf", BASE_VF, str(png)])
        n = round(p["dur"] * FPS)
        run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(png),
             "-frames:v", str(n), *enc, str(out)])
        return out, n / FPS
    segs = [p["src"]] + ([p["src2"]] if "src2" in p else [])
    inputs: list[str] = []
    chains: list[str] = []
    total = 0.0
    for k, (mid, a, b) in enumerate(segs):
        inputs += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(storage.abspath(media[mid].file_path))]
        slow = p.get("slow", 1.0)
        vf = f"[{k}:v]{BASE_VF}"
        if slow != 1.0:
            vf += f",setpts={slow}*PTS"
        vf += f",fps={FPS}"
        fx = p.get("fx", "none")
        if fx != "none":
            flt = DEGRADE[fx]
            if "tail_blur_from" in p:
                flt = f"{flt}:enable='gte(t,{p['tail_blur_from']})'"
            vf += "," + flt
        chains.append(vf + f",trim=duration={(b - a) * slow:.3f},setpts=PTS-STARTPTS[v{k}]")
        total += (b - a) * slow
    if len(segs) > 1:
        graph = ";".join(chains) + ";" + "".join(f"[v{k}]" for k in range(len(segs))) + \
            f"concat=n={len(segs)}:v=1:a=0[vout]"
    else:
        graph = chains[0].replace("[v0]", "[vout]")
    n = int(total * FPS)
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[vout]",
         "-frames:v", str(n), *enc, str(out)])
    return out, n / FPS


def audio_part(i: int, p: dict, dur: float, media: dict[int, Media], parts_dir: Path,
               speech_pool: list[Path]) -> tuple[Path, list[dict]]:
    """PCM part of exactly `dur` seconds (so the concatenation stays frame-accurate). Returns speech intervals
    relative to the part start."""
    out = parts_dir / f"a_{i:02d}.wav"
    n_samples = round(dur * SR)
    silence = ["-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo"]
    if p.get("silent") or "src" not in p:
        run(["ffmpeg", "-y", "-v", "error", *silence, "-af", f"atrim=end_sample={n_samples}", "-c:a", "pcm_s16le",
             str(out)])
        return out, []
    segs = [p["src"]] + ([p["src2"]] if "src2" in p else [])
    inputs: list[str] = []
    chains: list[str] = []
    for k, (mid, a, b) in enumerate(segs):
        src = storage.abspath(media[mid].file_path)
        slow = p.get("slow", 1.0)
        length = (b - a) * slow
        if has_audio(src):
            inputs += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(src)]
            f = f"[{k}:a]aresample={SR},aformat=channel_layouts=stereo"
            tempo = 1 / slow
            while tempo < 0.5:  # atempo accepts 0.5..100 per instance
                f += ",atempo=0.5"
                tempo /= 0.5
            if abs(tempo - 1) > 1e-6:
                f += f",atempo={tempo:.5f}"
            f += f",apad,atrim=duration={length:.3f}[s{k}]"
        else:
            inputs += ["-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo:d={length:.3f}"]
            f = f"[{k}:a]anull[s{k}]"
        chains.append(f)
    base = "".join(f"[s{k}]" for k in range(len(segs)))
    graph = ";".join(chains) + ";" + (f"{base}concat=n={len(segs)}:v=0:a=1[bed]" if len(segs) > 1
                                      else f"{base}anull[bed]")
    speech: list[dict] = []
    if p.get("speech_lines"):
        lines = [speech_pool.pop(0) for _ in range(p["speech_lines"])]
        t = 1.5
        n_in = len(segs)
        mix = ["[bed]volume=0.2[bedq]"]
        labels = ["[bedq]"]
        for k, f in enumerate(lines):
            d = probe_dur(f)
            if t + d > dur - 0.5:
                break
            inputs += ["-i", str(f)]
            ms = int(t * 1000)
            mix.append(f"[{n_in + k}:a]aresample={SR},aformat=channel_layouts=stereo,adelay={ms}|{ms}[l{k}]")
            labels.append(f"[l{k}]")
            speech.append({"start": round(t, 3), "end": round(t + d, 3), "file": f.name})
            t += d + (0.45 if k % 2 == 0 else 0.9)  # short pause inside a sentence pair, longer between pairs
        graph += ";" + ";".join(mix) + ";" + "".join(labels) + \
            f"amix=inputs={len(labels)}:normalize=0:duration=first[mix];[mix]atrim=end_sample={n_samples}[aout]"
    else:
        graph += f";[bed]apad,atrim=end_sample={n_samples}[aout]"
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[aout]", "-c:a", "pcm_s16le",
         str(out)])
    return out, speech


def source_cuts(db, mid: int, a: float, b: float, slow: float) -> list[float]:
    """Detected cuts of the source inside [a, b], in part seconds (approximate: from the existing shot list)."""
    shots = db.scalars(select(Shot).where(Shot.media_id == mid).order_by(Shot.order_index)).all()
    return [round((s.start_time - a) * slow, 3) for s in shots if a + 0.05 < s.start_time < b - 0.05]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic/mixed_v1")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    out_dir = storage.abspath(args.out)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    ids = {p["src"][0] for p in PARTS if "src" in p} | {p["src2"][0] for p in PARTS if "src2" in p} | \
        {p["still_of"][0] for p in PARTS if "still_of" in p}
    media = {m.media_id: m for m in db.scalars(select(Media).where(Media.media_id.in_(ids)))}
    missing = ids - set(media)
    if missing or not all(m.rights_cleared for m in media.values()):
        raise SystemExit(f"source media missing or not rights-cleared: {sorted(missing)}")
    pool = tts_lines(sum(p.get("speech_lines", 0) for p in PARTS))
    gt_parts: list[dict] = []
    vlist, alist = [], []
    t = 0.0
    for i, p in enumerate(PARTS):
        v, dur = video_part(i, p, media, parts_dir, args.threads)
        a, speech = audio_part(i, p, dur, media, parts_dir, pool)
        vlist.append(v)
        alist.append(a)
        cuts = []
        for k, seg in enumerate([p.get("src"), p.get("src2")]):
            if seg:
                off = 0.0 if k == 0 else (p["src"][2] - p["src"][1])
                cuts += [off + c for c in source_cuts(db, seg[0], seg[1], seg[2], p.get("slow", 1.0))]
                if k == 1:
                    cuts.append(round(off, 3))
        entry = {"index": i, "start": round(t, 3), "end": round(t + dur, 3), "kind": p["kind"], "label": p["label"],
                 "reason": p.get("reason"), "fx": p.get("fx", "none"), "source": p.get("src"),
                 "source2": p.get("src2"), "slow": p.get("slow"), "silent": bool(p.get("silent")),
                 "inner_cuts": sorted(round(t + c, 3) for c in cuts),
                 "speech": [{"start": round(t + s["start"], 3), "end": round(t + s["end"], 3), "file": s["file"]}
                            for s in speech],
                 "note": p.get("note")}
        if "tail_blur_from" in p:
            entry["reject_from"] = round(t + p["tail_blur_from"], 3)
        if "dup_of_part" in p:
            entry["dup_of_part"] = p["dup_of_part"]
            entry["dup_src_in"] = p["dup_src_in"]
        gt_parts.append(entry)
        print(f"part {i:02d} {p['kind']:<20} {t:7.2f}-{t + dur:7.2f}  speech {len(speech)}", flush=True)
        t += dur
    # concatenate: video parts are identically encoded (stream copy); audio is exact PCM, encoded once
    (parts_dir / "v.txt").write_text("".join(f"file '{v.name}'\n" for v in vlist))
    (parts_dir / "a.txt").write_text("".join(f"file '{a.name}'\n" for a in alist))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(parts_dir / "v.txt"), "-c", "copy",
         str(parts_dir / "video.mp4")])
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(parts_dir / "a.txt"),
         "-c:a", "pcm_s16le", str(parts_dir / "audio.wav")])
    mixed = out_dir / "mixed.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(parts_dir / "video.mp4"), "-i", str(parts_dir / "audio.wav"),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
         str(mixed)])
    # duplicates as absolute interval pairs
    dups = []
    for e in gt_parts:
        if "dup_of_part" in e:
            o = gt_parts[e["dup_of_part"]]
            a0 = o["start"] + e["dup_src_in"] - (o["source"][1] if o["source"] else 0)
            length = e["end"] - e["start"]
            dups.append({"copy": [e["start"], e["end"]], "original": [round(a0, 3), round(a0 + length, 3)],
                         "kind": e["kind"]})
    gt = {"version": "1.0", "built_with": "backend/scripts/make_synthetic_mixed.py", "duration": round(t, 3),
          "format": {"width": W, "height": H, "fps": FPS, "audio_sr": SR},
          "parts": gt_parts,
          "reject_intervals": [{"start": e.get("reject_from", e["start"]), "end": e["end"], "reason": e["reason"],
                                "part": e["index"]} for e in gt_parts if e["label"] in ("reject", "reject_tail")],
          "speech": [s for e in gt_parts for s in e["speech"]],
          "silence_parts": [e["index"] for e in gt_parts if e["silent"]],
          "duplicates": dups,
          "hard_cuts": sorted({e["start"] for e in gt_parts[1:]} | {c for e in gt_parts for c in e["inner_cuts"]}),
          "long_single_shots": [[e["start"], e["end"]] for e in gt_parts if e["kind"] == "long_single_shot"]}
    (out_dir / "ground_truth.json").write_text(json.dumps(gt, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {mixed} ({probe_dur(mixed):.2f} s) and ground_truth.json ({t:.2f} s of parts)")


if __name__ == "__main__":
    main()
