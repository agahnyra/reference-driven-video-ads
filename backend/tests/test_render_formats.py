"""The 1:1 format, the pillar layout on square/landscape canvases and the full-bleed pixel floor
(no deep crops of low-resolution sources)."""
from pathlib import Path

import numpy as np

from app.core.rules import load_settings
from app.p5_render.ffmpeg import Join, RenderJob, Segment, segment_video
from app.p5_render.reframe import choose_fg_aspect, cover_upscale, plan_layout, window_for

RC = load_settings("style").get("reframe")
LOW_RES, UHD = (576, 1024), (3840, 2160)


def test_one_by_one_is_a_render_format_with_safe_zones():
    assert load_settings("render").get("formats")["1:1"] == [1080, 1080]
    assert "1:1" in load_settings("style").get("safe_zones")["tiktok"]


def test_pixel_floor_and_content_pick_the_layout():
    up = RC["max_full_bleed_upscale"]
    assert cover_upscale((1920, 1080), LOW_RES) > up > cover_upscale((1080, 1080), LOW_RES) == 1080 / 576
    assert plan_layout([0.95], "16:9", RC, [cover_upscale((1920, 1080), UHD)]) == "full_bleed"  # 4K source: x0.5
    assert plan_layout([0.95], "16:9", RC, [cover_upscale((1920, 1080), LOW_RES)]) == "pillar"  # 576x1024 source: x3.33
    assert plan_layout([0.95], "1:1", RC, [1.875]) == "full_bleed"
    assert plan_layout([0.95, 0.6], "1:1", RC, [1.0, 1.0]) == "pillar"  # content lost in the square crop
    assert plan_layout([0.95], "9:16", RC, [2.5]) == "stacked"  # the floor also holds on a portrait canvas
    assert plan_layout([0.95], "9:16", RC, [1.875]) == "full_bleed"  # the 576x1024 source fills 9:16
    assert plan_layout([0.95], "9:16", RC) == "full_bleed"  # callers without upscales: content alone decides


def test_pillar_aspect_is_from_the_list_and_frames_the_full_source_height():
    e = np.zeros((32, 18))
    e[8:24, 6:12] = 1.0  # a centred subject in a vertical source
    fa = choose_fg_aspect([e], [LOW_RES], [0.5], "16:9", RC, kind="pillar")
    assert fa in RC["pillar"]["16:9"]["fg_aspects"]
    w = window_for(e, "pillar", (1920, 1080), LOW_RES, 0.5, "16:9", RC, [9, 16])
    # 9:16 of a 9:16 source: the window keeps that aspect and tightens around the subject no further than the
    # source-pixel floor (min_source_px_per_output_px at full canvas height)
    assert abs(w.w - w.h) < 0.02 and w.h >= max(RC["min_window_share"], 1080 * RC["min_source_px_per_output_px"]
                                                / 1024) - 0.02


def _seg(**kw) -> Segment:
    return Segment(src=Path("a.mp4"), v_in=0.0, v_len=1.0, a_in=0.0, a_len=1.0, length=1.0, has_audio=False,
                   crop=(0, 0, 576, 1024), bg_crop=(0, 350, 576, 324), **kw)


def test_pillar_graph_places_the_foreground_and_stacked_is_unchanged(tmp_path: Path):
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    cfg["output"] = {**cfg["output"], "width": 1920, "height": 1080}
    job = RenderJob(segments=[_seg()], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg, joins=[],
                    layout="pillar", pillar=(656, 608))
    g = ";".join(segment_video(0, job.segments[0], job))
    assert "scale=608:1080:flags=lanczos" in g and "overlay=656:0" in g
    cfg["output"] = {**cfg["output"], "width": 1080, "height": 1920}
    st = RenderJob(segments=[_seg()], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg, joins=[],
                   layout="stacked", fg=(490, 1080))
    g = ";".join(segment_video(0, st.segments[0], st))
    assert "scale=1080:1080:flags=lanczos" in g and "overlay=0:490" in g
    _ = Join  # the joins list is empty for one segment
