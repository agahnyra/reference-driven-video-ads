"""Overlay geometry for every channel and format (R7): the progress bar spans the full canvas width flush at the very
top in every format (there is no separate header lane), headlines (every animation state), callout labels, the
closing CTA and subtitles stay inside the content safe zone and clear of the bar. Pure geometry plus rendered ffmpeg
checks of the bar's fill and of a split overview."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio.subtitles import to_ass
from app.p5_render.callouts import label_box, ring_inside
from app.p5_render.effects import BarBox, content_safe, progress_bar_box, progress_bar_filter
from app.p5_render.endcard import cta_only_layer
from app.p5_render.ffmpeg import RenderJob, Segment, build_command
from app.p5_render.framing import choose
from app.p5_render.style import resolve
from app.p5_render.textstyle import text_layer

FORMATS = {k: tuple(v) for k, v in load_settings("render").get("formats").items()}
CHANNELS = sorted(load_settings("style").get("safe_zones"))
PCFG = load_settings("edit_tools").get("progress_bar_layout")
RC = load_settings("edit_tools").get("render")
COMBOS = [(ch, ar, pos) for ch in CHANNELS for ar in FORMATS for pos in ("top", "bottom")]


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _rect(box: BarBox) -> tuple[int, int, int, int]:
    return box.x, box.y, box.x + box.w, box.y + box.h


def _inside(r, safe: dict, W: int, H: int, tol: float = 1.0) -> bool:
    return (r[0] >= safe["side"] * W - tol and r[2] <= (1 - safe["side"]) * W + tol
            and r[1] >= safe["top"] * H - tol and r[3] <= (1 - safe["bottom"]) * H + tol)


@pytest.mark.parametrize("ch,ar,pos", COMBOS)
def test_progress_bar_sits_on_a_clean_edge(ch, ar, pos):
    W, H = FORMATS[ar]
    st = resolve("conversion", ch, None, ar)
    box = progress_bar_box(W, H, ar, pos, st.safe, PCFG)
    assert box.h % 2 == 0 and box.h == max(4, int(round(PCFG["height_share"] * min(W, H) / 2)) * 2)
    # full canvas width, flush at the very top, whatever position the edit tool asked for
    assert (box.x, box.y, box.w, box.anchor, box.position) == (0, 0, W, "canvas_edge", "top"), (ar, pos, box)


@pytest.mark.parametrize("ch,ar,pos", COMBOS)
def test_overlays_stay_in_the_content_safe_zone_and_clear_of_the_bar(ch, ar, pos, tmp_path):
    W, H = FORMATS[ar]
    st = resolve("conversion", ch, None, ar)
    box = progress_bar_box(W, H, ar, pos, st.safe, PCFG)
    bar = _rect(box)
    ts = content_safe(st.safe, box, H, PCFG["content_gap_share"])
    gap = PCFG["content_gap_share"] * H
    assert ts["top"] >= st.safe["top"] and ts["bottom"] >= st.safe["bottom"]
    if box.position == "top":
        assert ts["top"] * H >= bar[3] + gap - 1
    else:
        assert (1 - ts["bottom"]) * H <= bar[1] - gap + 1

    # headline over the picture, and in a band above a stacked foreground
    _, info = text_layer("Unlock farms, mines and towers", st.text, st.brand, (W, H), ts, None, True, "Hexlon",
                         0.0, 0.2, False, 5, tmp_path / "t1", "t1")
    assert _inside(info["block"], ts, W, H, 2) and not _overlap(info["block"], bar), info["block"]
    band = (int(ts["top"] * H), int(ts["top"] * H + 0.2 * H))
    _, info = text_layer("Build your town", st.text, st.brand, (W, H), ts, band, False, "Hexlon", 0.0, 0.2, False, 5,
                         tmp_path / "t2", "t2")
    assert band[0] - 1 <= info["block"][1] and not _overlap(info["block"], bar)

    # callout labels around shapes anywhere in the picture
    r = RC["callout_ring_share"] * min(W, H) / 2
    for cx, cy in ((0.1, 0.05), (0.5, 0.2), (0.9, 0.5), (0.5, 0.8), (0.2, 0.97)):
        for shape in ("ring", "arrow", "box", "none"):
            lb = label_box(shape, (cx * W, cy * H), r, "Choose a reward", (W, H), ts, RC)
            assert _inside(lb, ts, W, H) and not _overlap(lb, bar), (shape, cx, cy, lb)

    # the closing CTA (no end card) and the subtitles
    _, cinfo = cta_only_layer("Play free now", st.end, st.brand, (W, H), ts, 0.0, 0.4, 5, tmp_path / "c")
    assert _inside(cinfo["box"], ts, W, H) and not _overlap(cinfo["box"], bar)
    ass = to_ass([], W, H, load_settings("audio").get("subtitles"), ts["bottom"])
    margin_v = int(next(x for x in ass.splitlines() if x.startswith("Style:")).split(",")[-2])
    assert H - margin_v <= (1 - st.safe["bottom"]) * H and (box.position == "top" or H - margin_v <= bar[1])



@pytest.mark.parametrize("ar", list(FORMATS))
def test_callout_rings_under_the_app_ui_are_not_drawn(ar):
    """A ring in the Reels caption/CTA band or header would be covered (seen in live renders): ring_inside says no."""
    W, H = FORMATS[ar]
    st = resolve("conversion", "instagram_reels", None, ar)
    r = RC["callout_ring_share"] * min(W, H) / 2
    assert ring_inside((W / 2, H / 2), r, (W, H), st.safe)
    assert not ring_inside((300, (1 - st.safe["bottom"]) * H + r / 2), r, (W, H), st.safe)  # caption band
    assert not ring_inside((W / 2, st.safe["top"] * H), r, (W, H), st.safe)  # header
    assert not ring_inside((st.safe["side"] * W, H / 2), r, (W, H), st.safe)  # side margin

def test_progress_bar_anchors_every_format_on_the_canvas_edge():
    assert set(FORMATS) <= set(PCFG["anchor"]) and all(PCFG["anchor"][ar] == "canvas_edge" for ar in FORMATS)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_bar_fill_grows_inside_its_box_over_a_dark_track(tmp_path):
    W, H = 180, 320
    box = progress_bar_box(W, H, "9:16", "top", {"top": 0.14, "bottom": 0.35, "side": 0.08}, PCFG)
    src, ov, track = progress_bar_filter(box, "#FF0000", PCFG, 2.0, 10)
    out = tmp_path / "f_%d.png"
    graph = (f"color=c=white:s={W}x{H}:r=10:d=2.4[m];{src}[pbs];[m]{track}null[pbt];[pbt][pbs]{ov},"
             "select='eq(n\\,5)+eq(n\\,15)+eq(n\\,22)'")
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex", graph, "-vsync", "0", str(out)], check=True)
    from PIL import Image

    y = box.y + box.h // 2
    frames = [Image.open(tmp_path / f"f_{k}.png").convert("RGB") for k in (1, 2, 3)]

    def red_to(im):  # right end of the fill on the bar's middle row
        xs = [x for x in range(W) if im.getpixel((x, y))[0] > 200 and im.getpixel((x, y))[1] < 80]
        return (min(xs), max(xs)) if xs else None

    a, b = red_to(frames[0]), red_to(frames[1])
    assert a and b and a[0] >= box.x and b[1] <= box.x + box.w and b[1] > a[1]  # grows, never leaves the box
    assert frames[0].getpixel((box.x + box.w - 2, y))[0] < 200  # the unfilled part shows the dark track
    assert frames[0].getpixel((W // 2, box.y + box.h + 2)) == (255, 255, 255)  # nothing below the bar
    assert frames[2].getpixel((W // 2, y)) == (255, 255, 255)  # gone after `until` (the end card)


# --- framing helpers -------------------------------------------------------------------------------------------

def _blob(cx, cy, w, h, rows=54, cols=96):
    e = np.full((rows, cols), 1e-4)
    r0, r1 = int((cy - h / 2) * rows), int((cy + h / 2) * rows)
    c0, c1 = int((cx - w / 2) * cols), int((cx + w / 2) * cols)
    e[max(0, r0):r1, max(0, c0):c1] += 1
    return e / e.sum()


SCENES = {  # content maps that pick each mode without a lane (test_framing.py)
    "compact_centre": (_blob(0.5, 0.45, 0.2, 0.5), {}),  # fill
    "bottom_hand": (_blob(0.5, 0.45, 0.3, 0.4) + 2 * _blob(0.5, 0.88, 0.35, 0.16), {}),  # tall 2:3
    "dense_under_headline": (_blob(0.5, 0.55, 0.3, 0.9), {"text_box": (140, 316, 940, 536)}),
    "wide_ui_panel": (_blob(0.5, 0.45, 0.9, 0.5), {"static_share": 0.9, "length": 3.0}),
    "small_ui": (_blob(0.6, 0.4, 0.12, 0.2), {"static_share": 0.55, "length": 3.0}),
    "cluttered": (_blob(0.5, 0.5, 0.6, 0.6), {"clutter": True}),
    "forced_fill": (_blob(0.5, 0.45, 0.2, 0.5), {"forced": "fill"}),
    "forced_split": (_blob(0.6, 0.4, 0.12, 0.2), {"forced": "split", "static_share": 0.9, "length": 3.0}),
}


def _choose(e, W, H, **kw):
    fcfg = load_settings("edit_tools").get("framing")
    rcfg = load_settings("style").get("reframe")
    args = dict(prefer=["fill", "tall", "split", "stacked"], role="usage", clutter=False, static_share=0.0,
                length=2.0, anchor_x=0.5, direction=None)
    return choose(e, [], (3840, 2160), (W, H), "9:16", fcfg, rcfg, **{**args, **kw})


@pytest.mark.parametrize("ar", list(FORMATS))
@pytest.mark.parametrize("style", list(load_settings("text_styles").get("styles")))
def test_no_headline_state_touches_the_bar(ar, style, tmp_path):
    """Every animation state of every text style (the layer's union box over all frames: pop, slam and slide
    overshoot included) stays below the full-width top bar."""
    W, H = FORMATS[ar]
    st = resolve("conversion", "instagram_reels" if ar == "9:16" else "meta_ads", None, ar,
                 overrides={"text_style": style})
    box = progress_bar_box(W, H, ar, "top", st.safe, PCFG)
    ts = content_safe(st.safe, box, H, PCFG["content_gap_share"])
    for first in (True, False):
        _, info = text_layer("Reach the exit before energy runs out", st.text, st.brand, (W, H), ts, None, True,
                             "Hexlon", 0.0, 1.2, first, 10, tmp_path / f"{style}{first}", "t")
        if info["background"] == "band":  # a soft full-width band may run under the bar (drawn on top of it,
            assert info["block"][1] >= box.y + box.h, (style, ar, info["block"])  # build_command); the text may not
        else:
            assert info["layer"]["box"][1] >= box.y + box.h, (style, ar, info["layer"]["box"])


def test_framing_without_a_lane_may_use_the_full_canvas():
    """The old header lane is gone: a compact centred scene fills the canvas again (the picture keeps its size)."""
    W, H = FORMATS["9:16"]
    assert _choose(SCENES["compact_centre"][0], W, H).mode == "fill"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_split_overview_with_a_strip_above_renders(tmp_path):
    src = tmp_path / "g.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=2", "-c:v", "libx264",
                    "-preset", "ultrafast", "-y", str(src)], check=True)
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    cfg["output"] = {**cfg["output"], "width": 180, "height": 320, "fps": 15}
    cfg["loudness"] = {**cfg["loudness"], "mode": "single_pass"}
    seg = Segment(src=src, v_in=0.0, v_len=1.0, a_in=0.0, a_len=1.0, length=1.0, has_audio=False,
                  crop=(90, 20, 140, 140), overview_h=100, overview_top=30, divider_px=2, divider_color="0xFFD23F")
    job = RenderJob(segments=[seg], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg, joins=[], layout="full_bleed")
    cmd = build_command(job)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "vstack=inputs=3" in fc and "drawbox=x=0:y=129:w=iw:h=2" in fc and "scale=180:30" in fc
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            "-select_streams", "v", str(job.out)], capture_output=True, text=True)
    assert probe.stdout.strip() == "180,320"
