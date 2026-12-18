"""Every render and QA ffmpeg pass is held to render.ffmpeg_threads (host capped at 8 GB)."""
import subprocess

from app.p5_render.ffmpeg import capped


def test_cap_on_filters_every_input_and_the_output():
    cmd = capped(["ffmpeg", "-y", "-v", "error", "-i", "a.mp4", "-i", "b.wav", "-c:v", "libx264", "out.mp4"])
    assert cmd[:5] == ["ffmpeg", "-filter_complex_threads", "4", "-filter_threads", "4"]
    assert cmd.count("-threads") == 3 and cmd[-3:] == ["-threads", "4", "out.mp4"]
    assert cmd[cmd.index("a.mp4") - 3: cmd.index("a.mp4")] == ["-threads", "4", "-i"]
    assert capped(["ffprobe", "x"]) == ["ffprobe", "x"]


def test_capped_command_runs():
    cmd = capped(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=0.5",
                  "-vf", "format=gray", "-f", "null", "-"])
    assert subprocess.run(cmd, capture_output=True).returncode == 0
