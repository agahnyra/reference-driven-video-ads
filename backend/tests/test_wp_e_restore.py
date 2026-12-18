"""WP-E E2: measured recovery (stabilise / denoise / sharpen) and the PQ-16 border check (F3x design §21)."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render import qa
from app.p5_render.ffmpeg import grade_chain
from app.p5_render.restore import detect, noise_sigma, recovery_plan, source_chain, tech_measures

REC = load_settings("edit_tools").get("recovery")
FQ = load_settings("footage_quality")
Q16 = load_settings("qa").get("pq16_stabilised")
CLEAN = {"sharp_rel_median": 1.0, "jitter_median": 0.002, "luma_mean": 0.4, "bright_p99_min": 0.9}


class _Clip:
    def __init__(self, meta):
        self.analysis_meta = meta


def test_triggers_follow_the_wp_l1_soft_flags():
    soft = FQ.get("soft_flags")
    rej = FQ.get("reject")
    assert REC["stabilise"]["jitter_min"] < soft["jitter_at_least"]  # light drift (WP-L8 shake_mild 0.0094) too
    assert REC["sharpen"]["sharp_rel_below"] == soft["sharp_rel_below"]
    # full strength is reached on clips the gate still keeps
    assert REC["stabilise"]["jitter_full"] <= rej["shake"]["jitter_min"]
    assert REC["sharpen"]["sharp_rel_full"] >= rej["blur"]["sharp_rel_max"]


def test_nothing_without_a_measurement_that_calls_for_it():
    assert tech_measures(_Clip({})) is None and tech_measures(_Clip({"measures": CLEAN})) == CLEAN
    p = recovery_plan(None, REC, 3840, 30.0)
    assert p["stabilise"] is None and p["denoise"] is None and p["sharpen"] is None and "no WP-L1" in p["why"][0]
    p = recovery_plan(CLEAN, REC, 3840, 30.0)
    assert p["stabilise"] is None and p["denoise"] is None and p["sharpen"] is None and p["why"] == []
    assert source_chain(p, None) == ""


def test_stabilise_zoom_scales_with_jitter_and_bounds_the_shift():
    lo = recovery_plan({**CLEAN, "jitter_median": REC["stabilise"]["jitter_min"]}, REC, 3840, 30.0)["stabilise"]
    hi = recovery_plan({**CLEAN, "jitter_median": 0.05}, REC, 3840, 30.0)["stabilise"]
    assert lo["zoom_pct"] == REC["stabilise"]["zoom_min_pct"] and hi["zoom_pct"] == REC["stabilise"]["zoom_max_pct"]
    for s in (lo, hi):  # shift + corner travel of the turn stay inside the zoom margin
        margin = 3840 * s["zoom_pct"] / 200
        assert 0 < s["maxshift_px"] + s["maxangle_rad"] * 0.57 * 3840 <= margin
        assert s["smoothing"] == 15
    chain = source_chain({"stabilise": lo}, Path("/w/v.trf"))
    assert chain.startswith("vidstabtransform=input=/w/v.trf:") and "optzoom=0" in chain and chain.endswith(",")
    assert source_chain({"stabilise": lo}, None) == ""  # detection failed: not applied


def test_noise_sigma_reads_noise_not_structure():
    rng = np.random.default_rng(1)
    ramp = np.tile(np.linspace(0, 255, 320, dtype=np.float32), (180, 1))
    assert noise_sigma(ramp) < 0.5  # a smooth picture (computer graphics) has no noise
    noisy = np.clip(ramp + rng.normal(0, 5, ramp.shape), 0, 255)
    assert noise_sigma(noisy) == pytest.approx(5, rel=0.2)


def test_denoise_needs_low_light_and_measured_noise_sharpen_only_when_soft():
    d = recovery_plan({**CLEAN, "luma_mean": 0.08}, REC, 1920, 25.0, noise=6.0)["denoise"]
    assert d["hqdn3d"] == REC["denoise"]["hqdn3d_max"] and d["noise_sigma"] == 6.0
    assert recovery_plan({**CLEAN, "luma_mean": 0.21}, REC, 1920, 25.0, noise=6.0)["denoise"] is None
    p = recovery_plan({**CLEAN, "luma_mean": 0.08}, REC, 1920, 25.0, noise=0.6)  # dark but clean CG
    assert p["denoise"] is None and "no denoise" in p["why"][0]
    assert recovery_plan({**CLEAN, "luma_mean": 0.08}, REC, 1920, 25.0)["denoise"] is None  # not measured
    assert source_chain({"denoise": d}, None) == "hqdn3d=3.0:2.0:5.0:4.0,"
    s = recovery_plan({**CLEAN, "sharp_rel_median": 0.3}, REC, 1920, 25.0)["sharpen"]
    assert REC["sharpen"]["cas_min"] < s["cas"] < REC["sharpen"]["cas_max"]
    g = {"gamma": 1.0, "saturation": 1.0, "contrast": 1.0, "sharpen": 0.3, "cas": s["cas"]}
    assert grade_chain(g).endswith(f",cas=strength={s['cas']}")
    assert "cas" not in grade_chain(g, sharpen=False)  # backgrounds are never sharpened


def _shaky(path: Path, n: int = 50) -> None:
    """A 320×180 test clip whose picture jumps by up to ±6 px every frame (hand shake)."""
    rng = np.random.default_rng(3)
    xs = rng.integers(0, 12, n)
    ys = rng.integers(0, 12, n)
    expr_x = "+".join(f"{int(x)}*eq(n\\,{k})" for k, x in enumerate(xs))
    expr_y = "+".join(f"{int(y)}*eq(n\\,{k})" for k, y in enumerate(ys))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=332x192:r=25:d={n / 25}",
                    "-vf", f"crop=320:180:'{expr_x}':'{expr_y}'", "-pix_fmt", "yuv420p", str(path)], check=True)


def _jitter(path: Path, vf: str = "") -> float:
    """Median frame-to-frame global shift (px) by phase correlation."""
    import cv2

    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", (vf + "," if vf else "") + "format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    f = np.frombuffer(p.stdout, np.uint8).reshape(-1, 180, 320).astype(np.float32)
    shifts = [cv2.phaseCorrelate(f[k], f[k + 1])[0] for k in range(len(f) - 1)]
    return float(np.median([np.hypot(*s) for s in shifts]))


def test_two_pass_stabilisation_reduces_shake_without_a_border(tmp_path):
    src = tmp_path / "shaky.mp4"
    _shaky(src)
    plan = recovery_plan({**CLEAN, "jitter_median": 0.03}, REC, 320, 25.0)
    trf = detect(src, 0.0, 2.0, plan["stabilise"], tmp_path)
    assert trf is not None and trf.stat().st_size > 0
    assert detect(src, 0.0, 2.0, plan["stabilise"], tmp_path) == trf  # cached
    chain = source_chain(plan, trf).rstrip(",")
    before, after = _jitter(src), _jitter(src, chain)
    assert after < 0.5 * before
    out = tmp_path / "stab.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.0", "-i", str(src), "-vf", chain, "-frames:v", "1",
                    str(out)], check=True)
    from PIL import Image

    fr = np.asarray(Image.open(out).convert("RGB"))
    assert qa.border_excess(fr, Q16) <= Q16["max_border_excess"]


def test_pq16_border_check():
    fr = np.full((100, 60, 3), 120, np.uint8)
    assert qa.border_excess(fr, Q16) <= 0
    fr[:, :3] = 0  # a black wedge on the left edge
    assert qa.border_excess(fr, Q16) > Q16["max_border_excess"]
    stab = {"render": {"recovery": {"stabilise": {"zoom_pct": 2.0}}}}
    rep = {"slots": [{"render": {}}, stab]}
    assert qa.pq16_stabilised({"slots": [{"render": {}}]}, {}, Q16)["pass"] is None
    assert qa.pq16_stabilised(rep, {1: [0.0, 0.01]}, Q16)["pass"] is True
    res = qa.pq16_stabilised(rep, {1: [0.0, 0.6]}, Q16)
    assert res["pass"] is False and res["failed_slots"] == [1]
    failed = {"render": {"recovery": {"stabilise": {"zoom_pct": 2.0, "applied": False}}}}
    assert qa.pq16_stabilised({"slots": [failed]}, {}, Q16)["pass"] is None


@pytest.mark.parametrize("lum", [0.05, 0.15])
def test_denoise_strength_grows_as_the_light_falls(lum):
    d = recovery_plan({**CLEAN, "luma_mean": lum}, REC, 1920, 25.0, noise=4.0)["denoise"]
    assert REC["denoise"]["hqdn3d_min"][0] <= d["hqdn3d"][0] <= REC["denoise"]["hqdn3d_max"][0]


# ---------------------------------------------------------------- low-resolution sources (§21.5, e.g. 576x1024)
def test_upscale_plan_grows_sharpening_with_enlargement_and_caps_zoom():
    from app.p5_render.effects import ZoomPlan
    from app.p5_render.restore import cap_zoom, upscale_plan
    uc = load_settings("edit_tools").get("recovery")["upscale"]
    assert upscale_plan(2160, 1080, uc) is None  # a 4K source is reduced, not enlarged
    assert upscale_plan(1000, 1080, uc) is None  # x1.08: below up_min
    rov = upscale_plan(576, 1080, uc)  # 576 px wide on 9:16 or 4:5: x1.875
    assert rov["upscale"] == 1.875 and uc["cas_min"] < rov["cas"] <= uc["cas_max"]
    assert upscale_plan(480, 1080, uc)["cas"] == uc["cas_max"]  # x2.25: full
    assert rov["zoom_cap"] == pytest.approx(uc["max_upscale"] / 1.875 - 1, abs=1e-3)
    z = ZoomPlan(kb_zoom=0.08, punches=[(1.0, 0.25, 0.2)])
    rec = cap_zoom(z, rov["zoom_cap"])
    assert rec["from"] == pytest.approx(0.33) and z.kb_zoom + z.punches[0][1] == pytest.approx(rov["zoom_cap"], 1e-3)
    assert cap_zoom(ZoomPlan(kb_zoom=0.05), rov["zoom_cap"]) is None and cap_zoom(None, 0.1) is None
