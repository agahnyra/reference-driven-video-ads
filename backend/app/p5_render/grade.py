"""Colour and tone matching (pure): per-slot gamma and saturation toward the plan median, plus the common look.

Spec: F3x design §4. ffmpeg `eq` gamma > 1 brightens the mid-tones and keeps the black point."""
from __future__ import annotations

import math
from statistics import median


def target_luma(lumas: list[float], cfg: dict) -> float:
    return min(max(median(lumas), cfg["target_luma_min"]), cfg["target_luma_max"])


def gamma_for(m: float, target: float, cfg: dict) -> float:
    """Gamma that moves the median luma m `strength` of the way to target (y = x^(1/g))."""
    if not cfg.get("normalize"):
        return 1.0
    m = min(max(m, 0.01), 0.99)
    goal = min(max(m + cfg["strength"] * (target - m), 0.01), 0.99)
    g = math.log(m) / math.log(goal)
    return round(min(max(g, cfg["gamma_min"]), cfg["gamma_max"]), 3)


def saturation_for(s: float, s_med: float, cfg: dict) -> float:
    if not cfg.get("normalize") or s <= 1e-3:
        return 1.0
    f = (s_med / s) ** cfg["strength"]
    return round(min(max(f, cfg["sat_min"]), cfg["sat_max"]), 3)


def grades(lumas: list[float], sats: list[float], cfg: dict) -> list[dict]:
    """One {gamma, saturation, contrast, sharpen} per slot; look values multiply the matching values."""
    if not lumas:
        return []
    t = target_luma(lumas, cfg)
    s_med = median(sats)
    look = cfg.get("look") or {}
    out = []
    for m, s in zip(lumas, sats, strict=True):
        out.append({"luma": round(m, 4), "target_luma": round(t, 4), "gamma": gamma_for(m, t, cfg),
                    "saturation": round(saturation_for(s, s_med, cfg) * look.get("saturation", 1.0), 3),
                    "contrast": look.get("contrast", 1.0), "sharpen": look.get("sharpen", 0.0)})
    return out




# ----------------------------------------------------------------------------------------------- dim lift
def eq_luma(x: float, contrast: float = 1.0, brightness: float = 0.0, gamma: float = 1.0) -> float:
    """Luma through an ffmpeg `eq` (contrast about mid-grey, brightness, then y = v^(1/gamma)), 0..1."""
    v = min(max((x - 0.5) * contrast + 0.5 + brightness, 0.0), 1.0)
    return v ** (1.0 / max(gamma, 1e-3))


def look_luma(x: float, look: dict | None, intensity: float = 1.0) -> float:
    """Luma through the video look (effects.look_chain's eq, scaled toward neutral by intensity)."""
    if not look:
        return x
    k = min(max(intensity, 0.0), 1.0)
    return eq_luma(x, 1 + (look.get("contrast", 1.0) - 1) * k, look.get("brightness", 0.0) * k,
                   1 + (look.get("gamma", 1.0) - 1) * k)


def dim_lift(m: float, grade: dict, look: dict | None, intensity: float, cfg: dict) -> tuple[float, dict | None]:
    """Slot gamma for a dim clip (median luma m < dim_luma): raised until the clip's median after the slot grade
    and the video look is at least its source median and at least floor_luma, at most gamma_max (no look leaves a
    dim clip darker than it was). Returns (gamma, record or None when nothing changes)."""
    if not cfg.get("enabled") or m >= cfg["dim_luma"]:
        return grade["gamma"], None
    g0, c = grade["gamma"], grade.get("contrast", 1.0)

    def out(g: float) -> float:
        return look_luma(eq_luma(m, c, 0.0, g), look, intensity)

    goal = max(m, cfg["floor_luma"])
    before = out(g0)
    if before >= goal - 1e-4:
        return g0, None
    lo, hi = g0, max(g0, cfg["gamma_max"])
    if out(hi) < goal:
        lo = hi
    else:
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if out(mid) < goal else (lo, mid)
        lo = hi
    g = round(lo, 3)
    return g, {"luma": round(m, 4), "goal": round(goal, 4), "gamma_from": g0, "gamma": g,
               "after_look_before": round(before, 4), "after_look": round(out(g), 4),
               "capped": out(g) < goal - 1e-3}


# ------------------------------------------------------------------------- grade what is shown
def shown_luma(m: float, luma_map: list[list[float]] | None, win: tuple[float, float, float, float] | None,
               bounds: tuple[float, float] = (0.5, 2.0)) -> float:
    """Median luma of the part of the source the slot shows: the source median scaled by the mean luma of the
    window over the mean luma of the frame (LUMA_GRID map), within `bounds`. A 3:4 window on the lit middle of a
    16:9 frame with dark edges is brighter than the frame median, and a gamma chosen for the whole frame overlifts
    it until it reads washed out."""
    import numpy as np

    if not luma_map or win is None:
        return m
    g = np.asarray(luma_map, np.float64)
    r, c = g.shape
    x0, y0, w, h = win
    r0, r1 = int(y0 * r), max(int(y0 * r) + 1, int(math.ceil((y0 + h) * r - 1e-9)))
    c0, c1 = int(x0 * c), max(int(x0 * c) + 1, int(math.ceil((x0 + w) * c - 1e-9)))
    full = float(g.mean())
    if full <= 1e-4:
        return m
    k = min(max(float(g[r0:r1, c0:c1].mean()) / full, bounds[0]), bounds[1])
    return round(min(0.99, m * k), 4)


def cap_saturation(sat: float, look: dict | None, intensity: float, cap: float) -> tuple[float, dict | None]:
    """Slot saturation so that slot × look saturation (and the look's vibrance, which acts on the least saturated
    colours as a further saturation) stays ≤ cap: the matching boost of a muted clip must not stack with a vivid
    look into a colour cast (e.g. ×1.2 on a mauve clip under vibrant_pop reads pink)."""
    if not look:
        return sat, None
    k = min(max(intensity, 0.0), 1.0)
    lk = (1 + (look.get("saturation", 1.0) - 1) * k) * (1 + look.get("vibrance", 0.0) * k)
    if sat * lk <= cap + 1e-6 or sat <= 1.0:
        return sat, None
    new = round(max(1.0, cap / lk), 3)
    return new, {"saturation_from": sat, "saturation": new, "look_saturation": round(lk, 3), "cap": cap}


# ------------------------------------------------------------------------ white balance across cuts
REC709 = (0.2126, 0.7152, 0.0722)
FRAME_MEAN = "frame mean (few near-neutral pixels)"


def wb_estimate(rgb_neutral: list[float] | None, rgb_mean: list[float] | None, share: float,
                cfg: dict) -> tuple[list[float] | None, float, str]:
    """(RGB the cast is read from, strength, basis): the near-neutral mean when enough of the frame is near-neutral,
    else the frame mean at a lower strength (a green field is not a green cast), else nothing."""
    if rgb_neutral and share >= cfg["neutral_min_share"]:
        return rgb_neutral, cfg["strength"], "near-neutral pixels"
    if rgb_mean and cfg["frame_mean_strength"] > 0:
        return rgb_mean, cfg["frame_mean_strength"], FRAME_MEAN
    return None, 0.0, "no estimate"


def wb_gains(estimates: list[tuple[list[float] | None, float, str]], cfg: dict) -> list[dict | None]:
    """Per-slot RGB gains that move each slot's cast (log R/G, log B/G of its estimate) `strength` of the way to the
    plan median cast, each gain within 1 ± max_gain_dev, normalised so Rec.709 luma is unchanged (exposure stays
    with the gamma match). None where nothing changes by min_dev or more. Matching toward the plan's own median,
    not toward neutral, keeps a deliberate warm or cool source look and removes only the jump at the cut."""
    if not cfg.get("enabled"):
        return [None] * len(estimates)
    logs = [(math.log(max(e[0], 1e-3) / max(e[1], 1e-3)), math.log(max(e[2], 1e-3) / max(e[1], 1e-3)))
            if e else None for e, _, _ in estimates]
    known = [x for x in logs if x is not None]
    if len(known) < 2:
        return [None] * len(estimates)
    # the target cast comes from the near-neutral estimates when there are two or more: a frame mean is mostly the
    # scene's own colour (an orange lava level is not an orange cast)
    neutral = [x for x, (_, _, basis) in zip(logs, estimates, strict=True) if x is not None and basis != FRAME_MEAN]
    ref = neutral if len(neutral) >= 2 else known
    tr, tb = median(x[0] for x in ref), median(x[1] for x in ref)
    out: list[dict | None] = []
    for x, (_, k, basis) in zip(logs, estimates, strict=True):
        if x is None or k <= 0:
            out.append(None)
            continue
        dev = cfg["frame_mean_max_gain_dev"] if basis == FRAME_MEAN else cfg["max_gain_dev"]
        lo, hi = 1 - dev, 1 + dev
        gr = min(max(math.exp(k * (tr - x[0])), lo), hi)
        gb = min(max(math.exp(k * (tb - x[1])), lo), hi)
        n = REC709[0] * gr + REC709[1] + REC709[2] * gb
        g = [round(gr / n, 4), round(1 / n, 4), round(gb / n, 4)]
        if max(abs(v - 1) for v in g) < cfg["min_dev"]:
            out.append(None)
            continue
        out.append({"gains": g, "basis": basis, "strength": k,
                    "cast_from": [round(x[0], 4), round(x[1], 4)], "cast_target": [round(tr, 4), round(tb, 4)]})
    return out


def cast_delta(rgb_a: list[float], rgb_b: list[float]) -> float:
    """Distance of two casts: Euclidean in (log R/G, log B/G) × 100 (≈ percent channel-ratio difference)."""
    def lg(e):
        return (math.log(max(e[0], 1e-3) / max(e[1], 1e-3)), math.log(max(e[2], 1e-3) / max(e[1], 1e-3)))
    a, b = lg(rgb_a), lg(rgb_b)
    return round(100 * math.hypot(a[0] - b[0], a[1] - b[1]), 3)


# ------------------------------------------------------------------------------- exposure match
def light_beat(boundary, incoming: list, cfg: dict) -> str | None:
    """Why the cut into a slot is a deliberate light change (None: it is not): a flash cut, or a reveal/turn accent
    on the boundary or on the incoming slot (edit_tools purposes)."""
    if boundary is not None and boundary.tool in cfg["exempt_tools"]:
        return f"{boundary.tool} cut"
    for t in ([boundary] if boundary is not None else []) + list(incoming or []):
        if t is not None and t.purpose in cfg["exempt_purposes"]:
            return f"{t.purpose} accent ({t.tool})"
    return None


def exposure_match(lumas: list[float], gammas: list[float], exempt: list[str | None], cfg: dict) -> list[dict | None]:
    """A bounded extra gamma per slot so every two slots' predicted median lumas (m^(1/gamma)) are within
    ratio_goal: each predicted luma is clamped into [med/√R, med·√R] around the median of the slots that are not
    exempt (a slot entered by a light beat keeps its exposure and is left out of the median). The new gamma stays in
    [gamma_min, gamma_max] and within max_step (log ratio) of the slot's gamma. Returns per slot None (unchanged)
    or {gamma_from, gamma, luma_pred, luma_goal, median} for the edit report (R8)."""
    pred = [min(max(m, 0.01), 0.99) ** (1.0 / g) for m, g in zip(lumas, gammas, strict=True)]
    base = [p for p, e in zip(pred, exempt, strict=True) if e is None]
    if not cfg.get("enabled") or len(base) < 2:
        return [None] * len(lumas)
    med = median(base)
    r = math.sqrt(cfg["ratio_goal"])
    out: list[dict | None] = []
    for m, g, p, e in zip(lumas, gammas, pred, exempt, strict=True):
        goal = min(max(p, med / r), med * r)
        if e is not None or abs(goal - p) < 1e-4 or not 0.01 < m < 0.99:
            out.append(None)
            continue
        g_new = math.log(m) / math.log(min(max(goal, 0.01), 0.99))
        g_new = min(max(g_new, cfg["gamma_min"], g * math.exp(-cfg["max_step"])), cfg["gamma_max"],
                    g * math.exp(cfg["max_step"]))
        if abs(g_new - g) < 1e-3:
            out.append(None)
            continue
        out.append({"gamma_from": round(g, 3), "gamma": round(g_new, 3), "luma_pred": round(p, 4),
                    "luma_goal": round(goal, 4), "luma_after": round(m ** (1.0 / g_new), 4), "median": round(med, 4)})
    return out


def edge_ratios(frame_maps: list, win: tuple[float, float, float, float] | None, fps: float, edge_sec: float,
                bounds: tuple[float, float] = (0.5, 2.0)) -> tuple[float, float]:
    """(start, end) luma of the shown window over the first and the last edge_sec of the slot, each as a ratio to
    the window's mean over the whole slot (per-frame LUMA_FRAME_GRID maps; 1.0 with fewer than two frames). A
    shot that brightens toward its end has an end ratio above 1: the cut sees that frame, not the slot median."""
    import numpy as np

    if not frame_maps or len(frame_maps) < 2:
        return 1.0, 1.0
    r, c = np.asarray(frame_maps[0]).shape
    x0, y0, w, h = win or (0.0, 0.0, 1.0, 1.0)
    r0, r1 = int(y0 * r), max(int(y0 * r) + 1, int(math.ceil((y0 + h) * r - 1e-9)))
    c0, c1 = int(x0 * c), max(int(x0 * c) + 1, int(math.ceil((x0 + w) * c - 1e-9)))
    vals = [float(np.asarray(f)[r0:r1, c0:c1].mean()) for f in frame_maps]
    mean = sum(vals) / len(vals)
    if mean <= 1e-4:
        return 1.0, 1.0
    n = max(1, min(len(vals) // 2, int(round(edge_sec * fps))))

    def k(v: list[float]) -> float:
        return round(min(max(sum(v) / len(v) / mean, bounds[0]), bounds[1]), 4)
    return k(vals[:n]), k(vals[-n:])


def exposure_bridge(lumas: list[float], gammas: list[float], ratios: list[tuple[float, float]],
                    exempt: list[str | None], cfg: dict) -> list[dict | None]:
    """Edge gammas at each cut whose two sides' predicted lumas ((median × edge ratio)^(1/gamma)) are more than
    ratio_goal apart: the brighter side down, the darker side up, meeting so the ratio is ratio_goal, each within
    [gamma_min, gamma_max] and max_step of its slot gamma. The slot holds the edge gamma over hold_sec at the cut
    and eases back to its own gamma over ease_sec (bridge_points). A cut into a light-beat slot is left as it is.
    Returns per slot None or {"in": gamma|None, "out": gamma|None, "cuts": [...]} for the edit report (R8)."""
    n = len(lumas)
    out: list[dict | None] = [None] * n
    if not cfg.get("enabled") or n < 2:
        return out
    R = cfg["ratio_goal"]

    def edge(i: int, side: int) -> float:
        return min(max(lumas[i] * ratios[i][side], 0.011), 0.989)

    def gamma_to(m: float, goal: float, g: float) -> float:
        ge = math.log(m) / math.log(min(max(goal, 0.011), 0.989))
        ge = min(max(ge, cfg["gamma_min"], g * math.exp(-cfg["max_step"])), cfg["gamma_max"],
                 g * math.exp(cfg["max_step"]))
        return round(ge, 3)

    for k in range(1, n):
        if exempt[k] is not None:
            continue
        ma, mb = edge(k - 1, 1), edge(k, 0)
        a, b = ma ** (1 / gammas[k - 1]), mb ** (1 / gammas[k])
        if max(a, b) / min(a, b) <= R + 1e-6:
            continue
        mid = (math.log(a) + math.log(b)) / 2
        hi, lo = math.exp(mid + math.log(R) / 2), math.exp(mid - math.log(R) / 2)
        ga = gamma_to(ma, hi if a > b else lo, gammas[k - 1])
        gb = gamma_to(mb, hi if b > a else lo, gammas[k])
        a2, b2 = ma ** (1 / ga), mb ** (1 / gb)
        cut = {"cut": k, "ratio_from": round(max(a, b) / min(a, b), 3), "ratio": round(max(a2, b2) / min(a2, b2), 3)}
        for i, side, ge in ((k - 1, "out", ga), (k, "in", gb)):
            rec = out[i] or {"in": None, "out": None, "cuts": []}
            if abs(ge - gammas[i]) >= 1e-3:
                rec[side] = ge
            rec["cuts"].append(cut)
            out[i] = rec
    return out


def bridge_points(g: float, b: dict | None, pre: float, length: float, cfg: dict) -> list[tuple[float, float]]:
    """(local time, gamma) points of one slot: the in-edge gamma held over hold_sec then eased to g over ease_sec,
    the mirror at the out edge; both shortened in proportion when the slot is shorter than the two together."""
    if b is None or (b.get("in") is None and b.get("out") is None):
        return [(0.0, g)]
    hold, ease = cfg["hold_sec"], cfg["ease_sec"]
    k = min(1.0, length / (2 * (hold + ease)))
    hold, ease = hold * k, ease * k
    gi = b["in"] if b.get("in") is not None else g
    go = b["out"] if b.get("out") is not None else g
    end = pre + length
    return [(0.0, gi), (pre + hold, gi), (pre + hold + ease, g), (end - hold - ease, g), (end - hold, go),
            (end, go)]


def temperature_change(rgb_a: list[float], rgb_b: list[float]) -> tuple[float, float]:
    """(cast_delta, angle in degrees to the warm-cool axis) of the change from a to b in (log R/G, log B/G). A
    colour temperature change (daylight → storm, warm lamp → cool shade) moves R/G and B/G in opposite directions
    (angle near 0); a tint (green-magenta, a camera or compression error) moves them together (angle near 90)."""
    dr = math.log(rgb_b[0] / rgb_b[1]) - math.log(rgb_a[0] / rgb_a[1])
    db = math.log(rgb_b[2] / rgb_b[1]) - math.log(rgb_a[2] / rgb_a[1])
    ang = math.degrees(math.atan2(abs(dr + db), abs(dr - db)))
    return cast_delta(rgb_a, rgb_b), round(ang, 1)


def lighting_changes(neutrals: list[list[float] | None], shares: list[float], gains: list[dict | None],
                     categories: list[str], cfg: dict, min_share: float) -> list[str | None]:
    """Per slot (the cut into it): why its cast change is a deliberate lighting change, or None. Only across a
    setting change (boundary category scene_change), when both sides have near-neutral pixels, and the change left
    after the white-balance gains is at least delta_min, at most delta_max and within axis_deg_max of the warm-cool
    axis: the scenes are lit differently, the gains already took out what a camera error would leave."""
    out: list[str | None] = [None] * len(neutrals)
    for k in range(1, len(neutrals)):
        a, b = neutrals[k - 1], neutrals[k]
        if categories[k - 1] != "scene_change" or not a or not b or min(shares[k - 1], shares[k]) < min_share:
            continue
        na = [x * y for x, y in zip(a, (gains[k - 1] or {}).get("gains", [1.0, 1.0, 1.0]), strict=True)]
        nb = [x * y for x, y in zip(b, (gains[k] or {}).get("gains", [1.0, 1.0, 1.0]), strict=True)]
        d, ang = temperature_change(na, nb)
        if cfg["delta_min"] <= d <= cfg["delta_max"] and ang <= cfg["axis_deg_max"]:
            way = "warm → cool" if math.log(nb[2] / nb[0]) > math.log(na[2] / na[0]) else "cool → warm"
            out[k] = f"colour temperature change across a setting change ({way}, {ang}° from the warm-cool axis)"
    return out


def log_cast(rgb: list[float] | None) -> tuple[float, float] | None:
    """(log R/G, log B/G) of a near-neutral mean RGB, None without one."""
    if not rgb or min(rgb) <= 0:
        return None
    return math.log(rgb[0] / rgb[1]), math.log(rgb[2] / rgb[1])


def closed_loop_gains(edge_casts: list[list[tuple[float, float] | None]], wbs: list[dict | None], cfg: dict,
                      skip: list[bool] | None = None) -> list[dict | None]:
    """One closed-loop step of the white balance, solved at the cuts (PQ-15).

    `edge_casts`: per slot the casts (log R/G, log B/G) measured on its first and last frames, where QA judges the
    cuts, after the slot grade and the video look (the look's luma-dependent split-tone and saturation re-add a cast
    the source-side match had taken out). Per channel, the per-slot log-gain offsets x minimise
    sum over cuts of (tail_i + x_i - head_(i+1) - x_(i+1))^2 + ridge * sum x_i^2 (ridge keeps the offsets small and
    the plan's own colour); a cut into a slot with a deliberate lighting change (`skip`) is left out. The new R/G and
    B/G gain ratios stay within 1 ± max_gain_dev, Rec.709-luma neutral. Returns the new wb records (closed_loop: the
    measured edges and the step), unchanged where the step is below min_step."""
    import numpy as np

    n = len(edge_casts)
    skip = skip or [False] * n
    out = list(wbs)
    if n < 2:
        return out
    offs = []
    for ch in (0, 1):
        A = np.eye(n) * cfg["ridge"]
        rhs = np.zeros(n)
        for i in range(n - 1):
            t, h = edge_casts[i][1], edge_casts[i + 1][0]
            if t is None or h is None or skip[i + 1]:
                continue
            d = t[ch] - h[ch]  # (d + x_i - x_j)^2: normal equations
            A[i, i] += 1
            A[i + 1, i + 1] += 1
            A[i, i + 1] -= 1
            A[i + 1, i] -= 1
            rhs[i] -= d
            rhs[i + 1] += d
        offs.append(np.linalg.solve(A, rhs))
    lo, hi = 1 - cfg["max_gain_dev"], 1 + cfg["max_gain_dev"]
    for i, wb in enumerate(wbs):
        g = (wb or {}).get("gains") or [1.0, 1.0, 1.0]
        rr = min(max(g[0] / g[1] * math.exp(float(offs[0][i])), lo), hi)
        rb = min(max(g[2] / g[1] * math.exp(float(offs[1][i])), lo), hi)
        nn = REC709[0] * rr + REC709[1] + REC709[2] * rb
        ng = [round(rr / nn, 4), round(1 / nn, 4), round(rb / nn, 4)]
        if max(abs(a - b) for a, b in zip(ng, g, strict=True)) < cfg["min_step"]:
            continue
        step = {"edges": [[round(v, 4) for v in c] if c else None for c in edge_casts[i]],
                "offset_log": [round(float(offs[0][i]), 4), round(float(offs[1][i]), 4)], "gains_from": list(g)}
        base = wb or {"basis": "closed loop only", "strength": 0.0, "cast_from": None, "cast_target": None}
        out[i] = {**base, "gains": ng, "closed_loop": [*base.get("closed_loop", []), step]}
    return out
