"""Editing style: preset resolution by goal, channel and content type, then the project brand kit (style.json),
then a per-render override. The look preset names a text style (text_styles.json) and an end-card variant
(end_cards.json); both are resolved here into plain dicts (spec: F3x design §8).

Pure functions. `trace` lists which preset, rules, brand-kit keys and overrides were applied so that the edit report
can show where every value came from (R8).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_env
from app.core.rules import Settings, load_settings

BRAND_KIT_STYLE_KEYS = ("primary_color", "on_primary_color", "secondary_color")
END_CARD_PARTS = ("layout", "background", "animation")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class Style:
    values: dict
    preset: str
    trace: list[str] = field(default_factory=list)
    safe: dict = field(default_factory=dict)
    brand: dict = field(default_factory=dict)
    version: str = ""
    text: dict = field(default_factory=dict)  # resolved text style (text_styles.json), "name" included
    end: dict = field(default_factory=dict)  # resolved end card (end_cards.json + brand-kit copy)
    language: str = "en"  # BRIEF.language: casing and emphasis of on-screen text (text_styles.json languages)
    keep_case: list = field(default_factory=list)  # product/brand names that keep their own casing

    def __getitem__(self, key: str):
        return self.values[key]

    def as_dict(self) -> dict:
        return {"preset": self.preset, "version": self.version, "trace": self.trace, "safe_zone": self.safe,
                "brand": self.brand, "values": self.values, "text_style": self.text.get("name"),
                "end_card": self.end, "language": self.language}


def _matches(match: dict, ctx: dict) -> bool:
    return all(ctx.get(k) == v for k, v in match.items())


def end_card_kit(kit: dict | None) -> dict:
    """PROJECT.brand_kit.end_card: a bool (older form) or an object (Ç-23) → object."""
    v = (kit or {}).get("end_card")
    if isinstance(v, bool):
        return {"enabled": v}
    return dict(v or {})


def text_style_spec(name: str, tcfg: Settings | None = None) -> dict:
    tcfg = tcfg or load_settings("text_styles")
    return {**deep_merge(tcfg.get("style_defaults"), tcfg.get("styles")[name]), "name": name}


def end_card_spec(base: dict, kit_ec: dict, override_variant: str | None, trace: list[str],
                  ecfg: Settings | None = None) -> dict:
    """Variant (preset/rules → brand kit → render override) + brand-kit replacements of layout, background, animation
    and single components + the brand-kit copy."""
    ecfg = ecfg or load_settings("end_cards")
    variants = ecfg.get("variants")
    name = base.get("variant") if base.get("variant") in variants else ecfg.get("default_variant")
    if kit_ec.get("variant") in variants:
        name = kit_ec["variant"]
        trace.append(f"brand_kit → end_card variant:{name}")
    if override_variant:
        if override_variant in variants:
            name = override_variant
            trace.append(f"render override → end_card variant:{name}")
        else:
            trace.append(f"render override end_card variant:{override_variant} unknown, ignored")
    spec = copy.deepcopy(variants[name])
    for part in END_CARD_PARTS:
        if kit_ec.get(part) and kit_ec[part] in ecfg.get(f"{part}s"):
            spec[part] = kit_ec[part]
            trace.append(f"brand_kit → end_card {part}:{kit_ec[part]}")
    comps = {**spec.get("components", {}), **(base.get("components") or {})}
    if kit_ec.get("components"):
        comps.update(kit_ec["components"])
        trace.append("brand_kit → end_card components")
    lim = ecfg.get("limits")
    sec = float(kit_ec.get("sec") or base.get("sec") or lim["sec_min"])
    if kit_ec.get("sec"):
        trace.append("brand_kit → end_card sec")
    enabled = base.get("enabled", True) if kit_ec.get("enabled") is None else bool(kit_ec["enabled"])
    if kit_ec.get("enabled") is False:
        trace.append("brand_kit → end_card off")
    cta_style = kit_ec.get("cta_style") or spec.get("cta_style") or base.get("cta_style") or "button"
    if kit_ec.get("cta_style"):
        trace.append(f"brand_kit → cta_style:{cta_style}")
    return {"variant": name, "enabled": enabled, "sec": min(max(sec, lim["sec_min"]), lim["sec_max"]),
            "min_clip_sec": base.get("min_clip_sec", lim["sec_min"]), "cta_style": cta_style,
            "layout": spec["layout"], "background": spec["background"], "animation": spec["animation"],
            "components": comps, "colors": spec.get("colors", {}), "tagline": kit_ec.get("tagline"),
            "short_name": kit_ec.get("short_name"),
            "cta_text": kit_ec.get("cta_text"), "platforms": list(kit_ec.get("platforms") or []),
            "item_scale": dict(spec.get("item_scale") or {}), "line_chars": dict(spec.get("line_chars") or {}),
            "type": copy.deepcopy(spec.get("type") or {}), "platform_row": dict(spec.get("platform_row") or {}),
            **({"gap_share": spec["gap_share"]} if spec.get("gap_share") else {}),
            "background_media_id": kit_ec.get("background_media_id")}


def profile_end_card(end: dict, rule: dict | None, kit: dict | None, overrides: dict | None,
                     trace: list[str] | None = None, auto_variant: str | None = None) -> dict:
    """An edit profile's end card (edit_tools profiles.<name>.end_card: variant, sec, min_clip_sec) takes the
    place of the preset's; the brand kit and a render override still win (end_card_spec order). Planning mirrors
    the end-card start with this function."""
    if not rule:
        return end
    trace = trace if trace is not None else []
    variant = rule["variant"]
    if variant == "auto":  # the design chosen by endcard_style.choose_end_card; else the preset's
        variant = auto_variant or end.get("variant")
    base = {"variant": variant, "sec": rule["sec"], "min_clip_sec": rule["min_clip_sec"],
            "enabled": end.get("enabled", True), "cta_style": end.get("cta_style")}
    trace.append(f"edit profile → end_card variant:{variant}"
                 + (" (auto, §34.39)" if rule["variant"] == "auto" else "") + f", {rule['sec']} s")
    out = {**end_card_spec(base, end_card_kit(kit), (overrides or {}).get("end_card_variant"), trace),
           "lang": end.get("lang"), "keep_case": end.get("keep_case"), "sec_min": rule.get("sec_min"),
           "beat_snap": rule.get("beat_snap")}
    return out


def snap_card(total: float, sec: float, closing_start: float, ec: dict, beats: list[float],
              downbeats: list[float]) -> tuple[float, dict | None]:
    """The end card starts on a bar (a downbeat of the final music), else on a
    beat, nearest the planned start, with the card between ec.sec_min and beat_snap.sec_max and at least
    ec.min_clip_sec of the closing shot before it. No beat in that window: the planned length stays, with the
    reason. Returns (card seconds, record or None when the profile does not snap). Planning mirrors it."""
    bs = ec.get("beat_snap") or {}
    if not bs.get("enabled"):
        return sec, None
    want = total - sec
    lo = max(total - bs["sec_max"], closing_start + ec["min_clip_sec"])
    hi = total - (ec.get("sec_min") or sec)
    rec = {"planned_start": round(want, 3), "window": [round(lo, 3), round(hi, 3)]}
    for kind, ts in (("downbeat", downbeats), ("beat", beats)):
        near = [float(t) for t in ts or [] if lo - 1e-6 <= float(t) <= hi + 1e-6]
        if near:
            t = min(near, key=lambda x: abs(x - want))
            return round(total - t, 3), {**rec, "start": round(t, 3), "on": kind,
                                         "moved_sec": round(t - want, 3)}
    return sec, {**rec, "start": round(want, 3), "on": None,
                 "why": "no downbeat or beat of the music in the window" if downbeats or beats else "no beat grid"}


def resolve(goal: str | None, channel: str | None, content_type: str | None, aspect_ratio: str,
            brand_kit: dict | None = None, scfg: Settings | None = None, overrides: dict | None = None,
            language: str | None = None, names: list[str] | None = None) -> Style:
    """default preset → base preset named by the brand kit (if any) → matching rules in order → brand kit colours,
    text style and end card → render overrides (text_style, end_card_variant). `language` (BRIEF.language) is
    carried in the text and end card specs as "lang" (casing, emphasis stopwords); `names` (case_names) as
    "keep_case": words of the product and brand names keep their own casing."""
    scfg = scfg or load_settings("style")
    overrides = overrides or {}
    presets: dict = scfg.get("presets")
    default = scfg.get("default_preset")
    kit = brand_kit or {}
    values = copy.deepcopy(presets[default])
    trace = [f"preset:{default}"]
    name = default
    ctx = {"goal": goal, "channel": channel, "content_type": content_type}
    chosen = kit.get("style_preset")
    for rule in scfg.get("resolve"):
        if _matches(rule.get("match", {}), ctx):
            if rule.get("preset") and not chosen:
                name = rule["preset"]
                values = deep_merge(values, presets[name])
                trace.append(f"rule {rule['match']} → preset:{name}")
            if rule.get("overrides"):
                values = deep_merge(values, rule["overrides"])
                trace.append(f"rule {rule['match']} → overrides {sorted(rule['overrides'])}")
    if chosen and chosen in presets and chosen != default:
        name = chosen
        values = deep_merge(values, presets[chosen])
        trace.append(f"brand_kit → preset:{chosen}")
    brand = dict(scfg.get("brand_defaults"))
    for k in BRAND_KIT_STYLE_KEYS:
        if kit.get(k):
            brand[k] = kit[k]
            trace.append(f"brand_kit → {k}")
    tcfg = load_settings("text_styles")
    styles = tcfg.get("styles")
    tname = values.get("text_style") if values.get("text_style") in styles else tcfg.get("default_text_style")
    if kit.get("text_style") in styles:
        tname = kit["text_style"]
        trace.append(f"brand_kit → text_style:{tname}")
    if overrides.get("text_style"):
        if overrides["text_style"] in styles:
            tname = overrides["text_style"]
            trace.append(f"render override → text_style:{tname}")
        else:
            trace.append(f"render override text_style:{overrides['text_style']} unknown, ignored")
    lcfg = tcfg.get("languages")
    lang = language if language in lcfg["supported"] else lcfg["default"]
    if language and language != lcfg["default"]:
        trace.append(f"brief → language:{lang}" if lang == language else f"brief language {language} unsupported, "
                     f"{lang} used")
    keep = [n for n in (names or []) if n]
    text = {**text_style_spec(tname, tcfg), "lang": lang, "keep_case": keep}
    alphabet = (lcfg.get("alphabet") or {}).get(lang)
    from app.p5_render.overlays import has_glyphs  # overlays imports this module

    if alphabet and not has_glyphs(text["font"], alphabet):  # one font for the whole video, never a box
        fb = tcfg.get("placement")["fallback_font"]
        trace.append(f"language {lang} → text font {text['font']} lacks its letters, {fb} for every headline")
        text = {**text, "font": fb, "font_swap": {"from": text["font"], "to": fb, "why": f"{lang} alphabet"}}
    end = {**end_card_spec(values.get("end_card") or {}, end_card_kit(kit), overrides.get("end_card_variant"), trace),
           "lang": lang, "keep_case": keep}
    zones = scfg.get("safe_zones")
    safe = (zones.get(channel) or zones["instagram_reels"]).get(aspect_ratio) or {"top": 0.06, "bottom": 0.1,
                                                                                    "side": 0.05}
    return Style(values=values, preset=name, trace=trace, safe=dict(safe), brand=brand, version=scfg.version,
                 text=text, end=end, language=lang, keep_case=keep)


def case_names(brief, project=None) -> list[str]:
    """The names that keep their own casing (text_styles.json languages.protected_names.sources: "brief.<field>",
    "project.<field>"), non-empty, in order."""
    objs = {"brief": brief, "project": project}
    out = []
    for src in load_settings("text_styles").get("languages")["protected_names"]["sources"]:
        obj, attr = src.split(".", 1)
        v = getattr(objs.get(obj), attr, None) if objs.get(obj) is not None else None
        if isinstance(v, str) and v.strip() and v.strip() not in out:
            out.append(v.strip())
    return out


def brand_color(brand: dict, value: str | None) -> str | None:
    """'brand_primary' / 'brand_on_primary' / 'brand_secondary' → brand colour; anything else is a literal colour."""
    tokens = {"brand_primary": "primary_color", "brand_on_primary": "on_primary_color",
              "brand_secondary": "secondary_color"}
    if value in tokens:
        return brand.get(tokens[value]) or brand["primary_color"]
    return value


def color_of(style: Style, value: str) -> str:
    return brand_color(style.brand, value)


def font_path(name: str) -> Path:
    """Fonts live in config/assets/fonts (open licences, see the README there)."""
    p = Path(name)
    if p.is_absolute():
        return p
    return Path(get_env().config_root) / "assets" / "fonts" / name
