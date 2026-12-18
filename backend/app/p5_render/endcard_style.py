"""End-card design selection (end_cards.json selection): deterministic code, no model.

A project gets one primary design (consistency) and at most one secondary (variety across its ads); a plan uses
the secondary only when its goal makes it strictly better. Inputs are the project's vertical
(CATEGORY.conversion_type), whether the verified facts name an offer (the card then shows it), the brief goal and an
optional brand-kit pin (end_card.variant). Every score comes from the settings.
"""
from __future__ import annotations


def vertical_of(conversion_type: str | None, sel: dict) -> str:
    return sel["vertical_of"].get(conversion_type or "", sel["default_vertical"])


def eligible(sel: dict, variants: dict, has_offers: bool) -> list[str]:
    """Family designs whose requirements are met; with offers, only designs that draw the offer component."""
    out = []
    for name in sel["family"]:
        comps = (variants.get(name) or {}).get("components") or {}
        if name not in variants:
            continue
        if "offers" in sel["requires"].get(name, []) and not has_offers:
            continue
        if has_offers and sel.get("offers_need_offer_component") and not comps.get("offer"):
            continue
        out.append(name)
    return out


def choose_end_card(sel: dict, variants: dict, conversion_type: str | None, goal: str | None, has_offers: bool,
                    pinned: str | None = None) -> dict:
    """{vertical, goal, eligible, scores, primary, secondary, chosen, reason, pinned} (R8)."""
    vertical = vertical_of(conversion_type, sel)
    rec = {"vertical": vertical, "conversion_type": conversion_type, "goal": goal, "has_offers": has_offers,
           "pinned": None}
    if pinned and pinned in variants:
        return {**rec, "eligible": [pinned], "scores": {}, "primary": pinned, "secondary": None, "chosen": pinned,
                "pinned": pinned, "reason": f"brand kit end_card.variant pins {pinned}"}
    names = eligible(sel, variants, has_offers)
    order = {n: k for k, n in enumerate(sel["family"])}
    vscore = {n: float(sel["vertical"][vertical].get(n, 0)) for n in names}
    gscore = {n: float((sel["goal"].get(goal or "") or {}).get(n, 0)) for n in names}
    ranked = sorted(names, key=lambda n: (-vscore[n], order[n]))
    primary = ranked[0]
    secondary = next((n for n in ranked[1:] if vscore[primary] - vscore[n] <= sel["secondary_max_gap"]), None)
    total = {n: vscore[n] + gscore[n] for n in names}
    chosen = secondary if secondary and total[secondary] > total[primary] else primary
    why = (f"{vertical} project: primary {primary} ({vscore[primary]:g})"
           + (f", secondary {secondary} ({vscore[secondary]:g})" if secondary else ", no secondary")
           + f"; goal {goal or 'none'}: {primary} {total[primary]:g}"
           + (f" vs {secondary} {total[secondary]:g}" if secondary else "")
           + f" -> {chosen}" + (" (ties keep the primary)" if secondary and total[secondary] == total[primary] else ""))
    return {**rec, "eligible": names,
            "scores": {n: {"vertical": vscore[n], "goal": gscore[n], "total": total[n]} for n in names},
            "primary": primary, "secondary": secondary, "chosen": chosen, "reason": why}
