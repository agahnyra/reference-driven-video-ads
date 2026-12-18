"""Pure functions for Table 3.5: reference success score, own winners and reference profiles.

All thresholds, weights and groupings come from config/settings/references.json (report §3.1.2).
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from app.core.rules import Settings, load_settings


# --------------------------------------------------------------------------- success score
@dataclass
class RefSignals:
    ref_id: int
    platform: str
    content_type: str
    posted_at: datetime | None
    measured_at: datetime | None
    signals: dict[str, float] = field(default_factory=dict)


def age_group(posted_at: datetime | None, measured_at: datetime | None, cfg: Settings) -> str:
    groups = cfg.get("age_groups")
    if posted_at is None or measured_at is None:
        return groups[-1]["name"]
    days = (measured_at - posted_at).total_seconds() / 86400
    for g in groups:
        if g["max_days"] is None or days <= g["max_days"]:
            return g["name"]
    return groups[-1]["name"]


def mid_rank_percentile(value: float, population: list[float]) -> float:
    """Share of the group below the value, counting ties as half (0..1)."""
    if not population:
        return 0.0
    below = sum(1 for v in population if v < value)
    equal = sum(1 for v in population if v == value)
    return (below + 0.5 * equal) / len(population)


@dataclass
class CloneInfo:
    """What the clone test needs: the source (competitor), the video length and its frame fingerprint (hex)."""
    ref_id: int
    source: str | None
    duration: float | None
    fingerprint: list[str] | None


def fingerprint_distance(a: list[str], b: list[str]) -> float | None:
    """Mean share of differing bits over the fingerprint frames (average hash)."""
    if not a or not b or len(a) != len(b):
        return None
    shares = []
    for x, y in zip(a, b, strict=True):
        bx, by = bytes.fromhex(x), bytes.fromhex(y)
        if len(bx) != len(by) or not bx:
            return None
        shares.append(sum(bin(p ^ q).count("1") for p, q in zip(bx, by, strict=True)) / (8 * len(bx)))
    return sum(shares) / len(shares)


def same_creative(a: CloneInfo, b: CloneInfo, cfg: Settings | None = None) -> bool:
    """Visual evidence only (references.json clone_collapse): same source, lengths within the tolerance and a
    fingerprint distance of at most max_distance."""
    cfg = cfg or load_settings("references")
    rule = cfg.get("clone_collapse")
    if a.source is None or a.source != b.source or a.duration is None or b.duration is None:
        return False
    if abs(a.duration - b.duration) > float(rule["duration_tolerance_sec"]):
        return False
    dist = fingerprint_distance(a.fingerprint or [], b.fingerprint or [])
    return dist is not None and dist <= float(rule["max_distance"])


def clone_groups(items: list[CloneInfo], cfg: Settings | None = None) -> list[list[int]]:
    """Clusters of the same creative (single-link); every reference appears once, singletons included."""
    cfg = cfg or load_settings("references")
    groups: list[list[CloneInfo]] = []
    for it in sorted(items, key=lambda x: x.ref_id):
        hit = [g for g in groups if any(same_creative(it, o, cfg) for o in g)]
        merged = [it] + [o for g in hit for o in g]
        groups = [g for g in groups if g not in hit] + [merged]
    return sorted((sorted(o.ref_id for o in g) for g in groups), key=lambda g: g[0])


def annotator_agreement(primary: dict, second: dict, cfg: Settings | None = None) -> dict:
    """Agreement of a second annotator with the primary observation (references.json cross_check): equal dominant
    hook type, equal coarse and exact role sequences, the share of shots with the same role and the share of hook
    types with the same yes/no answer. ``agree`` = every field in cross_check.require is equal."""
    cfg = cfg or load_settings("references")
    a, b = primary.get("shot_roles") or [], second.get("shot_roles") or []
    ha, hb = primary.get("hook_types") or {}, second.get("hook_types") or {}
    keys = sorted(set(ha) | set(hb))
    out = {"dominant_hook_type": primary.get("dominant_hook_type") == second.get("dominant_hook_type"),
           "coarse_role_sequence": coarse_sequence(primary.get("role_sequence") or [], cfg)
           == coarse_sequence(second.get("role_sequence") or [], cfg),
           "role_sequence": list(primary.get("role_sequence") or []) == list(second.get("role_sequence") or []),
           "shot_role_share": round(sum(x == y for x, y in zip(a, b, strict=False)) / len(a), 4)
           if a and len(a) == len(b) else None,
           "hook_type_answer_share": round(sum(ha.get(k) == hb.get(k) for k in keys) / len(keys), 4)
           if keys else None}
    require = cfg.get("cross_check")["require"]
    out["agree"] = all(out[f] for f in require)
    out["disagree_on"] = [f for f in require if not out[f]]
    return out


def majority_hook(votes: list[str | None], need: int) -> str | None:
    """The hook type at least ``need`` annotators gave (references.json hook_consensus); None = no majority."""
    counts = Counter(v for v in votes if v)
    if not counts:
        return None
    hook, n = counts.most_common(1)[0]
    return hook if n >= need else None


def clone_observation_conflicts(groups: list[list[int]], observations: dict[int, dict],
                                cfg: Settings | None = None) -> dict[int, list[int]]:
    """Members of one clone group whose model observations differ on a compared field (references.json
    clone_observation.compare): reference id -> the sibling ids it disagrees with. One video must carry one
    observation; analysis copies it from the earliest analysed member, so a conflict means an older, unsynced
    analysis."""
    cfg = cfg or load_settings("references")
    fields = cfg.get("clone_observation")["compare"]
    out: dict[int, list[int]] = {}
    for g in groups:
        seen = [i for i in g if i in observations]
        for i in seen:
            diff = [j for j in seen if j != i and any(observations[i].get(f) != observations[j].get(f)
                                                       for f in fields)]
            if diff:
                out[i] = diff
    return out


def resolve_signals(signals: dict[str, float], cfg: Settings | None = None) -> dict[str, float]:
    """Signals at the resolution of their source (references.json signal_resolution): a value is floored to a
    whole multiple of its step, e.g. days_active to whole days because Meta start dates are date-only, so ads that
    started the same day tie whatever the time of the measurement."""
    cfg = cfg or load_settings("references")
    steps = cfg.get("signal_resolution")
    out = dict(signals)
    for k, step in steps.items():
        if k in out and out[k] is not None and step:
            out[k] = math.floor(out[k] / step + 1e-9) * step
    return out


def success_scores(refs: list[RefSignals], cfg: Settings | None = None,
                   clones: list[list[int]] | None = None) -> dict[int, dict]:
    """Σ w_i · percentile(signal_i | platform, content type, age group); groups smaller than the minimum
    fall back to the platform. Returns per reference: score, is_successful and a trace.

    ``clones`` (clone_groups): copies of one creative form one population entry (median signal values, earliest
    reference as its representative) and every member gets that entry's score (references.json clone_collapse)."""
    cfg = cfg or load_settings("references")
    weights, pg = cfg.get("success_signals"), cfg.get("percentile_groups")
    threshold = cfg.get("success_threshold")
    refs = [RefSignals(r.ref_id, r.platform, r.content_type, r.posted_at, r.measured_at,
                       resolve_signals(r.signals, cfg)) for r in refs]
    by_id = {r.ref_id: r for r in refs}
    rep_of = {r.ref_id: r.ref_id for r in refs}
    members: dict[int, list[int]] = {}
    for g in clones or []:
        g = [i for i in g if i in by_id]
        if len(g) > 1:
            for i in g:
                rep_of[i] = g[0]
            members[g[0]] = g
    reps: dict[int, RefSignals] = {}
    for rid, r in by_id.items():
        if rep_of[rid] != rid:
            continue
        g = members.get(rid, [rid])
        sig = {k: statistics.median(by_id[i].signals[k] for i in g if k in by_id[i].signals)
               for k in {k for i in g for k in by_id[i].signals}}
        reps[rid] = RefSignals(rid, r.platform, r.content_type, r.posted_at, r.measured_at, sig)
    population = list(reps.values())

    def key(r: RefSignals, by: list[str]) -> tuple:
        vals = {"platform": r.platform, "content_type": r.content_type or "",
                "age_group": age_group(r.posted_at, r.measured_at, cfg)}
        return tuple(vals[b] for b in by)

    out: dict[int, dict] = {}
    for orig in refs:
        r = reps[rep_of[orig.ref_id]]
        w = weights.get(r.platform)
        if not w:
            out[orig.ref_id] = {"score": None, "is_successful": False,
                                "steps": [f"no signals defined for {r.platform}"]}
            continue
        terms, total, wsum = [], 0.0, 0.0
        for sig, wt in w.items():
            if sig not in r.signals:
                terms.append({"signal": sig, "weight": wt, "missing": True})
                continue
            by = pg["by"]
            group = [o.signals[sig] for o in population if o.platform == r.platform and sig in o.signals
                     and key(o, by) == key(r, by)]
            if len(group) < pg["min_group_size"]:
                by = pg["fallback_by"]
                group = [o.signals[sig] for o in population if sig in o.signals and key(o, by) == key(r, by)]
            p = mid_rank_percentile(r.signals[sig], group)
            terms.append({"signal": sig, "weight": wt, "value": r.signals[sig], "percentile": round(p, 4),
                          "group": dict(zip(by, key(r, by), strict=True)), "group_size": len(group),
                          "ties": sum(1 for v in group if v == r.signals[sig])})
            total += wt * p
            wsum += wt
        if wsum == 0:
            out[orig.ref_id] = {"score": None, "is_successful": False, "terms": terms,
                                "steps": ["no signal values"], "source": cfg.source("success_signals")}
            continue
        # missing signals are left out and the remaining weights renormalised (design decision)
        score = total / wsum
        steps = [" + ".join(f"{t['weight']}*{t['percentile']}" for t in terms if "percentile" in t)
                 + f" / {wsum} = {score:.4f}", f"threshold {threshold}"]
        tied = [t for t in terms if t.get("ties", 0) > 1]
        at_tie = math.isclose(score, threshold, abs_tol=1e-9) and bool(tied)
        if at_tie:
            steps.append("score equals the threshold through tied values ("
                         + ", ".join(f"{t['signal']}: {t['ties']} equal of {t['group_size']}" for t in tied) + ")")
        res = {"score": round(score, 4), "is_successful": score >= threshold, "terms": terms, "steps": steps,
               "tie_at_threshold": at_tie, "source": cfg.source("success_signals")}
        if rep_of[orig.ref_id] in members:
            res["clone_group"] = members[rep_of[orig.ref_id]]
            res["steps"].insert(0, f"same creative as {members[rep_of[orig.ref_id]]}: one population entry "
                                   f"({cfg.source('clone_collapse')})")
        out[orig.ref_id] = res
    return out


# --------------------------------------------------------------------------- own winners
@dataclass
class OwnPost:
    post_id: str
    platform: str
    account: str
    format: str
    type: str  # organic | ad
    posted_at: datetime
    goal: str | None = None
    impressions: float = 0
    interactions: float = 0
    plays_3s: float = 0
    clicks: float = 0
    conversions: float = 0


def _rate(p: OwnPost, num: str, den: str, per: float = 1) -> float | None:
    d = getattr(p, den)
    return None if not d else getattr(p, num) / d * per


def identify_winners(posts: list[OwnPost], conversion_type: str, cfg: Settings | None = None) -> list[dict]:
    """T3.5 winner rules. Organic: engagement rate in the top 10% of the same account and format over the
    last 30 days. Ad: after >= 5,000 impressions, top 10% of the account on the primary metric."""
    cfg = cfg or load_settings("references")
    org, ad = cfg.get("winner_organic"), cfg.get("winner_ad")
    rows: list[dict] = []
    groups: dict[tuple, list[tuple[OwnPost, str, float | None]]] = defaultdict(list)
    for p in posts:
        if p.type == "organic":
            v = _rate(p, org["numerator"], org["denominator"])
            groups[("organic", *(getattr(p, g) for g in org["group_by"]))].append((p, org["metric"], v))
        else:
            metric = ad["primary_metric_by_goal"].get(p.goal or "", "hook_rate")
            if metric == "conversion_rate":
                c = ad["conversion_rate"][conversion_type]
                v = _rate(p, c["numerator"], c["denominator"], c["per"])
            else:
                v = _rate(p, ad["hook_rate"]["numerator"], ad["hook_rate"]["denominator"])
            groups[("ad", metric, *(getattr(p, g) for g in ad["group_by"]))].append((p, metric, v))
    for gkey, items in groups.items():
        kind = gkey[0]
        rule = org if kind == "organic" else ad
        if kind == "organic":
            latest = max(p.posted_at for p, _, _ in items)
            eligible = [(p, m, v) for p, m, v in items if v is not None
                        and (latest - p.posted_at).days <= org["window_days"]]
        else:
            eligible = [(p, m, v) for p, m, v in items if v is not None and p.impressions >= ad["min_impressions"]]
        n_win = math.ceil(len(eligible) * rule["top_share"]) if eligible else 0
        ranked = sorted(eligible, key=lambda x: -x[2])
        winners = {id(x[0]) for x in ranked[:n_win]}
        cutoff = ranked[n_win - 1][2] if n_win else None
        for p, metric, v in items:
            elig = any(p is e[0] for e in eligible)
            reason = (f"{metric} {v:.4f} in top {int(rule['top_share'] * 100)}% of {len(eligible)} "
                      f"(cut-off {cutoff:.4f})" if id(p) in winners else
                      (f"{metric} {v:.4f} below cut-off" if elig and cutoff is not None else
                       "not eligible: " + ("under minimum impressions" if kind == "ad" else
                                           "outside the 30-day window or no impressions")))
            rows.append({"post_id": p.post_id, "type": kind, "metric": metric, "value": v,
                         "group": list(gkey[1:]), "eligible": elig, "is_winner": id(p) in winners, "reason": reason,
                         "source": cfg.source("winner_organic" if kind == "organic" else "winner_ad")})
    return rows


# --------------------------------------------------------------------------- profiles
@dataclass
class ProfileInput:
    ref_id: int
    role_sequence: list[str]
    slot_durations: list[float]
    dominant_hook_type: str | None
    dominant_emotion: str | None
    cuts_per_10s: float | None
    music_bpm: float | None
    # independence and structure checks (references.json profile_validity): the member's source (a competitor, or
    # the company's own winners of one project), its length and its analysed shots (start, end); None = unknown
    source: str | None = None
    duration: float | None = None
    shots: list[tuple[float, float]] | None = None
    fingerprint: list[str] | None = None
    # clone siblings (same creative) whose observation differs from this member's (clone_observation)
    clone_conflicts: list[int] | None = None
    # fields a second annotator observed differently (cross_check.require); None = not cross-checked or agrees
    cross_check_disagreements: list[str] | None = None
    # T3.5: a profile is built from successful references; False = no longer successful (None = not checked)
    successful: bool | None = None
    # hook_consensus: {"status", "majority", "votes"}; the hook used for grouping is the majority (None = no check)
    hook_consensus: dict | None = None


def clip_max_sec() -> float:
    """The ad clip maximum (§3.3.1, clip_rules.json duration.max_sec): the longest shot a plan can use."""
    return float(load_settings("clip_rules").get("duration")["max_sec"])


def reference_structure(shots: list[tuple[float, float]] | None, duration: float | None, clip_max: float,
                        cfg: Settings | None = None) -> dict:
    """Whether an analysed reference has an editable structure a profile may learn from (profile_validity.structure).
    One uncut take covering most of the ad, or a shot longer than the clip maximum, has none: the reference is still
    scored but adds no role, slot or cut structure to a profile."""
    cfg = cfg or load_settings("references")
    max_share = float(cfg.get("profile_validity")["structure"]["max_longest_shot_share"])
    out = {"editable": False, "shots": len(shots or []), "longest_shot_sec": None, "longest_shot_share": None,
           "reasons": [], "source": cfg.source("profile_validity")}
    if not shots:
        out["reasons"].append("no analysed shot list")
        return out
    longest = max(e - s for s, e in shots)
    total = duration if duration and duration > 0 else shots[-1][1] - shots[0][0]
    share = longest / total if total > 0 else 1.0
    out["longest_shot_sec"], out["longest_shot_share"] = round(longest, 2), round(share, 3)
    if longest > clip_max:
        out["reasons"].append(f"longest shot {longest:.2f} s is longer than the {clip_max:g} s clip maximum")
    if share > max_share:
        out["reasons"].append(f"one shot covers {share:.0%} of the ad (more than {max_share:.0%}): an uncut take, "
                              "not an edit structure")
    out["editable"] = not out["reasons"]
    return out


def _near_duplicate(m: ProfileInput, h: ProfileInput, cfg: Settings) -> bool:
    if m.fingerprint and h.fingerprint:  # visual evidence decides (clone_collapse)
        return same_creative(CloneInfo(m.ref_id, m.source, m.duration, m.fingerprint),
                             CloneInfo(h.ref_id, h.source, h.duration, h.fingerprint), cfg)
    tol = float(cfg.get("profile_validity")["independence"]["near_duplicate"]["duration_tolerance_sec"])
    return (m.source is not None and m.source == h.source and m.role_sequence == h.role_sequence
            and m.shots is not None and h.shots is not None and len(m.shots) == len(h.shots)
            and m.duration is not None and h.duration is not None and abs(m.duration - h.duration) <= tol)


def independent_members(members: list[ProfileInput], cfg: Settings | None = None) -> list[list[int]]:
    """Near-duplicate members count once: the same creative by its frame fingerprint (clone_collapse) when both
    have one, otherwise same source, same role sequence and shot count and total length within
    duration_tolerance_sec. Returns the clusters of reference ids."""
    cfg = cfg or load_settings("references")
    clusters: list[list[ProfileInput]] = []
    for m in sorted(members, key=lambda x: x.ref_id):
        for c in clusters:
            if _near_duplicate(m, c[0], cfg):
                c.append(m)
                break
        else:
            clusters.append([m])
    return [[x.ref_id for x in c] for c in clusters]


def profile_validity(cand: dict, members: list[ProfileInput], clip_max: float | None = None,
                     cfg: Settings | None = None) -> dict:
    """Added conditions on top of the T3.5 profile rule: editable member structures,
    independent members from several sources, the required roles and a cut frequency a plan can follow.
    A candidate that fails is kept with its reasons and cannot be approved."""
    cfg = cfg or load_settings("references")
    clip_max = clip_max_sec() if clip_max is None else clip_max
    rule = cfg.get("profile_validity")
    min_refs = int(cfg.get("profile")["min_references"])
    reasons: list[str] = []
    warnings: list[str] = []
    gone = [m.ref_id for m in members if m.successful is False]
    if gone:
        reasons.append(f"reference(s) {sorted(gone)} are no longer successful (T3.5 success score below "
                       f"{cfg.get('success_threshold')})")
    flat = [m for m in members if not reference_structure(m.shots, m.duration, clip_max, cfg)["editable"]]
    if flat:
        reasons.append(f"reference(s) {sorted(m.ref_id for m in flat)} have no editable structure (an uncut take "
                       f"or a shot longer than {clip_max:g} s)")
    sources = {m.source or "unknown" for m in members}
    need_src = int(rule["independence"]["min_distinct_sources"])
    if len(sources) < need_src:
        reasons.append(f"members come from {len(sources)} source(s); at least {need_src} distinct sources are "
                       "needed (one advertiser's template is not a category pattern)")
    clusters = independent_members(members, cfg)
    if len(clusters) < min_refs:
        dup = [c for c in clusters if len(c) > 1]
        reasons.append(f"{len(clusters)} independent reference(s) once near-duplicates count once "
                       f"({'; '.join('/'.join(map(str, c)) for c in dup) or 'none'}); at least {min_refs} are needed")
    conflicted = {m.ref_id: m.clone_conflicts for m in members if m.clone_conflicts}
    if conflicted:
        fields = "/".join(cfg.get("clone_observation")["compare"])
        reasons.append("the same video was observed differently (" + "; ".join(
            f"{i} vs {', '.join(map(str, js))}" for i, js in sorted(conflicted.items()))
            + f" disagree on {fields}): re-analyse the clone group before using it")
    hook = cand.get("dominant_hook_type")
    off = {m.ref_id: m.hook_consensus for m in members
           if m.hook_consensus is not None and m.hook_consensus.get("majority") != hook}
    if off:
        reasons.append(f"member(s) without a majority {hook} hook across the annotators (" + "; ".join(
            f"{i}: {c.get('status')}" + (f" {c['majority']}" if c.get("majority") else "")
            for i, c in sorted(off.items())) + ")")
    split = {m.ref_id: m.cross_check_disagreements for m in members if m.cross_check_disagreements}
    if split:
        reasons.append("a second annotator observed member(s) differently (" + "; ".join(
            f"{i}: {', '.join(f)}" for i, f in sorted(split.items())) + "): the profile is not reliable enough")
    seq = list(cand.get("role_sequence") or [])
    missing = [r for r in rule["required_roles"] if r not in seq]
    if missing:
        reasons.append(f"role sequence {' > '.join(seq) or '(empty)'} has no {', '.join(missing)} role")
    cf = cand.get("cut_frequency")
    if cf is None or cf <= 0:
        reasons.append("median cut frequency is 0: the members have no cuts to follow")
    elif 10 / cf > clip_max:
        reasons.append(f"median cut frequency {cf:g} per 10 s gives {10 / cf:.1f} s shots, longer than the "
                       f"{clip_max:g} s clip maximum")
    rec = [r for r in rule.get("recommended_roles", []) if r not in seq]
    if rec:
        warnings.append(f"no {', '.join(rec)} role: plans from this profile end without a closing beat")
    return {"valid": not reasons, "reasons": reasons, "warnings": warnings, "distinct_sources": len(sources),
            "independent_members": clusters, "clip_max_sec": clip_max, "rules": f"references@{cfg.version}",
            "source": cfg.source("profile_validity")}


def coarse_sequence(seq: list[str], cfg: Settings | None = None) -> list[str]:
    """The coarse role sequence (profile_grouping.coarse_roles), consecutive equal parts merged."""
    cfg = cfg or load_settings("references")
    mapping = cfg.get("profile_grouping")["coarse_roles"]
    out: list[str] = []
    for r in seq:
        c = mapping.get(r, r)
        if not out or out[-1] != c:
            out.append(c)
    return out


def derive_profile_sequence(members: list[ProfileInput], cfg: Settings | None = None) -> tuple[list[str], list[float]]:
    """The profile's role sequence from the members' actual roles: roles that at least min_role_share of the members
    have, ordered by the median relative start of their section; slot = median section length among those members."""
    cfg = cfg or load_settings("references")
    share = float(cfg.get("profile_grouping")["min_role_share"])
    starts: dict[str, list[float]] = defaultdict(list)
    lengths: dict[str, list[float]] = defaultdict(list)
    for m in members:
        total = sum(m.slot_durations) or 1.0
        t, seen = 0.0, {}
        for role, dur in zip(m.role_sequence, m.slot_durations, strict=False):
            if role not in seen:
                seen[role] = [t / total, 0.0]
            seen[role][1] += dur
            t += dur
        for role, (st, ln) in seen.items():
            starts[role].append(st)
            lengths[role].append(ln)
    keep = [r for r in starts if len(starts[r]) >= share * len(members)]
    keep.sort(key=lambda r: (statistics.median(starts[r]), r))
    return keep, [round(statistics.median(lengths[r]), 2) for r in keep]


def suggest_profiles(refs: list[ProfileInput], cfg: Settings | None = None,
                     clip_max: float | None = None) -> list[dict]:
    """Group successful references with an editable structure by (coarse role sequence, dominant hook type) (T3.5,
    widened by profile_grouping); groups of >= 3 become profile candidates whose role sequence and slot lengths come
    from the members' actual roles, with median cut frequency and tempo and the most common emotion.
    Each candidate carries its validity (profile_validity); an invalid one cannot be approved."""
    cfg = cfg or load_settings("references")
    clip_max = clip_max_sec() if clip_max is None else clip_max
    rule = cfg.get("profile")
    groups: dict[tuple, list[ProfileInput]] = defaultdict(list)
    for r in refs:
        if not reference_structure(r.shots, r.duration, clip_max, cfg)["editable"]:
            continue  # still scored, but never adds structure to a profile
        if r.role_sequence and r.dominant_hook_type and r.dominant_hook_type != "none":
            groups[(tuple(coarse_sequence(r.role_sequence, cfg)), r.dominant_hook_type)].append(r)
    out = []
    for (coarse, hook), members in groups.items():
        if len(members) < rule["min_references"]:
            continue
        seq, slots = derive_profile_sequence(members, cfg)
        cuts = [m.cuts_per_10s for m in members if m.cuts_per_10s is not None]
        bpm = [m.music_bpm for m in members if m.music_bpm]
        emotions = Counter(m.dominant_emotion for m in members if m.dominant_emotion)
        cand = {
            "role_sequence": list(seq), "dominant_hook_type": hook, "slot_durations": slots,
            "grouping": {"coarse_sequence": list(coarse), "source": cfg.source("profile_grouping"),
                         "members": [{"reference_id": m.ref_id, "role_sequence": list(m.role_sequence)}
                                     for m in sorted(members, key=lambda x: x.ref_id)]},
            "cut_frequency": round(statistics.median(cuts), 3) if cuts else None,
            "music_tempo": round(statistics.median(bpm), 1) if bpm else None,
            "dominant_emotion": emotions.most_common(1)[0][0] if emotions else None,
            "reference_ids": sorted(m.ref_id for m in members), "source": cfg.source("profile"),
        }
        cand["validity"] = profile_validity(cand, members, clip_max, cfg)
        out.append(cand)
    return sorted(out, key=lambda p: -len(p["reference_ids"]))
