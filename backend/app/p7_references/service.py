"""DFD 7.0 / 9.0 (winner detection) services on top of the pure rules in p7_references.scoring."""
from __future__ import annotations

import csv
import io
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.rules import load_settings
from app.models import Category, Profile, Project, Reference, ReferenceMetric
from app.p7_references.scoring import (
    CloneInfo,
    OwnPost,
    ProfileInput,
    RefSignals,
    clip_max_sec,
    clone_groups,
    clone_observation_conflicts,
    identify_winners,
    profile_validity,
    reference_structure,
    success_scores,
    suggest_profiles,
)


class ImportError_(ValueError):
    pass


def parse_dt(v: str | None) -> datetime | None:
    if not v:
        return None
    d = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- success score (T3.5)
def latest_signals(db: Session, ref: Reference) -> tuple[dict[str, float], dict[str, float], datetime | None]:
    cfg = load_settings("references")
    wanted = set(cfg.get("success_signals").get(ref.platform, {}))
    labels_wanted = set(cfg.get("separate_labels").get(ref.platform, []))
    sub = (select(ReferenceMetric.signal, func.max(ReferenceMetric.timestamp).label("ts"))
           .where(ReferenceMetric.reference_id == ref.reference_id).group_by(ReferenceMetric.signal).subquery())
    rows = db.execute(select(ReferenceMetric).join(sub, (ReferenceMetric.signal == sub.c.signal)
                                                   & (ReferenceMetric.timestamp == sub.c.ts))
                      .where(ReferenceMetric.reference_id == ref.reference_id)).scalars().all()
    signals = {m.signal: m.value for m in rows if m.signal in wanted}
    labels = {m.signal: m.value for m in rows if m.signal in labels_wanted}
    measured = max((m.timestamp for m in rows), default=None)
    return signals, labels, measured


def ensure_fingerprint(r: Reference) -> list[str] | None:
    """The reference video's frame fingerprint (clone_collapse), computed once from its proxy or media file and
    kept in analysis_meta.fingerprint; None without media."""
    from app.p2_preprocess import media_io
    from app.p7_references.analysis import frame_fingerprint

    version = load_settings("references").version
    meta = r.analysis_meta or {}
    fp = meta.get("fingerprint") or {}
    if fp.get("hashes"):
        return fp["hashes"]
    if not r.media_path:
        return None
    proxy = storage.abspath(f"references/{r.project_id}/{r.reference_id}/proxy.mp4")
    path = proxy if proxy.exists() else storage.abspath(r.media_path)
    if not path.exists():
        return None
    duration = (r.perceptual_summary or {}).get("duration_sec") or media_io.probe(path)["duration_sec"]
    hashes = frame_fingerprint(path, float(duration))
    r.analysis_meta = {**meta, "fingerprint": {"hashes": hashes, "rules": f"references@{version}"}}
    return hashes


def clone_info(r: Reference) -> CloneInfo:
    src = f"competitor:{r.competitor_id}" if r.competitor_id is not None else None
    duration = (r.perceptual_summary or {}).get("duration_sec")
    return CloneInfo(r.reference_id, src, duration, ensure_fingerprint(r) if duration else None)


# the model observation of a reference video (clone_observation): what a copy carries to the same creative
OBSERVATION_COLUMNS = ("role_sequence", "cuts_per_10s", "music_bpm", "hook_types", "dominant_emotion",
                       "perceptual_summary", "model_version")
OBSERVATION_META = ("instruction", "provider", "input_mode", "correction_rounds", "llm_logs")


def observation(r: Reference) -> dict:
    """The compared fields of a reference's observation (references.json clone_observation.compare)."""
    ps = r.perceptual_summary or {}
    return {"dominant_hook_type": ps.get("dominant_hook_type"), "role_sequence": list(r.role_sequence or [])}


def analysed_clones(db: Session, r: Reference, info: CloneInfo | None = None) -> list[Reference]:
    """Other analysed references of the same source whose video is the same creative (clone_collapse test)."""
    from app.p7_references.scoring import same_creative

    info = info or clone_info(r)
    if info.source is None or not info.fingerprint:
        return []
    others = db.scalars(select(Reference).where(Reference.competitor_id == r.competitor_id,
                                                Reference.reference_id != r.reference_id,
                                                Reference.media_path.isnot(None))
                        .order_by(Reference.reference_id)).all()
    return [o for o in others if (o.analysis_meta or {}).get("status") == "ready" and o.role_sequence
            and same_creative(info, clone_info(o))]


def copy_observation(dst: Reference, src: Reference) -> None:
    """One video, one observation (clone_observation): dst takes src's model observation and says so."""
    for col in OBSERVATION_COLUMNS:
        setattr(dst, col, getattr(src, col))
    smeta = src.analysis_meta or {}
    version = load_settings("references").version
    dst.analysis_meta = {**(dst.analysis_meta or {}), **{k: smeta.get(k) for k in OBSERVATION_META},
                         "observation_copied_from": {"reference_id": src.reference_id,
                                                     "at": datetime.now(UTC).isoformat(),
                                                     "rules": f"references@{version}"}}


def clone_conflicts(db: Session, refs: list[Reference]) -> dict[int, list[int]]:
    """Reference id -> analysed clone siblings that observed the same video differently."""
    out: dict[int, list[int]] = {}
    for r in refs:
        sibs = analysed_clones(db, r)
        if sibs:
            groups = [[r.reference_id] + [o.reference_id for o in sibs]]
            obs = {r.reference_id: observation(r), **{o.reference_id: observation(o) for o in sibs}}
            hit = clone_observation_conflicts(groups, obs).get(r.reference_id)
            if hit:
                out[r.reference_id] = hit
    return out


def recompute_success_scores(db: Session) -> dict[int, dict]:
    """Percentiles are relative to all competitor references (signals are already normalised per
    subreddit/hour or account, report §2.4), grouped by platform, content type and age group."""
    refs = db.scalars(select(Reference).where(Reference.source_type == "competitor")).all()
    inputs, labels = [], {}
    for r in refs:
        sig, lab, measured = latest_signals(db, r)
        labels[r.reference_id] = lab
        inputs.append(RefSignals(r.reference_id, r.platform, r.content_type or "", r.posted_at, measured, sig))
    # copies of one creative are one population entry (clone_collapse; visual evidence only)
    clones = clone_groups([clone_info(r) for r in refs])
    results = success_scores(inputs, clones=clones)
    version = load_settings("references").version
    for r in refs:
        res = results[r.reference_id]
        r.success_score = res["score"]
        r.analysis_meta = {**(r.analysis_meta or {}), "success": {**res, "labels": labels[r.reference_id],
                                                                  "rules": f"references@{version}"}}
    db.commit()
    return results


def is_successful(ref: Reference) -> bool:
    if ref.source_type == "winner":
        return True
    thr = load_settings("references").get("success_threshold")
    return ref.success_score is not None and ref.success_score >= thr


# --------------------------------------------------------------------------- own winners (Ç-11)
OWN_COLUMNS = ["post_id", "platform", "account", "format", "type", "goal", "posted_at", "impressions",
               "interactions", "plays_3s", "clicks", "conversions"]


def import_own_metrics(db: Session, project: Project, csv_bytes: bytes, media_lookup=None) -> dict:
    """§3.4 (c): metrics exported from the company's own accounts. Winners (T3.5) become
    REFERENCE(source_type='winner') rows with their metrics; the raw file is kept in storage."""
    text = csv_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in OWN_COLUMNS if c not in (reader.fieldnames or []) and c != "goal"]
    if missing:
        raise ImportError_(f"missing CSV columns: {missing}")
    posts, extra = [], {}
    for i, row in enumerate(reader, start=2):
        try:
            typ = row["type"].strip().lower()
            if typ not in ("organic", "ad"):
                raise ValueError(f"type must be organic or ad, got {row['type']!r}")
            p = OwnPost(post_id=row["post_id"].strip(), platform=row["platform"].strip().lower(),
                        account=row["account"].strip(), format=row["format"].strip().lower(), type=typ,
                        posted_at=parse_dt(row["posted_at"]), goal=(row.get("goal") or "").strip().lower() or None,
                        **{k: float(row[k] or 0) for k in ("impressions", "interactions", "plays_3s", "clicks",
                                                           "conversions")})
            if p.posted_at is None:
                raise ValueError("posted_at is required")
        except (ValueError, KeyError) as e:
            raise ImportError_(f"line {i}: {e}") from e
        posts.append(p)
        extra[p.post_id] = {"content_type": (row.get("content_type") or "").strip() or None,
                            "media_file": (row.get("media_file") or "").strip() or None}
    category = db.get(Category, project.category_id)
    rows = identify_winners(posts, category.conversion_type)
    stamp = datetime.now(UTC)
    raw_rel = f"own_metrics/{project.project_id}/{stamp.strftime('%Y%m%dT%H%M%SZ')}.csv"
    storage.abspath(raw_rel).parent.mkdir(parents=True, exist_ok=True)
    storage.abspath(raw_rel).write_bytes(csv_bytes)
    by_id = {p.post_id: p for p in posts}
    created = []
    for row in rows:
        if not row["is_winner"]:
            continue
        p = by_id[row["post_id"]]
        exists = db.scalar(select(Reference).where(Reference.project_id == project.project_id,
                                                   Reference.source_type == "winner",
                                                   Reference.external_id == p.post_id))
        ref = exists or Reference(project_id=project.project_id, platform=p.platform, source_type="winner",
                                  external_id=p.post_id)
        ref.posted_at, ref.content_type = p.posted_at, extra[p.post_id]["content_type"] or p.format
        ref.analysis_meta = {**(ref.analysis_meta or {}), "winner": {**row, "import": raw_rel}}
        if media_lookup and extra[p.post_id]["media_file"]:
            ref.media_path = media_lookup(extra[p.post_id]["media_file"], ref) or ref.media_path
        if not exists:
            db.add(ref)
        db.flush()
        for k in ("impressions", "interactions", "plays_3s", "clicks", "conversions"):
            db.add(ReferenceMetric(reference_id=ref.reference_id, timestamp=stamp, signal=k, value=getattr(p, k)))
        if row["value"] is not None:
            db.add(ReferenceMetric(reference_id=ref.reference_id, timestamp=stamp, signal=row["metric"],
                                   value=row["value"]))
        created.append(ref.reference_id)
    db.commit()
    return {"posts": len(posts), "winners": len(created), "reference_ids": created, "rows": rows, "raw_file": raw_rel}


# --------------------------------------------------------------------------- profiles (UC17/UC18)
def cross_check_disagreements(r: Reference) -> list[str] | None:
    """Fields the second annotator (references.json cross_check.provider) observed differently on this reference,
    when its cross-check matches the current primary observation; None when not cross-checked."""
    cc = load_settings("references").get("cross_check")
    rec = _cross_record(r, cc["provider"])
    if not rec:
        return None
    agreement = rec.get("agreement") or {}
    return [f for f in cc["require"] if not agreement.get(f)] or None


def _cross_record(r: Reference, provider: str) -> dict | None:
    """A cross-check record made on the current primary observation (another model version = stale)."""
    rec = ((r.analysis_meta or {}).get("cross_check") or {}).get(provider)
    return rec if rec and rec.get("primary_model_version") == r.model_version else None


def hook_consensus(r: Reference) -> dict:
    """The reference's dominant hook type across the annotators (references.json hook_consensus): the primary and
    the second annotator; where they disagree, the tiebreak's vote decides by majority."""
    from app.p7_references.scoring import majority_hook

    rule = load_settings("references").get("hook_consensus")
    primary = (r.perceptual_summary or {}).get("dominant_hook_type")
    second = _cross_record(r, rule["second"])
    third = _cross_record(r, rule["tiebreak"])
    votes = {"primary": primary, rule["second"]: second and second.get("dominant_hook_type"),
             rule["tiebreak"]: third and third.get("dominant_hook_type")}
    if second is None:
        return {"status": "not_checked", "majority": None, "votes": votes}
    if votes[rule["second"]] == primary:
        return {"status": "agreed", "majority": primary, "votes": votes}
    if third is None:
        return {"status": "tiebreak_pending", "majority": None, "votes": votes}
    m = majority_hook(list(votes.values()), int(rule["majority"]))
    return {"status": "majority" if m else "no_majority", "majority": m, "votes": votes}


def profile_input(r: Reference, conflicts: dict[int, list[int]] | None = None) -> ProfileInput:
    """A reference as a profile member: its structure, and its source for the independence check (a competitor;
    the company's own winners of one project count as one source)."""
    ps = r.perceptual_summary or {}
    shots = [(float(s["start"]), float(s["end"])) for s in ps.get("shots") or []] or None
    if r.competitor_id is not None:
        source = f"competitor:{r.competitor_id}"
    elif r.source_type == "winner":
        source = f"own:{r.project_id}"
    else:
        source = None
    fp = ((r.analysis_meta or {}).get("fingerprint") or {}).get("hashes")
    hc = hook_consensus(r)
    # grouping uses the majority hook; with three different hooks the reference adds no hook structure
    hook = hc["majority"] if hc["status"] in ("agreed", "majority") else (
        None if hc["status"] == "no_majority" else ps.get("dominant_hook_type"))
    return ProfileInput(r.reference_id, list(r.role_sequence or []), list(ps.get("slot_durations", [])),
                        hook, r.dominant_emotion, r.cuts_per_10s, r.music_bpm,
                        source=source, duration=ps.get("duration_sec"), shots=shots, fingerprint=fp,
                        clone_conflicts=(conflicts or {}).get(r.reference_id),
                        cross_check_disagreements=cross_check_disagreements(r), successful=is_successful(r),
                        hook_consensus=hc)


def _summary(category_name: str, prof: Profile, n: int, validity: dict) -> str:
    text = (f"{n} successful {category_name} references open with a "
            f"{(prof.dominant_hook_type or 'none').replace('_', ' ')} hook and follow "
            f"{' > '.join(prof.role_sequence or [])} (median slots "
            f"{', '.join(f'{d:g} s' for d in prof.slot_durations or [])}).")
    if not validity["valid"]:
        text += " Not usable: " + "; ".join(validity["reasons"]) + "."
    elif validity["warnings"]:
        text += " Weak: " + "; ".join(validity["warnings"]) + "."
    return text


def _recompute_roles_for(db: Session, profile_id: int) -> list[int]:
    """Briefs that use this profile get (or lose) the +0.5 hook bonus (T3.5): recompute their projects' ROLE_SCORE."""
    from app.models import Brief
    from app.p3_analysis.roles import recompute_project_roles

    pids = sorted({b.project_id for b in db.scalars(select(Brief).where(Brief.profile_id == profile_id))})
    for project_id in pids:
        if db.get(Project, project_id):
            recompute_project_roles(db, project_id)
    return pids


def set_profile_status(db: Session, prof: Profile, status: str, reason: str, actor: str) -> list[int]:
    """UC18 status change, logged in profile_meta.history (R6/R8); returns the recomputed project ids."""
    old = prof.approval_status
    if old == status:
        return []
    meta = dict(prof.profile_meta or {})
    meta["history"] = [*meta.get("history", []), {"at": datetime.now(UTC).isoformat(), "from": old, "to": status,
                                                  "reason": reason, "by": actor}]
    prof.profile_meta = meta
    prof.approval_status = status
    db.commit()
    return _recompute_roles_for(db, prof.profile_id)


def validate_profile(db: Session, prof: Profile, actor: str = "system") -> dict:
    """Re-run the validity check on a stored profile with its member references and the current rules. An approved
    profile that fails loses its approval (back to candidate, logged) and its briefs' role scores are recomputed."""
    members = db.scalars(select(Reference).where(Reference.profile_id == prof.profile_id)
                         .order_by(Reference.reference_id)).all()
    cand = {"role_sequence": prof.role_sequence, "cut_frequency": prof.cut_frequency,
            "dominant_hook_type": prof.dominant_hook_type}
    conflicts = clone_conflicts(db, list(members))
    validity = profile_validity(cand, [profile_input(r, conflicts) for r in members])
    validity["checked_at"] = datetime.now(UTC).isoformat()
    category = db.get(Category, prof.category_id)
    prof.profile_meta = {**(prof.profile_meta or {}), "validity": validity}
    prof.summary_sentence = _summary(category.name, prof, len(members), validity)
    db.commit()
    if not validity["valid"] and prof.approval_status == "approved":
        validity["recomputed_projects"] = set_profile_status(
            db, prof, "candidate", "validity check failed: " + "; ".join(validity["reasons"]), actor)
    return validity


def suggest_category_profiles(db: Session, category_id: int) -> dict:
    """Successful, analysed references of the same category -> profile candidates (>= 3 per group). References
    without an editable structure are listed with their reasons and add nothing; every candidate carries its
    validity (references.json profile_validity) and an invalid one cannot be approved."""
    refs = db.scalars(select(Reference).join(Project, Reference.project_id == Project.project_id)
                      .where(Project.category_id == category_id).order_by(Reference.reference_id)).all()
    usable = [r for r in refs if is_successful(r) and r.role_sequence]
    cfg = load_settings("references")
    clip_max = clip_max_sec()
    inputs, excluded = [], []
    conflicts = clone_conflicts(db, usable)
    for r in usable:
        pi = profile_input(r, conflicts)
        st = reference_structure(pi.shots, pi.duration, clip_max, cfg)
        r.analysis_meta = {**(r.analysis_meta or {}), "profile_structure": {**st, "rules": f"references@{cfg.version}"}}
        if not st["editable"]:
            excluded.append({"reference_id": r.reference_id, "reasons": st["reasons"]})
        inputs.append(pi)
    category = db.get(Category, category_id)
    out: list[Profile] = []
    for cand in suggest_profiles(inputs, cfg, clip_max):
        existing = db.scalars(select(Profile).where(Profile.category_id == category_id,
                                                    Profile.dominant_hook_type == cand["dominant_hook_type"],
                                                    Profile.approval_status != "rejected")).all()
        # the same group: the same coarse sequence (profile_grouping) or, for older profiles, the
        # same exact sequence
        coarse = cand["grouping"]["coarse_sequence"]
        prof = next((p for p in existing
                     if ((p.profile_meta or {}).get("grouping") or {}).get("coarse_sequence") == coarse), None)
        prof = prof or next((p for p in existing if list(p.role_sequence) == cand["role_sequence"]
                             and not ((p.profile_meta or {}).get("grouping"))), None)
        if prof is None:
            prof = Profile(category_id=category_id, approval_status="candidate")
            db.add(prof)
        n = len(cand["reference_ids"])
        validity = {**cand["validity"], "checked_at": datetime.now(UTC).isoformat()}
        prof.name = (f"{category.name}: {cand['dominant_hook_type']} hook, "
                     f"{' > '.join(cand['grouping']['coarse_sequence'])}")
        prof.role_sequence = cand["role_sequence"]
        prof.slot_durations = cand["slot_durations"]
        prof.cut_frequency = cand["cut_frequency"]
        prof.dominant_hook_type = cand["dominant_hook_type"]
        prof.dominant_emotion = cand["dominant_emotion"]
        prof.music_tempo = cand["music_tempo"]
        prof.summary_sentence = _summary(category.name, prof, n, validity)
        prof.profile_meta = {**(prof.profile_meta or {}), "validity": validity, "grouping": cand["grouping"]}
        members = [r for r in usable if r.reference_id in cand["reference_ids"]]
        # the profile is computed by code (rules version) from model answers of these model versions (R8)
        prof.model_version = ", ".join(sorted({r.model_version for r in members if r.model_version})) or None
        prof.audio_profile = {"music_tempo_bpm": cand["music_tempo"], "derived_from": "median of references",
                              "rules": f"references@{cfg.version}", "reference_ids": cand["reference_ids"]}
        db.flush()
        # the profile's members are this run's group: references that left it (regrouped, e.g. by hook_consensus)
        # are detached, so a later validity check reads the current members only
        for r in db.scalars(select(Reference).where(Reference.profile_id == prof.profile_id)).all():
            if r.reference_id not in cand["reference_ids"]:
                r.profile_id = None
        for r in members:
            r.profile_id = prof.profile_id
        out.append(prof)
    db.commit()
    # profiles of the category this run no longer forms (members no longer successful or regrouped) are checked
    # again with their current members, so a stale record never stays valid
    formed = {p.profile_id for p in out}
    for prof in db.scalars(select(Profile).where(Profile.category_id == category_id,
                                                 Profile.approval_status != "rejected")).all():
        if prof.profile_id not in formed:
            validate_profile(db, prof, "suggest")
    for prof in out:
        if prof.approval_status == "approved" and not prof.profile_meta["validity"]["valid"]:
            set_profile_status(db, prof, "candidate", "validity check failed: "
                               + "; ".join(prof.profile_meta["validity"]["reasons"]), "suggest")
    return {"profiles": out, "excluded": excluded, "considered": len(usable)}


# --------------------------------------------------------------------------- UC16 collection (official APIs)
def sync_competitor(db: Session, competitor, collectors=None, since: datetime | None = None) -> dict:
    """Run every collector for one competitor; upsert REFERENCE rows by (project, platform, external_id) and
    append REFERENCE_METRIC samples (signals, separate labels, raw metrics). Disabled collectors (no API
    keys) are reported, not errors. No user names are stored.

    ``since`` (optional) limits the collection to content posted after it; the periodic sampler
    (``p7_references.scheduler``) passes the platform's lookback window from ``collection.json``."""
    from app.p7_references.collectors import CollectorDisabled, CollectorError, CompetitorSpec, RedditCollector
    from app.p7_references.collectors.registry import get_collectors

    spec = CompetitorSpec(brand_name=competitor.brand_name, product_name=competitor.product_name,
                          meta_page_ids=list(competitor.meta_page_ids or []),
                          subreddits=list(competitor.subreddits or []), x_accounts=list(competitor.x_accounts or []))

    def history(external_id: str) -> list[tuple[datetime, float]]:
        ref = db.scalar(select(Reference).where(Reference.project_id == competitor.project_id,
                                                Reference.platform == "reddit",
                                                Reference.external_id == external_id))
        if ref is None:
            return []
        ms = db.scalars(select(ReferenceMetric).where(ReferenceMetric.reference_id == ref.reference_id,
                                                      ReferenceMetric.signal == "score")).all()
        return [(m.timestamp, m.value) for m in ms]

    out: dict[str, dict] = {}
    for col in collectors if collectors is not None else get_collectors():
        if isinstance(col, RedditCollector) and col._history is None:  # noqa: SLF001
            col._history = history  # noqa: SLF001
        if not col.enabled():
            out[col.platform] = {"status": "disabled",
                                 "message": "API keys not configured (live collection deferred); add references "
                                            "manually"}
            continue
        try:
            items = col.collect(spec, since=since)
        except (CollectorDisabled, CollectorError) as e:
            out[col.platform] = {"status": "error", "message": str(e)[:300]}
            continue
        created = updated = 0
        for it in items:
            ref = db.scalar(select(Reference).where(Reference.project_id == competitor.project_id,
                                                    Reference.platform == it.platform,
                                                    Reference.external_id == it.external_id))
            if ref is None:
                ref = Reference(project_id=competitor.project_id, competitor_id=competitor.competitor_id,
                                platform=it.platform, source_type="competitor", external_id=it.external_id,
                                analysis_meta={"collected": True, "internal_use_ack": True})
                db.add(ref)
                created += 1
            else:
                updated += 1
            ref.posted_at = it.posted_at or ref.posted_at
            ref.source_url = it.source_url or ref.source_url
            ref.content_type = ref.content_type or it.content_hint
            db.flush()
            for name, value in {**it.raw_metrics, **it.labels, **it.signals}.items():
                if value is not None:
                    db.add(ReferenceMetric(reference_id=ref.reference_id, timestamp=it.measured_at, signal=name,
                                           value=float(value)))
        db.commit()
        out[col.platform] = {"status": "ok", "created": created, "updated": updated}
    return out
