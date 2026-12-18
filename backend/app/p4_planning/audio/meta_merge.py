"""Merge-on-write of PLAN.plan_meta for the long audio jobs.

Saving the whole plan_meta a job loaded at its start would drop any write made to the plan while the job ran (for
example a storyboard_sfx change). A job's DB session therefore gets a ``before_flush`` listener (``guard``): for a
dirty Plan whose plan_meta changed, the changes this session made (its value against the one it loaded,
``merge_diff``) are applied onto the row as it is in the database now, read with SELECT ... FOR UPDATE. Every other
key keeps the database's value. Dicts merge key by key; change_log keeps the database's entries and appends the new
ones. Only the jobs' own sessions are affected."""
from __future__ import annotations

import copy

from sqlalchemy import event, inspect, text
from sqlalchemy.orm import Session

from app.models import Plan

_MISSING = object()
APPEND_KEYS = ("change_log",)


def merge_diff(current: dict, old: dict, new: dict) -> dict:
    """``current`` (the database's value) with the changes from ``old`` to ``new`` applied (pure): a key added or
    changed in ``new`` is written, a key removed is removed, an untouched key keeps ``current``'s value; dicts on
    all three sides merge recursively; for ``APPEND_KEYS`` lists that ``new`` only extended, the new entries are
    appended to ``current``'s list."""
    out = copy.deepcopy(current) if isinstance(current, dict) else {}
    for k in set(old) | set(new):
        o, n = old.get(k, _MISSING), new.get(k, _MISSING)
        if o == n:
            continue
        if n is _MISSING:
            out.pop(k, None)
        elif isinstance(o, dict) and isinstance(n, dict) and isinstance(out.get(k), dict):
            out[k] = merge_diff(out[k], o, n)
        elif (k in APPEND_KEYS and isinstance(o, list) and isinstance(n, list) and n[:len(o)] == o
              and isinstance(out.get(k), list)):
            out[k] = [*out[k], *copy.deepcopy(n[len(o):])]
        else:
            out[k] = copy.deepcopy(n)
    return out


def _before_flush(session: Session, _ctx, _instances) -> None:
    for obj in list(session.dirty):
        if not isinstance(obj, Plan):
            continue
        hist = inspect(obj).attrs.plan_meta.history
        if not hist.has_changes() or not hist.deleted:
            continue
        old, new = hist.deleted[0] or {}, obj.plan_meta or {}
        row = session.connection().execute(text("SELECT plan_meta FROM plan WHERE plan_id = :i FOR UPDATE"),
                                           {"i": obj.plan_id}).scalar()
        if row is None:
            continue
        obj.plan_meta = merge_diff(row, old, new)


def guard(session: Session) -> Session:
    """Attach the merge-on-write listener to ``session`` (once); anything that is not a Session (a test stub) is
    returned as it is."""
    if isinstance(session, Session) and not event.contains(session, "before_flush", _before_flush):
        event.listen(session, "before_flush", _before_flush)
    return session
