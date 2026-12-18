"""Deterministic combination of several providers' fixed-choice answers (ensemble mode).

The model observes; the code decides. Rule, per question (``llm.json → ensemble_rule``):

1. all providers give the same option -> that option (``unanimous``);
2. otherwise, if at least ``majority_min_voters`` providers answered and one option has a strict
   majority -> that option (``majority``; in practice: after a tiebreak provider was asked);
3. otherwise the most conservative option given (``conservative``): the option that credits the clip
   least, so a disagreement can never raise a score.

The conservative order of a question comes from the caller (e.g. derived from the scoring points with
``conservative_order_from_points``); without it the rule's ``conservative_default`` applies
(``last_option``: settings list options from most to least credit, e.g. yes/no, none/slight/clear).
Every vote is returned for traceability (R8).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from app.core.rules import load_settings


def ensemble_rule() -> dict:
    return load_settings("llm").get("ensemble_rule")


@dataclass
class ChoiceDecision:
    value: str
    how: str                  # unanimous | majority | conservative
    votes: dict[str, str]

    def as_dict(self) -> dict:
        return {"value": self.value, "how": self.how, "votes": self.votes}


def combine_choice(votes: dict[str, str], conservative_order: list[str], rule: dict | None = None) -> ChoiceDecision:
    """Deterministic merge of fixed-choice answers to one indicator question.

    1. all providers agree -> that answer;
    2. else, with at least ``majority_min_voters`` votes, a strict majority -> the majority answer;
    3. else the most conservative answer given, i.e. the first in ``conservative_order`` (the option that
       credits the clip least, so disagreement never raises a score).
    """
    rule = rule or ensemble_rule()
    if not votes:
        raise ValueError("no votes")
    counts = Counter(votes.values())
    if len(counts) == 1:
        return ChoiceDecision(next(iter(counts)), "unanimous", dict(votes))
    if len(votes) >= rule["majority_min_voters"]:
        top, n = counts.most_common(1)[0]
        if n * 2 > len(votes):
            return ChoiceDecision(top, "majority", dict(votes))
    rank = {o: i for i, o in enumerate(conservative_order)}
    given = sorted(counts, key=lambda o: (rank.get(o, len(rank)), o))
    return ChoiceDecision(given[0], "conservative", dict(votes))


def combine_answer_sets(answers: dict[str, dict[str, str]], conservative_orders: dict[str, list[str]],
                        rule: dict | None = None) -> tuple[dict[str, str], dict]:
    """Merge several providers' answers to the same set of questions (question -> option).

    Returns (combined answers, info) where info has ``disagreements`` (number of questions without
    unanimity) and ``questions`` (per-question decision with every provider's vote) for R8 traceability.
    Questions a provider did not answer are combined from the providers that did.
    """
    rule = rule or ensemble_rule()
    questions = sorted({q for a in answers.values() for q in a})
    combined: dict[str, str] = {}
    detail: dict[str, dict] = {}
    disagreements = 0
    for q in questions:
        votes = {p: a[q] for p, a in answers.items() if q in a}
        d = combine_choice(votes, conservative_orders.get(q, []), rule)
        combined[q] = d.value
        detail[q] = d.as_dict()
        disagreements += d.how != "unanimous"
    agreement = 1 - disagreements / len(questions) if questions else 1.0
    return combined, {"disagreements": disagreements, "agreement": round(agreement, 4), "questions": detail}


def conservative_order_from_points(points: dict[str, float], higher_is_better: bool = True) -> list[str]:
    """Option order for ``combine_choice`` from a scoring map (option -> points): the option that gives
    the clip the least credit comes first. Ties keep alphabetical order (deterministic)."""
    return sorted(points, key=lambda o: ((points[o] if higher_is_better else -points[o]), o))


@dataclass
class MergeResult:
    merged: dict[str, str]
    agreed: dict[str, bool] = field(default_factory=dict)
    basis: dict[str, str] = field(default_factory=dict)     # question -> unanimous | majority | conservative
    votes: dict[str, dict[str, str]] = field(default_factory=dict)
    rule: str = ""

    @property
    def disagreements(self) -> list[str]:
        return [q for q, ok in self.agreed.items() if not ok]

    def as_dict(self) -> dict:
        return {"rule": self.rule, "merged": self.merged, "basis": self.basis, "votes": self.votes,
                "disagreements": self.disagreements}


def merge_answers(answers: dict[str, dict[str, str]], options: dict[str, list[str]], rule: dict | None = None,
                  conservative: dict[str, list[str]] | None = None) -> MergeResult:
    """Merge per-provider answers (provider -> {question: option}) over the questions in ``options``
    (question -> allowed options, in settings order). ``conservative`` overrides the order per question
    (least credit first), e.g. for a negative indicator such as clutter where "yes" credits least."""
    rule = rule or ensemble_rule()
    conservative = conservative or {}
    res = MergeResult(merged={}, rule=rule["rule"])
    for q, opts in options.items():
        votes = {p: a[q] for p, a in answers.items() if q in a and a[q] in opts}
        if not votes:
            continue
        order = conservative.get(q)
        if order is None:
            order = list(reversed(opts)) if rule.get("conservative_default") == "last_option" else list(opts)
        d = combine_choice(votes, order, rule)
        res.merged[q] = d.value
        res.agreed[q] = d.how == "unanimous"
        res.basis[q] = d.how
        res.votes[q] = d.votes
    return res
