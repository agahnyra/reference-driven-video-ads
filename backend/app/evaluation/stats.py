"""Pure statistics for the F4 evaluation (report T3.7, §3.6.2). No hidden constants: every threshold,
margin, weighting and level is passed in by the caller (values come from config/settings/evaluation.json).

- Cohen's kappa and weighted kappa (Cohen, 1968) with linear or quadratic disagreement weights
- percent agreement, percentile-bootstrap CI of kappa
- prevalence (share of the most frequent answer) and PABAK (Byrt, Bishop and Carlin, 1993), reported next to
  kappa against the kappa paradox (Feinstein and Cicchetti, 1990)
- intraclass correlation, all six Shrout-Fleiss (1979) forms from the two-way ANOVA mean squares
- one-sided paired non-inferiority t-test against a margin (Lakens, 2017)
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import median as _median

import numpy as np
from scipy import stats as _st

WEIGHTS = (None, "linear", "quadratic")


# --------------------------------------------------------------------------- agreement
def _check_pairs(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"rating lists differ in length ({len(a)} vs {len(b)})")


def percent_agreement(a: Sequence, b: Sequence) -> float | None:
    """Share of units with identical answers (None for no units)."""
    _check_pairs(a, b)
    if not a:
        return None
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def majority_share(labels: Sequence, categories: Sequence) -> tuple[str | None, float | None]:
    """Prevalence of the most frequent answer: (option, share of units). Ties go to the first option in
    ``categories`` order. (None, None) for no units."""
    if not labels:
        return None, None
    counts = {c: 0 for c in categories}
    for x in labels:
        if x not in counts:
            raise ValueError(f"answer outside the category list: {x}")
        counts[x] += 1
    top = max(categories, key=lambda c: counts[c])
    return top, counts[top] / len(labels)


def pabak(a: Sequence, b: Sequence, k: int) -> float | None:
    """Prevalence- and bias-adjusted kappa (Byrt, Bishop and Carlin, 1993): kappa with equal marginals,
    (k * p_o - 1) / (k - 1) for k categories (2 p_o - 1 for yes/no). Unweighted agreement."""
    if k < 2:
        raise ValueError("PABAK needs at least two categories")
    po = percent_agreement(a, b)
    return None if po is None else (k * po - 1) / (k - 1)


def confusion_matrix(a: Sequence, b: Sequence, categories: Sequence) -> np.ndarray:
    _check_pairs(a, b)
    idx = {c: i for i, c in enumerate(categories)}
    unknown = {x for x in (*a, *b) if x not in idx}
    if unknown:
        raise ValueError(f"answers outside the category list: {sorted(map(str, unknown))}")
    m = np.zeros((len(categories), len(categories)), dtype=float)
    for x, y in zip(a, b, strict=True):
        m[idx[x], idx[y]] += 1
    return m


def disagreement_weights(k: int, weights: str | None) -> np.ndarray:
    """Cohen (1968) disagreement weights v_ij for k ordered categories: 0 on the diagonal.
    None -> 1 off the diagonal (unweighted kappa); linear -> |i-j|; quadratic -> (i-j)^2."""
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}")
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    if weights is None:
        return (i != j).astype(float)
    d = np.abs(i - j).astype(float)
    return d if weights == "linear" else d**2


def kappa_from_matrix(m: np.ndarray, weights: str | None = None) -> float | None:
    """kappa_w = 1 - sum(v * p_obs) / sum(v * p_exp) (Cohen, 1968). Equals Cohen's kappa for weights=None.
    Returns None when the expected disagreement is 0 (both raters used one and the same category):
    kappa is undefined there and the caller reports percent agreement instead."""
    n = m.sum()
    if n == 0:
        return None
    p = m / n
    exp = np.outer(p.sum(axis=1), p.sum(axis=0))
    v = disagreement_weights(m.shape[0], weights)
    de = float((v * exp).sum())
    if de <= 0:
        return None
    return 1.0 - float((v * p).sum()) / de


def cohen_kappa(a: Sequence, b: Sequence, categories: Sequence, weights: str | None = None) -> float | None:
    """Cohen's kappa (weights=None) or weighted kappa; ``categories`` fixes the (ordinal) order."""
    if not a:
        return None
    return kappa_from_matrix(confusion_matrix(a, b, categories), weights)


def kappa_bootstrap_ci(a: Sequence, b: Sequence, categories: Sequence, weights: str | None, resamples: int,
                       level: float, seed: int | str) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI over units (pairs resampled with replacement, seeded). Resamples in which
    kappa is undefined are skipped; None if fewer than half of them are defined."""
    _check_pairs(a, b)
    n = len(a)
    if n < 2:
        return None, None
    rng = np.random.default_rng(seed_int(seed))
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    cell = np.array([idx[x] * k + idx[y] for x, y in zip(a, b, strict=True)])
    picks = cell[rng.integers(0, n, size=(resamples, n))]                       # (R, n) cell ids
    offset = (np.arange(resamples) * k * k)[:, None]
    m = np.bincount((picks + offset).ravel(), minlength=resamples * k * k).reshape(resamples, k, k) / n
    exp = m.sum(axis=2)[:, :, None] * m.sum(axis=1)[:, None, :]
    v = disagreement_weights(k, weights)
    do = (v * m).sum(axis=(1, 2))
    de = (v * exp).sum(axis=(1, 2))
    ok = de > 0
    if ok.sum() < resamples / 2:
        return None, None
    vals = 1.0 - do[ok] / de[ok]
    tail = (1 - level) / 2
    lo, hi = np.quantile(vals, [tail, 1 - tail])
    return float(lo), float(hi)


def seed_int(seed: int | str) -> int:
    """Stable integer seed from an int or a string such as "<sample seed>:<indicator>" (SHA-256 based)."""
    if isinstance(seed, int):
        return seed
    return int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big")


def band_label(kappa: float | None, bands: Sequence[dict]) -> str | None:
    """Verbal label of a kappa value from ordered {min, label} bands (Landis and Koch, 1977)."""
    if kappa is None:
        return None
    label = None
    for b in sorted(bands, key=lambda x: x["min"]):
        if kappa >= b["min"]:
            label = b["label"]
    return label


# --------------------------------------------------------------------------- ICC
ICC_FORMS = ("ICC(1,1)", "ICC(2,1)", "ICC(3,1)", "ICC(1,k)", "ICC(2,k)", "ICC(3,k)")


def icc_all(matrix: Sequence[Sequence[float]]) -> dict[str, float]:
    """All six Shrout and Fleiss (1979) intraclass correlations for an n targets x k raters matrix
    without missing cells (rows = rated edits, columns = raters).

    ICC(1,*): one-way random; ICC(2,*): two-way random, absolute agreement; ICC(3,*): two-way mixed,
    consistency. ``*,1`` = single rater, ``*,k`` = mean of the k raters."""
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ICC needs at least 2 targets and 2 raters")
    if np.isnan(x).any():
        raise ValueError("ICC needs a complete matrix (no missing ratings)")
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    bms = ss_rows / (n - 1)                      # between targets
    jms = ss_cols / (k - 1)                      # between judges
    ems = ss_err / ((n - 1) * (k - 1))           # residual
    wms = (ss_cols + ss_err) / (n * (k - 1))     # within targets (one-way)

    def div(num: float, den: float) -> float:
        return float("nan") if den == 0 else float(num / den)

    return {
        "ICC(1,1)": div(bms - wms, bms + (k - 1) * wms),
        "ICC(2,1)": div(bms - ems, bms + (k - 1) * ems + k * (jms - ems) / n),
        "ICC(3,1)": div(bms - ems, bms + (k - 1) * ems),
        "ICC(1,k)": div(bms - wms, bms),
        "ICC(2,k)": div(bms - ems, bms + (jms - ems) / n),
        "ICC(3,k)": div(bms - ems, bms),
    }


def icc(matrix: Sequence[Sequence[float]], form: str) -> float:
    if form not in ICC_FORMS:
        raise ValueError(f"form must be one of {ICC_FORMS}")
    return icc_all(matrix)[form]


# --------------------------------------------------------------------------- non-inferiority
@dataclass(frozen=True)
class NonInferiorityResult:
    n: int
    mean_new: float
    mean_ref: float
    mean_diff: float
    sd_diff: float
    margin: float
    alpha: float
    t: float
    df: int
    p: float
    ci_level: float
    ci_low: float
    ci_high: float
    verdict: str            # "non_inferior" | "inconclusive"

    def as_dict(self) -> dict:
        return asdict(self)


def noninferiority_paired_t(new: Sequence[float], ref: Sequence[float], margin: float,
                            alpha: float) -> NonInferiorityResult:
    """One-sided paired non-inferiority t-test (Lakens, 2017).

    d_i = new_i - ref_i;  H0: mean(d) <= -margin;  H1: mean(d) > -margin.
    t = (mean(d) + margin) / (sd(d) / sqrt(n)), df = n - 1, p = P(T_df >= t).
    The reported CI is the two-sided (1 - 2*alpha) interval of mean(d); its lower bound > -margin exactly when
    p < alpha. A non-significant result is "inconclusive" (report §3.6.2), never "inferior"."""
    _check_pairs(new, ref)
    n = len(new)
    if n < 2:
        raise ValueError("the paired t-test needs at least 2 pairs")
    if margin < 0 or not 0 < alpha < 0.5:
        raise ValueError("margin must be >= 0 and 0 < alpha < 0.5")
    d = np.asarray(new, dtype=float) - np.asarray(ref, dtype=float)
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    se = sd_d / math.sqrt(n)
    df = n - 1
    if se == 0:
        t = math.inf if mean_d + margin > 0 else (-math.inf if mean_d + margin < 0 else 0.0)
        p = 0.0 if t == math.inf else (1.0 if t == -math.inf else 0.5)
        lo = hi = mean_d
    else:
        t = (mean_d + margin) / se
        p = float(_st.t.sf(t, df))
        crit = float(_st.t.ppf(1 - alpha, df))
        lo, hi = mean_d - crit * se, mean_d + crit * se
    return NonInferiorityResult(
        n=n, mean_new=float(np.mean(new)), mean_ref=float(np.mean(ref)), mean_diff=mean_d, sd_diff=sd_d,
        margin=margin, alpha=alpha, t=float(t), df=df, p=p, ci_level=1 - 2 * alpha, ci_low=float(lo),
        ci_high=float(hi), verdict="non_inferior" if p < alpha else "inconclusive")


# --------------------------------------------------------------------------- descriptives
def median(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(_median(vals)) if vals else None


def mean(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(sum(vals) / len(vals)) if vals else None
