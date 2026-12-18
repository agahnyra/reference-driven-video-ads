"""The statistics of T3.7 / §3.6.2 reproduce published values (kappa, weighted kappa, ICC, t-test).

Every expected value below is taken from a published source named in the test docstring; where a library
implementation is available in the image (scikit-learn, SciPy) it is used as a second, independent check.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from app.evaluation import stats


def _pairs(matrix: list[list[int]], cats: list[str]) -> tuple[list[str], list[str]]:
    a, b = [], []
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            a += [cats[i]] * n
            b += [cats[j]] * n
    return a, b


# --------------------------------------------------------------------------- Cohen's kappa
def test_cohen_kappa_textbook_2x2():
    """Wikipedia "Cohen's kappa", worked example: 50 proposals, yes/yes 20, yes/no 5, no/yes 10, no/no 15
    -> p_o = 0.70, p_e = 0.50, kappa = 0.40."""
    a, b = _pairs([[20, 5], [10, 15]], ["yes", "no"])
    assert stats.percent_agreement(a, b) == pytest.approx(0.70)
    assert stats.cohen_kappa(a, b, ["yes", "no"]) == pytest.approx(0.40)


def test_kappa_paradox_prevalence_and_pabak():
    """Feinstein and Cicchetti (1990) paradox, hand-computed: yes/yes 80, yes/no 10, no/yes 5, no/no 5 ->
    p_o = 0.85, p_e = 0.9*0.85 + 0.1*0.15 = 0.78, kappa = 0.07/0.22 = 0.318 despite 85% agreement.
    PABAK (Byrt, Bishop and Carlin, 1993) = 2 p_o - 1 = 0.70; k categories: (k p_o - 1)/(k - 1)."""
    a, b = _pairs([[80, 10], [5, 5]], ["yes", "no"])
    assert stats.cohen_kappa(a, b, ["yes", "no"]) == pytest.approx(0.07 / 0.22)
    assert stats.pabak(a, b, 2) == pytest.approx(0.70)
    assert stats.majority_share(a, ["yes", "no"]) == ("yes", pytest.approx(0.90))
    assert stats.majority_share(b, ["yes", "no"]) == ("yes", pytest.approx(0.85))
    a3, b3 = _pairs([[5, 1, 0], [1, 2, 1], [0, 0, 0]], ["low", "medium", "high"])   # p_o = 0.7
    assert stats.pabak(a3, b3, 3) == pytest.approx((3 * 0.7 - 1) / 2)
    assert stats.majority_share(["no", "yes"], ["yes", "no"]) == ("yes", 0.5)          # tie: first option
    assert stats.majority_share([], ["yes", "no"]) == (None, None) and stats.pabak([], [], 2) is None
    with pytest.raises(ValueError):
        stats.pabak(a, b, 1)


XERO = [[21, 12, 0, 0], [4, 17, 1, 0], [3, 9, 15, 2], [0, 0, 0, 1]]
XERO_CATS = ["normal", "benign", "suspected", "cancer"]


def test_kappa_and_linear_weighted_kappa_altman_xeromammograms():
    """Altman, D. G. (1991). Practical Statistics for Medical Research, Tables 14.3-14.4 (Boyd et al., 1982):
    two radiologists, 85 xeromammograms, 4 ordered categories. Published: kappa = 0.47,
    weighted kappa with linear agreement weights (1, 0.67, 0.33, 0) = 0.57."""
    a, b = _pairs(XERO, XERO_CATS)
    assert stats.cohen_kappa(a, b, XERO_CATS) == pytest.approx(0.4728, abs=5e-4)
    assert stats.cohen_kappa(a, b, XERO_CATS, weights="linear") == pytest.approx(0.57, abs=5e-3)


def test_weighted_kappa_matches_sklearn():
    """Independent implementation: scikit-learn cohen_kappa_score (linear and quadratic weights)."""
    metrics = pytest.importorskip("sklearn.metrics")
    a, b = _pairs(XERO, XERO_CATS)
    for w in (None, "linear", "quadratic"):
        assert stats.cohen_kappa(a, b, XERO_CATS, weights=w) == pytest.approx(
            metrics.cohen_kappa_score(a, b, labels=XERO_CATS, weights=w), abs=1e-12)


def test_three_level_ordinal_weighting_uses_option_order():
    """Weighted kappa depends on the option order (ordinal); unweighted kappa does not."""
    cats = ["none", "slight", "clear"]
    a = ["none", "none", "slight", "clear", "clear", "slight", "none", "clear"]
    b = ["none", "slight", "slight", "clear", "slight", "none", "none", "none"]
    shuffled = ["slight", "none", "clear"]
    assert stats.cohen_kappa(a, b, cats) == pytest.approx(stats.cohen_kappa(a, b, shuffled))
    assert stats.cohen_kappa(a, b, cats, "linear") != pytest.approx(stats.cohen_kappa(a, b, shuffled, "linear"))


def test_kappa_undefined_without_variance_and_perfect_agreement():
    assert stats.cohen_kappa(["no"] * 5, ["no"] * 5, ["yes", "no"]) is None   # p_e = 1
    assert stats.percent_agreement(["no"] * 5, ["no"] * 5) == 1.0
    assert stats.cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"], ["yes", "no"]) == pytest.approx(1.0)
    assert stats.cohen_kappa([], [], ["yes", "no"]) is None
    with pytest.raises(ValueError, match="outside"):
        stats.cohen_kappa(["maybe"], ["yes"], ["yes", "no"])


def test_bootstrap_ci_is_seeded_and_brackets_kappa():
    a, b = _pairs(XERO, XERO_CATS)
    k = stats.cohen_kappa(a, b, XERO_CATS, "linear")
    ci1 = stats.kappa_bootstrap_ci(a, b, XERO_CATS, "linear", 500, 0.95, seed="s1")
    ci2 = stats.kappa_bootstrap_ci(a, b, XERO_CATS, "linear", 500, 0.95, seed="s1")
    assert ci1 == ci2 and ci1[0] < k < ci1[1]


def test_landis_koch_bands():
    """Landis and Koch (1977): 0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1 almost perfect."""
    bands = [{"min": -1.0, "label": "poor"}, {"min": 0.0, "label": "slight"}, {"min": 0.21, "label": "fair"},
             {"min": 0.41, "label": "moderate"}, {"min": 0.61, "label": "substantial"},
             {"min": 0.81, "label": "almost perfect"}]
    assert stats.band_label(0.61, bands) == "substantial"
    assert stats.band_label(0.60, bands) == "moderate"
    assert stats.band_label(-0.1, bands) == "poor"
    assert stats.band_label(None, bands) is None


# --------------------------------------------------------------------------- ICC
SHROUT_FLEISS = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]


def test_icc_shrout_fleiss_1979_table_4():
    """Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in assessing rater reliability.
    Psychological Bulletin, 86(2), 420-428. Table 2 data (6 targets x 4 judges), Table 4 results:
    ICC(1,1)=.17, ICC(2,1)=.29, ICC(3,1)=.71, ICC(1,4)=.44, ICC(2,4)=.62, ICC(3,4)=.91."""
    r = stats.icc_all(SHROUT_FLEISS)
    expected = {"ICC(1,1)": 0.17, "ICC(2,1)": 0.29, "ICC(3,1)": 0.71, "ICC(1,k)": 0.44, "ICC(2,k)": 0.62,
                "ICC(3,k)": 0.91}
    for form, value in expected.items():
        assert r[form] == pytest.approx(value, abs=0.006), form
    assert stats.icc(SHROUT_FLEISS, "ICC(2,k)") == r["ICC(2,k)"]


def test_icc_rejects_incomplete_or_tiny_matrices():
    with pytest.raises(ValueError, match="complete"):
        stats.icc_all([[1, 2], [3, float("nan")]])
    with pytest.raises(ValueError, match="at least"):
        stats.icc_all([[1, 2, 3]])
    with pytest.raises(ValueError, match="form"):
        stats.icc(SHROUT_FLEISS, "ICC(4,1)")


# --------------------------------------------------------------------------- paired non-inferiority t-test
SLEEP_1 = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]
SLEEP_2 = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]


def test_paired_t_reproduces_student_1908_sleep_data():
    """Student (1908) / Cushny and Peebles sleep data (R `datasets::sleep`). R: t.test(extra ~ group, paired=TRUE)
    gives t = -4.0621, df = 9, p = 0.002833 (two-sided), 95% CI of the difference -2.4599 to -0.7001.
    With margin 0 and alpha = 0.025 the one-sided p is half the two-sided p and the (1 - 2*alpha) CI is the 95% CI."""
    r = stats.noninferiority_paired_t(SLEEP_2, SLEEP_1, margin=0.0, alpha=0.025)
    assert r.t == pytest.approx(4.0621, abs=1e-4) and r.df == 9
    assert r.p == pytest.approx(0.002833 / 2, abs=1e-6)
    assert (r.ci_low, r.ci_high) == (pytest.approx(0.7001, abs=1e-4), pytest.approx(2.4599, abs=1e-4))
    assert r.mean_diff == pytest.approx(1.58) and r.ci_level == pytest.approx(0.95)
    assert r.verdict == "non_inferior"


def test_noninferiority_margin_equals_shifted_scipy_test():
    """Lakens (2017): testing against -Delta is the ordinary one-sided paired test of (new + Delta) vs ref."""
    from scipy.stats import ttest_rel

    rng = np.random.default_rng(7)
    ref = rng.normal(3.6, 0.5, 15)
    new = ref + rng.normal(-0.2, 0.4, 15)
    r = stats.noninferiority_paired_t(new, ref, margin=0.5, alpha=0.05)
    sc = ttest_rel(new + 0.5, ref, alternative="greater")
    assert r.t == pytest.approx(sc.statistic) and r.p == pytest.approx(sc.pvalue)
    assert (r.ci_low > -0.5) == (r.p < 0.05)


def test_non_significant_result_is_inconclusive_not_inferior():
    """§3.6.2: with 15 briefs a non-significant result is reported as inconclusive."""
    ref = [4.0, 3.5, 4.2, 3.9, 4.1, 3.8, 4.4, 3.6, 4.0, 3.7, 4.3, 3.9, 4.1, 3.8, 4.0]
    new = [x - 0.6 + (0.4 if i % 2 else -0.4) for i, x in enumerate(ref)]
    r = stats.noninferiority_paired_t(new, ref, margin=0.5, alpha=0.05)
    assert r.p >= 0.05 and r.verdict == "inconclusive"


def test_noninferiority_degenerate_inputs():
    r = stats.noninferiority_paired_t([4, 4, 4], [4, 4, 4], margin=0.5, alpha=0.05)
    assert r.t == math.inf and r.verdict == "non_inferior"
    with pytest.raises(ValueError):
        stats.noninferiority_paired_t([1], [1], 0.5, 0.05)
    with pytest.raises(ValueError):
        stats.noninferiority_paired_t([1, 2], [1, 2], 0.5, 0.7)


def test_median_and_mean():
    assert stats.median([300, 1200, 900]) == 900
    assert stats.median([1, 2, 3, 4]) == 2.5
    assert stats.median([]) is None
    assert stats.mean([1, 2, None]) == 1.5
