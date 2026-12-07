"""The analysis' fits and decision rules on synthetic data with a known answer."""

import numpy as np
from scipy import stats

from lmi import analyze


def test_probit_recovers_intercept_and_slope():
    delta = np.linspace(-1, 1, 9)
    a, b, n = stats.norm.ppf(0.55), 0.8, np.full(9, 10**7)
    k = np.round(n * stats.norm.cdf(a + b * delta))
    fa, fb = analyze._probit(np.c_[np.ones(9), delta], k, n)
    assert abs(fa - a) < 1e-3 and abs(fb - b) < 1e-3
    assert abs(100 * (stats.norm.cdf(fa) - 0.5) - 5.0) < 0.05  # 5 points at zero salience difference


def test_salience_only_gives_zero_signal():
    """Answering 'earlier = stronger' makes accuracy follow Delta through 50%: slope > 0, intercept 0."""
    delta = np.linspace(-1, 1, 9)
    n = np.full(9, 10**7)
    a, b = analyze._probit(np.c_[np.ones(9), delta], np.round(n * stats.norm.cdf(delta)), n)
    assert abs(a) < 1e-3 and abs(b - 1) < 1e-3


def test_verdicts_and_holm():
    assert analyze._verdict(4.0, 1.0, 1e-4) == "CLAIM"
    assert analyze._verdict(-4.0, 1.0, 1e-4) == "CLAIM (reversed)"
    assert analyze._verdict(0.5, 1.0, 0.6).startswith("null")  # 90% CI -1.1..2.1 inside +-3
    assert analyze._verdict(2.0, 1.0, 0.05) == "inconclusive"  # 90% CI reaches 3.6
    assert analyze._verdict(2.0, 0.5, 1e-4) == "null (TOST), p<.05 but below SESOI"
    assert np.allclose(analyze._holm([0.01, 0.04]), [0.02, 0.04])
    assert np.allclose(analyze._holm([0.04, 0.03]), [0.06, 0.06])
