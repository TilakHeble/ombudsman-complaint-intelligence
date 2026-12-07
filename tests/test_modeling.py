"""Metrics, drift recalibration, themes and vulnerability rules."""
import numpy as np
import pandas as pd

from fos_complaints import modeling as M, themes


def test_top_share_and_metrics():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(0.9, 0.0, 10)
    assert M.top_share(y, p, 0.1) == 1.0
    m = M.metrics(y, p)
    assert 0 < m["roc_auc"] < 1 and abs(m["upheld_rate"] - 0.2) < 1e-12


def test_prior_shift_moves_mean_keeps_ranking():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.9, 500)
    q = M.prior_shift(p, base_train=0.35, base_now=0.20)
    assert q.mean() < p.mean()
    assert (np.argsort(q) == np.argsort(p)).all()
    assert np.allclose(M.prior_shift(p, 0.3, 0.3), p)


def test_recent_rate_uses_only_earlier_months():
    pop = pd.DataFrame({"month": ["2025-01", "2025-02", "2025-03", "2025-04"],
                        "total": [100, 100, 100, 100], "upheld": [10, 20, 30, 90]})
    r = M.recent_rate(pd.Series(["2025-04"]), pop, lag=1, window=3)
    assert abs(r[0] - 0.2) < 1e-12           # Jan-Mar only; April's own rate is not used


def test_platt_recalibrates_to_new_base_rate():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 4000)
    p = np.clip(0.35 + 0.1 * (y - 0.5) + rng.normal(0, 0.05, 4000), 0.01, 0.99)
    f = M.platt(p, y)
    assert abs(f(p).mean() - y.mean()) < 0.01


def test_themes_priority_and_fallback():
    assert themes.themes_of("Mr A says Bank B won't refund money he lost to a scam.")[0].startswith("Scams")
    t = themes.themes_of("Mrs C complains about Lender D.", "She says the loans were unaffordable.")
    assert t[0] == "Irresponsible lending"
    assert themes.themes_of("Mr E is unhappy.", "Nothing specific.") == ["Other"]


def test_vulnerability_flags():
    v = themes.vulnerability_of("After her husband passed away she struggled with anxiety and gambling.")
    assert set(v) == {"bereavement", "mental health", "gambling"}
    assert themes.vulnerability_of("He paid the invoice late.") == []
