"""Tests of stage 4: generalized likelihood ratio (Lemma 3), validation operating point, Holm correction."""
import numpy as np

from method.matched import MatchedStat, COMP_STEPS3, ANT_STEPS3
from experiments.s43_round3_numbers import thr_val, with_thr, recall, holm, balanced_threshold


def test_glr_bounds_of_lemma():
    """Monte Carlo of Eqs. (glrfa) and (glrmiss) for Gaussian templates of different strength."""
    rng = np.random.default_rng(0)
    n, C = 60, 22
    M = rng.normal(size=(C, n)) * np.linspace(0.05, 1.2, C)[:, None]       # templates with weak and strong responses
    half = 0.5 * (M * M).sum(1)
    eta = rng.normal(size=(20000, n))
    zd = (eta @ M.T - half).max(1)
    for t in (1.0, 3.0, 6.0):
        assert (zd > t).mean() <= 0.5 * C * np.exp(-t) + 0.01
    m0 = M[-1]; D0 = (m0 @ m0) / 8.0
    zs = ((eta + m0) @ M.T - half).max(1)
    t = (12 - 8 * np.sqrt(2)) * D0
    assert (zs <= t).mean() <= 0.5 * np.exp(-(4 * D0 - t) ** 2 / (16 * D0)) + 0.01


def test_candidate_set_of_stage_4():
    assert COMP_STEPS3[0] == 2 and ANT_STEPS3[0] == 2
    assert len(COMP_STEPS3) + len(ANT_STEPS3) == 22


def test_glr_attribute_is_maximum():
    rng = np.random.default_rng(1)
    N, C = 50, 4
    ms = MatchedStat(N, np.zeros((1, 2, 2)), np.eye(2), W=10, C=C)
    for k in range(12):
        dl = rng.normal(size=(C, N, 2, 2)) * 0.3
        y = rng.normal(size=(N, 2, 2))
        z = ms.step(y[..., 0], y[..., 1], np.ones((N, 2)), np.ones((N, 2)), dl, np.ones(N, bool))
    S = ms.L.sum(2)
    assert np.allclose(ms.glr, S.max(0)) and np.all(ms.arg == S.argmax(0))
    assert np.all(z <= ms.glr + 1e-9)                       # the log mean of exponentials never exceeds the maximum


def _rows(shares, c):
    return [dict(i=i, c=c, c_hat=6 if s > 0.5 else 4, cm=np.r_[np.zeros(4), 1 - s, 0.0, s, np.zeros(4)])
            for i, s in enumerate(shares)]


def test_validation_threshold_reaches_target_on_validation_set():
    rng = np.random.default_rng(2)
    val = _rows(rng.uniform(0.2, 0.8, 50), 4) + _rows(rng.uniform(0.5, 1.0, 50), 6)
    th = thr_val(val, 0.96)
    assert recall(with_thr(val, th), 4) >= 0.96 - 1e-9
    assert th <= 1.0 + 1e-9


def test_holm_is_monotone_and_conservative():
    p = {"a": 0.01, "b": 0.02, "c": 0.04}
    adj = holm(p)
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["b"], 0.04) and np.isclose(adj["c"], 0.04)
    assert all(adj[k] >= p[k] for k in p)


def test_balanced_threshold_separates():
    th = balanced_threshold([3.0, 4.0, 5.0], [0.0, 0.5, 1.0])
    assert 1.0 <= th < 3.0
