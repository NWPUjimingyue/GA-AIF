"""Tests of stage 3: matched probe outcome, operating points and paired permutation test."""
import numpy as np

from method.matched import MatchedStat, fit_var, steady_gains, COMP_STEPS, ANT_STEPS
from experiments.s41_round2_numbers import operating_point, recall, perm_test


def test_steady_gains_converge():
    F, Kp, Kv = steady_gains()
    assert np.all(np.isfinite(Kp)) and np.all(np.isfinite(Kv))
    assert 0 < Kp[0] < 1 and 0 < Kv[1] < 1


def test_var_whitens_white_noise():
    rng = np.random.default_rng(0)
    Y = [rng.normal(size=(400, 2)) for _ in range(40)]
    A, S = fit_var(Y, p=3)
    assert np.abs(A).max() < 0.05
    assert np.allclose(S, np.eye(2), atol=0.05)


def test_llr_means_have_opposite_signs():
    """Without whitening (A = 0) and with known templates, the window log-likelihood ratio has mean +d^2/2 under the
    template and -4 D_theta without it (Section IV)."""
    rng = np.random.default_rng(1)
    N, K = 400, 80
    A = np.zeros((1, 2, 2)); Sig = np.eye(2)
    C = len(COMP_STEPS) + len(ANT_STEPS)
    zs, zd = [], []
    for spoof in (True, False):
        ms = MatchedStat(N, A, Sig, W=60)
        ms.F = np.zeros((3, 3)); ms.Kp = np.zeros(3); ms.Kv = np.zeros(3)      # identity sensitivity
        for k in range(K):
            dl = np.zeros((C, N, 2, 2)); dl[0, :, :, 0] = 0.3 * np.sin(0.5 * k)
            y = rng.normal(size=(N, 2, 2)) + (dl[0] if spoof else 0.0)
            z = ms.step(y[..., 0], y[..., 1], np.ones((N, 2)), np.ones((N, 2)), dl, np.ones(N, bool))
        (zs if spoof else zd).append(z)
    assert np.mean(zs) > 0 > np.mean(zd)


def test_operating_point_reaches_target():
    rows = []
    for i in range(50):
        rows.append(dict(i=i, c=4, c_hat=4 if i < 45 else 6, cm=np.r_[np.zeros(4), 0.6 - i / 200, 0.0, 0.4 + i / 200,
                                                                         np.zeros(4)]))
    for i in range(50, 100):
        rows.append(dict(i=i, c=6, c_hat=4, cm=np.r_[np.zeros(4), 0.55, 0.0, 0.45, np.zeros(4)]))
    new = operating_point(rows, 0.96)
    assert recall(new, 4) >= 0.96 - 1e-9
    assert recall(new, 6) >= recall(rows, 6)


def test_permutation_test():
    a = [{i: 1.0 for i in range(40)}] * 3
    b = [{i: float(i % 2) for i in range(40)}] * 3
    p, ma, mb = perm_test(a, b, n=2000)
    assert p < 0.01 and ma == 1.0 and mb == 0.5
    p2, _, _ = perm_test(a, a, n=200)
    assert p2 == 1.0
