"""Theorems 1 and 2 and Lemma 4: the cancelling spoofer, the attribution error of a probe and the generalized
likelihood ratio for a spoofer outside the candidate set."""
import numpy as np
from scipy.stats import norm

from experiments import s35_probe_theory as T


def bayes_error(D, lam):
    """Smallest error between N(m, S) and N(0, S) with prior masses lam and 1 - lam, D = m' S^-1 m / 8."""
    d = np.sqrt(8 * D); t = np.log((1 - lam) / lam) / d
    return lam * norm.cdf(t - d / 2) + (1 - lam) * norm.sf(t + d / 2)


def test_two_sided_bound():
    for lam in (0.1, 0.3, 0.5):
        for D in (0.01, 0.2, 1.0, 4.0):
            pe = bayes_error(D, lam)
            lo = 0.5 * (1 - np.sqrt(1 - 4 * lam * (1 - lam) * np.exp(-2 * D)))
            up = np.sqrt(lam * (1 - lam)) * np.exp(-D)
            assert lo - 1e-12 <= pe <= up + 1e-12


def test_gaussian_average_is_determinant():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6)); M = A @ A.T / 6; s2 = 0.7
    X = rng.normal(size=(400000, 6)) * np.sqrt(s2)
    mc = np.exp(-np.einsum("ri,ij,rj->r", X, M, X) / 8).mean()
    assert abs(mc - np.linalg.det(np.eye(6) + s2 * M / 4) ** -0.5) < 3e-3


def test_determinant_product_inequality():
    """det(I + s Z'Z) >= prod_j (1 + s d_j^2), d_j the distance of column j from the span of the later columns."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        Z = rng.normal(size=(8, 5)) * rng.uniform(0.1, 2.0, size=5); s = rng.uniform(0.1, 3.0)
        prod = 1.0
        for j in range(Z.shape[1]):
            Q = Z[:, j + 1:]
            r = Z[:, j] - Q @ np.linalg.lstsq(Q, Z[:, j], rcond=None)[0] if Q.shape[1] else Z[:, j]
            prod *= 1 + s * r @ r
        assert np.linalg.det(np.eye(5) + s * Z.T @ Z) >= prod * (1 - 1e-10)


def _hold_setup(Tw=1.0, tau=0.2):
    F, H, K, Q = mats = T.filter_model()
    n = int(round(Tw / T.DT)); Nf = int(round((Tw + T.TAIL) / T.T)); hs = int(round(T.HOLD / T.DT))
    Sig = T.noise_cov(Nf, F, H, K, Q); chol = np.linalg.cholesky(Sig)
    nh = n // hs; info = np.repeat(np.arange(nh) * T.HOLD, hs)[:n]
    X, keep = T.optimal_columns(np.ones(n), info, tau, mats, chol, Nf)
    return X, keep, nh


def test_cancelling_spoofer_is_causal_and_below_anticipating():
    """Theorem 1: the surviving column of each hold vanishes once its value is known, and in expectation the
    cancelling spoofer separates less than the anticipating one, whose whitened response is the unmasked column."""
    X, keep, nh = _hold_setup()
    tf = (np.arange(X.shape[0]) * 10 + 9) * T.DT
    for j in range(nh):
        assert np.all(keep[tf >= j * T.HOLD + 0.2 - 1e-9, j] == False)
    full = (X ** 2).sum(); masked = ((X * keep[:, None, :]) ** 2).sum()
    assert 0 < masked < full


def test_product_bound_above_determinant_and_mean_error():
    """Theorem 2(ii): mean error <= determinant bound <= bound by holds at least tau apart."""
    X, keep, nh = _hold_setup(Tw=2.0, tau=0.2)
    C = (X * keep[:, None, :]).reshape(-1, nh); M = C.T @ C; s2 = T.AMP ** 2 / 2
    ev = np.clip(np.linalg.eigvalsh(M), 0, None)
    det_b = 0.5 * np.prod((1 + s2 * ev / 4) ** -0.5)
    E = (C ** 2).sum(0); m = 2
    prod_b = min(0.5 * np.prod((1 + s2 * E[o::m] / 4) ** -0.5) for o in range(m))
    U = np.random.default_rng(2).normal(size=(4000, nh)) * np.sqrt(s2)
    pe = norm.sf(np.sqrt(2 * np.einsum("ri,ij,rj->r", U, M, U) / 8)).mean()
    assert np.all(E > 0)
    assert pe <= det_b <= prod_b < 0.5


def test_mismatched_candidate_mean():
    """Lemma 4: the log-likelihood ratio of a candidate has the mean 4 (D_0 - Delta) under a spoofer with mean m_0."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 6)); S = A @ A.T + np.eye(6); Si = np.linalg.inv(S)
    m0, mt = rng.normal(size=6), rng.normal(size=6)
    D0 = m0 @ Si @ m0 / 8; Dt = mt @ Si @ mt / 8; Dl = (m0 - mt) @ Si @ (m0 - mt) / 8
    y = m0 + rng.multivariate_normal(np.zeros(6), S, size=200000)
    lam = y @ Si @ mt - 0.5 * mt @ Si @ mt
    assert abs(lam.mean() - 4 * (D0 - Dl)) < 0.05 * max(1.0, abs(4 * (D0 - Dl)))
    assert abs(lam.var() - 8 * Dt) < 0.05 * 8 * Dt


def test_product_bound_holds_for_nonlinear_causal_spoofer():
    """Theorem 2(ii): the bound by holds at least tau apart needs no structure of the correction. A spoofer may add
    to the whitened mean of frame k any function of the values it knows by then, here a nonlinear one."""
    tau = 0.2
    X, keep, nh = _hold_setup(Tw=2.0, tau=tau)
    C = X * keep[:, None, :]; s2 = T.AMP ** 2 / 2
    E = (C.reshape(-1, nh) ** 2).sum(0); m = 2
    prod_b = min(0.5 * np.prod((1 + s2 * E[o::m] / 4) ** -0.5) for o in range(m))
    tf = (np.arange(X.shape[0]) * 10 + 9) * T.DT
    known = (tf[:, None] >= np.arange(nh)[None, :] * T.HOLD + tau - 1e-9).astype(float)
    rng = np.random.default_rng(3); U = rng.normal(size=(4000, nh)) * np.sqrt(s2)
    for gain in (0.0, 0.3, 1.0):
        d = rng.normal(size=(X.shape[0], 2))
        Y = np.einsum("kic,rc->rki", C, U)                                   # part the spoofer cannot know yet
        Y = Y + gain * np.tanh(np.einsum("kc,rc->rk", known, U))[:, :, None] * d[None]
        assert 0.5 * np.exp(-(Y ** 2).sum((1, 2)) / 8).mean() <= prod_b
