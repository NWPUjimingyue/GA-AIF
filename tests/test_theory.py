"""Numerical checks of Lemmas 1 and 3 and Theorems 1 to 3."""
import itertools

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from method import theory as TH
from method.assessor import Filter, NS


class _StubEmission:
    """Emission with a fixed linear log-likelihood map, to test the recursion itself."""

    def __init__(self, W):
        self.W = W

    def loglik_main(self, X, blocks=None):
        return X @ self.W

    def loglik_probe(self, X, pi):
        return np.zeros((X.shape[0], NS))


def _toy_filter(rng, ns=NS):
    A = rng.dirichlet(np.ones(ns), size=ns)
    W = rng.normal(scale=0.3, size=(24, ns))
    ident = lambda X: X
    return Filter(_StubEmission(W), A, ident, ident, Te=1.0), A, W


def test_lemma1_forward_recursion_is_exact_bayes():
    """With T = 1 the belief equals the exact posterior over all state paths (Lemma 1),
    and the summed free energy equals the negative log evidence."""
    rng = np.random.default_rng(0)
    f, A, W = _toy_filter(rng)
    K = 3
    E = np.abs(rng.normal(size=(1, K, 26))) + 0.1
    Q, F = f.run(E, use_probe=False)
    # brute force over the 31^3 paths, using the same transformed and standardised evidence
    from method.assessor import transform, MAIN
    LL = transform(E)[0][:, MAIN] @ W                                   # (K, NS)
    p1 = np.log(f.q0 @ A)                                               # prior of the first state
    logA = np.log(A)
    paths = np.array(list(itertools.product(range(NS), repeat=K)))
    lj = p1[paths[:, 0]] + LL[0, paths[:, 0]]
    for k in range(1, K):
        lj = lj + logA[paths[:, k - 1], paths[:, k]] + LL[k, paths[:, k]]
    post_last = np.exp(np.array([logsumexp(lj[paths[:, -1] == s]) for s in range(NS)]) - logsumexp(lj))
    assert np.allclose(Q[0, -1], post_last, atol=1e-10)
    assert np.isclose(F[0].sum(), -logsumexp(lj), atol=1e-8)


def test_lemma1_beliefs_are_distributions():
    rng = np.random.default_rng(1)
    f, _, _ = _toy_filter(rng)
    Q, _ = f.run(np.abs(rng.normal(size=(4, 20, 26))) + 0.1, use_probe=False)
    assert np.all(Q >= 0) and np.allclose(Q.sum(-1), 1.0)


def test_theorem1_passive_ceiling_two_gaussians():
    """Bayes accuracy between N(0,1) and N(mu,1) equals (1 + TV) / 2 and stays below 1 - H_b^{-1}(log 2 - JS)."""
    from figures.fig_gan import ceiling
    x = np.linspace(-15, 20, 200001); dx = x[1] - x[0]
    for mu in (0.1, 0.5, 1.0, 2.0, 4.0):
        p, q = norm.pdf(x), norm.pdf(x, mu)
        acc = norm.cdf(mu / 2)
        tv = 0.5 * np.abs(p - q).sum() * dx
        m = 0.5 * (p + q)
        js = 0.5 * (np.sum(p * np.log((p + 1e-300) / m)) + np.sum(q * np.log((q + 1e-300) / m))) * dx
        assert np.isclose(acc, 0.5 * (1 + tv), atol=1e-6)
        assert acc <= ceiling(js) + 1e-9
        assert ceiling(js) <= 0.5 * (1 + np.sqrt(2 * js)) + 1e-9      # tighter than the Pinsker form


def test_theorem1_ceiling_attained_by_binary_symmetric_record():
    """For a binary symmetric observation with crossover eps the bound equals the Bayes accuracy 1 - eps."""
    from figures.fig_gan import ceiling
    for eps in (0.01, 0.1, 0.3, 0.45):
        hb = -eps * np.log(eps) - (1 - eps) * np.log(1 - eps)
        assert np.isclose(ceiling(np.log(2) - hb), 1 - eps, atol=1e-9)


def test_theorem2_residual_factors_small_delay():
    """|chi_p(x)| ~ x^3 / 6 and |chi_v(x)| ~ x^2 / 2: a delay-compensating spoofer hides slow probes."""
    for x in (1e-3, 1e-2, 3e-2):
        assert np.isclose(abs(TH.chi_p(x)), x ** 3 / 6, rtol=0.05)
        assert np.isclose(abs(TH.chi_v(x)), x ** 2 / 2, rtol=0.05)


def test_theorem2_separation_grows_with_energy():
    """D_B is proportional to the probe energy."""
    assert np.isclose(TH.DB(6.25, 0.3, amp=2.0), 4 * TH.DB(6.25, 0.3, amp=1.0))
    assert np.isclose(TH.DB(6.25, 0.3, N=80), 2 * TH.DB(6.25, 0.3, N=40))


def test_theorem3_eigenvalue_bounded_by_spectrum_and_attained_by_tone():
    """lambda_max(Q) <= Phi(omega_opt) for every N, and a tone at omega_opt approaches it as N grows."""
    grid = np.linspace(0.01, TH.OMEGA_N, 20000)
    for tau in (0.1, 0.3, 0.5):
        phimax = TH.gain(grid, tau).max(); wopt = TH.omega_star(tau, grid)
        ratios = []
        for N in (20, 80, 320):
            Q = TH.section_Q(tau, N)
            lam = np.linalg.eigvalsh(Q)[-1]
            assert lam <= phimax * (1 + 1e-6)
            t = 0.1 * np.arange(N); tone = np.cos(wopt * t); tone /= np.linalg.norm(tone)
            ratios.append(tone @ Q @ tone / lam)
        assert ratios[0] < ratios[-1] and ratios[-1] > 0.97


def test_theorem3_tone_efficiency_on_probe_length():
    """Over the 50 frames of the navigation probe, the sine at omega_opt keeps most of the best separation."""
    eff = [TH.tone_efficiency(t) for t in (0.1, 0.2, 0.3, 0.4, 0.5)]
    assert min(eff) > 0.85 and max(eff) < 1.0 and all(a > b for a, b in zip(eff, eff[1:]))


def test_theorem3_robust_tone():
    """The robust tone for delays in [0.1, 0.5] s is 6.25 rad/s and keeps 90% of the optimum."""
    taus = np.linspace(0.1, 0.5, 81)
    w = TH.omega_robust(taus)
    assert abs(w - 6.25) < 0.02
    assert min(TH.gain(6.25, t) / TH.gain(TH.GRID, t).max() for t in taus) > 0.9


def test_theorem3_optimal_frequency_falls_with_delay():
    """The optimal probe frequency decreases as the delay of the spoofer grows."""
    w = [TH.omega_star(t) for t in (0.1, 0.2, 0.3, 0.4, 0.5)]
    assert all(a > b for a, b in zip(w, w[1:]))


def _bhattacharyya_shift(logpdf, delta, grid):
    """Bhattacharyya distance between a one-dimensional law and its shift by delta (numerical quadrature)."""
    p = np.exp(logpdf(grid)); q = np.exp(logpdf(grid - delta))
    return -np.log(np.trapezoid(np.sqrt(p * q), grid))


def test_lemma3_student_t_fisher_information_exceeds_inverse_variance():
    """Student t noise of unit variance has Fisher information (nu+1)/(nu+3) * nu/(nu-2) >= 1, tending to 1."""
    info = [(nu + 1) / (nu + 3) * nu / (nu - 2) for nu in (3, 5, 10, 100, 1e4)]
    assert all(i > 1.0 for i in info[:-1]) and abs(info[-1] - 1.0) < 1e-3
    assert np.all(np.diff(info) < 0)


def test_lemma3_heavy_tails_raise_the_separation_of_a_small_shift():
    """Second-order Bhattacharyya distance: D_B = I delta^2 / 8, with I >= 1/sigma^2 and equality for the Gaussian."""
    from scipy.stats import t as student
    grid = np.linspace(-80, 80, 400001); d = 0.05
    g = _bhattacharyya_shift(norm.logpdf, d, grid)
    assert abs(g - d ** 2 / 8) < 1e-6
    for nu in (3, 5, 10):
        s = np.sqrt((nu - 2) / nu)                      # scale of unit variance
        db = _bhattacharyya_shift(lambda x: student.logpdf(x / s, nu) - np.log(s), d, grid)
        info = (nu + 1) / (nu + 3) * nu / (nu - 2)
        assert db > g
        assert abs(db - info * d ** 2 / 8) < 0.02 * info * d ** 2 / 8
