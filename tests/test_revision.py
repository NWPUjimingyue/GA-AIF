"""Tests of stage 2: probe outcome model, split belief reasoning and the probe theory (Lemma 3, Theorems 1 and 2)."""
import numpy as np

from method.assessor import ProbeOutcome, NS, STATE_CLS
from experiments import s35_probe_theory as T


def test_binary_entropy_bound_of_theorem3():
    """H_b(x) <= 2 log 2 sqrt(x (1 - x)) on (0, 1), with equality at 1/2."""
    x = np.linspace(1e-6, 1 - 1e-6, 20001)
    hb = -(x * np.log(x) + (1 - x) * np.log(1 - x))
    assert np.all(hb <= 2 * np.log(2) * np.sqrt(x * (1 - x)) + 1e-12)
    assert abs(-np.log(0.5) - 2 * np.log(2) * 0.5) < 1e-12


def test_information_gain_lower_bound_two_gaussians():
    """Mutual information of a binary mechanism and one Gaussian outcome exceeds the bound of Eq. (32)."""
    z = np.linspace(-20, 20, 40001)
    for lam in (0.1, 0.3, 0.5, 0.8):
        for d in (0.5, 1.5, 3.0):
            f1 = np.exp(-0.5 * (z - d) ** 2) / np.sqrt(2 * np.pi); f2 = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
            f = lam * f1 + (1 - lam) * f2; post = lam * f1 / f
            hb = lambda p: -(p * np.log(p + 1e-300) + (1 - p) * np.log(1 - p + 1e-300))
            mi = hb(lam) - np.trapezoid(f * hb(post), z)
            bc = np.trapezoid(np.sqrt(f1 * f2), z)
            assert mi >= hb(lam) - 2 * np.log(2) * np.sqrt(lam * (1 - lam)) * bc - 1e-9


def test_closed_form_matches_finite_record():
    """Lemma 3: the closed form agrees with the exact separation of a long sine record."""
    mats = T.filter_model(); F, H, K, Q = mats
    n = int(T.DUR / T.DT); Nf = int((T.DUR + T.TAIL) / T.T)
    Sig_inv = np.linalg.inv(T.noise_cov(Nf, F, H, K, Q))
    t = np.arange(n) * T.DT; w = T.AMP * np.sin(T.OMEGA * t)
    exact = T.separation(w, np.zeros(n), 0.5, "extrap", mats, Sig_inv, Nf)
    closed = (w[9::10] ** 2).sum() / 8 * T.closed_form(T.OMEGA, 0.5, F, H, K, Q)
    assert abs(exact - closed) / closed < 0.05


def test_deterministic_probe_against_anticipating_spoofer():
    """Theorem 1(i): the residual of a sine vanishes after the first tau seconds."""
    n = 500; t = np.arange(n) * T.DT; w = T.AMP * np.sin(T.OMEGA * t)
    r = T.residual(w, np.zeros(n), 0.3, "predict")
    assert np.abs(r[int(0.3 / T.DT) + 1:]).max() < 1e-12
    assert np.abs(r[:int(0.3 / T.DT)]).max() > 0


def test_random_probe_residual_shrinks_with_delay():
    """Lemma S2: the residual of a bounded probe against the anticipating spoofer decays with the delay."""
    rng = np.random.default_rng(0); n = 500
    w = np.repeat(rng.normal(size=n // 10 + 1), 10)[:n]; info = np.repeat(np.arange(n // 10 + 1) * 0.1, 10)[:n]
    e = [np.abs(T.residual(w, info, tau, "predict")).max() for tau in (0.05, 0.1, 0.2, 0.4)]
    assert e[0] < e[1] < e[2] < e[3]


def test_probe_outcome_ties_and_single_outcome():
    """Outcome laws: camera mechanisms share the nominal navigation law; one outcome per probe window."""
    rng = np.random.default_rng(1)
    N, K = 60, 120
    Xp = rng.normal(size=(N, K, 2)); S = np.zeros((N, K), int); PI = np.zeros((N, K), int)
    sp = np.where(STATE_CLS == 6)[0][0]
    for i in range(N):
        PI[i, 20:97] = 1
        if i % 2:
            S[i, :] = sp; Xp[i, 20:97, 0] += 3.0
    o = ProbeOutcome(min_win=3).fit(Xp, S, PI)
    assert len(o.windows(Xp, S, PI)) == N
    ll = o.loglik(np.array([5.5]), 1)
    assert ll.shape == (1, NS) and ll[0, sp] > ll[0, 0]
    vis = np.where(STATE_CLS == 9)[0][0]
    assert np.allclose(ll[0, vis], ll[0, 0])
