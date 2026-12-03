"""Belief reasoning (method/evidential.py): reliability fit, Dempster combination, Lemma 2 and the utilities."""
import numpy as np
from scipy.optimize import minimize

from method import evidential as EV


def test_reliability_is_the_least_squares_solution():
    rng = np.random.default_rng(0)
    K, n = 4, 400
    y = rng.integers(0, K, n)
    P = rng.dirichlet(np.ones(K), n); P[np.arange(n), y] += 1; P /= P.sum(1, keepdims=True)
    P[y == 2] = np.roll(P[y == 2], 1, axis=1)                  # the source misses class 2
    w = EV.balance_weights(y, K)
    b = EV.fit_reliability(P, y, K, w)
    D = np.eye(K)[y]
    obj = lambda bb: (w[:, None] * (1 - bb[None] * (1 - P) - D) ** 2).sum()
    r = minimize(obj, np.full(K, 0.5), bounds=[(0, 1)] * K)
    assert np.allclose(b, r.x, atol=1e-4)
    assert b[2] < b[0]


def test_dempster_with_a_bayesian_prediction_is_the_bayes_update():
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(5), 3); psi = rng.uniform(0.1, 2.0, (3, 5))
    post, K = EV.dempster_bayes(q, psi / psi.max(1, keepdims=True))
    bayes = q * psi / (q * psi).sum(1, keepdims=True)
    assert np.allclose(post, bayes)
    # Lemma 2 (i): -log(1 - K) - log max psi is the negative log evidence
    assert np.allclose(-np.log(1 - K) - np.log(psi.max(1)), -np.log((q * psi).sum(1)))


def test_trusted_belief_respects_the_floor_of_lemma_2():
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = rng.dirichlet(np.ones(6) * 0.3); beta = rng.uniform(0, 1, 6)
        qt = EV.trust(q, beta)
        assert np.all(qt >= (1 - beta) / (1 + (1 - beta).sum()) - 1e-12)
        assert np.isclose(qt.sum(), 1.0)
    assert np.allclose(EV.trust(q, np.ones(6)), q)                 # full reliability leaves the belief unchanged


def test_utilities_of_set_valued_reports():
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0]], bool); y = np.array([0, 1, 0])
    u = EV.utility(sets, y)
    assert np.isclose(u["u65"], (1 + 0.65 + 0) / 3) and np.isclose(u["u80"], (1 + 0.8 + 0) / 3)
    assert np.isclose(u["imprecise"], 1 / 3) and np.isclose(u["committed_err"], 1 / 3)


def test_real_flight_reference_keeps_the_training_budget():
    from experiments.s21_real_flight import reference_flights, NSC, NM
    mech = [0] * 10 + [1] * 20 + [2] * 3 + [3] * 8
    F = [{"mech": m} for m in mech]; va = np.arange(len(F)); mech = np.array(mech)
    ref = reference_flights(F, va, "scarce", 0)
    y = mech[ref]
    assert (y == 0).sum() == 10                                   # every fault-free validation flight
    assert all((y == m).sum() == min(NSC, (mech == m).sum()) for m in range(1, NM))
    assert np.array_equal(reference_flights(F, va, "full", 0), va)
