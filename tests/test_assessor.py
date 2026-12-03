"""Checks of the generative model, the scaled likelihood and expected free energy probing."""
import numpy as np
import pytest

from method.assessor import (HybridEmission, EFEPolicy, MECH, NS, STATE_CLS, STATE_DOM, STATE_GRADE, state_of,
                             entropy)
from sim.core import NCLS, DOMAIN_OF


def test_state_space():
    """31 states: nominal plus ten mechanisms times three grades; maps are consistent."""
    assert NS == 31 and MECH.shape == (NS, NCLS)
    assert np.allclose(MECH.sum(1), 1)
    for c in range(1, NCLS):
        for g in range(3):
            s = state_of(c, g)
            assert STATE_CLS[s] == c and STATE_GRADE[s] == g and STATE_DOM[s] == DOMAIN_OF[c]
    assert STATE_CLS[0] == 0 and STATE_DOM[0] == 0


class _StubGen:
    def __init__(self, P):
        self.P = P

    def classify(self, X):
        return self.P


class _StubProbe:
    probe = {}

    def loglik_probe(self, X, pi):
        return np.zeros((X.shape[0], NS))


def test_scaled_likelihood_eq10():
    """psi_M = C(s | e) / p(s): with a uniform training prior the log-likelihood is log C + log NS."""
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(NS), size=5)
    em = HybridEmission(_StubGen(P), np.full(NS, 1.0 / NS), _StubProbe(), floor=0.0)
    assert np.allclose(em.loglik_main(np.zeros((5, 24))), np.log(P) + np.log(NS))


@pytest.fixture(scope="module")
def assessor():
    from experiments.common import load_pickle
    return load_pickle("assessor_scarce_iid+rt.pkl")


def test_theorem4_information_gain_below_entropy(assessor):
    """The expected information gain of a probe never exceeds the entropy of the mechanism belief."""
    pol = EFEPolicy(assessor["filt"], seed=0, nmc=64)
    rng = np.random.default_rng(3)
    q = rng.dirichlet(np.full(NS, 0.3), size=40)
    for pi in (1, 2):
        ig = pol.expected_ig(q, pi)
        assert np.all(ig <= entropy(q @ MECH) + 1e-9)
        assert np.all(ig >= -1e-9)


def test_theorem4_no_probe_without_doubt(assessor):
    """A confident belief (entropy below the probe cost) never triggers a probe."""
    pol = EFEPolicy(assessor["filt"], cost=(0.0, 0.5, 0.5), seed=0)
    pol.reset(3)
    e = np.zeros((3, 26)); e[:, 22] = np.log(12.0)          # an obstacle 12 m ahead: both probes admissible
    pol.f.lq = np.log(np.full((3, NS), 1e-6)); pol.f.lq[:, 0] = 0.0
    pol.f.lq -= np.log(np.exp(pol.f.lq).sum(1, keepdims=True))
    pol.f.step = lambda e_k, pi_k: np.exp(pol.f.lq)          # keep the confident belief
    cmd = pol(0, e, np.zeros(3, int), np.ones(3, bool))
    assert np.all(cmd["type"] == 0)
