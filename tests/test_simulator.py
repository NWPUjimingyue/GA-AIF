"""Checks of the closed-loop simulator (short episodes)."""
import numpy as np
import pytest

from sim import core as C
from experiments.common import load_assets, build_specs, ScriptedProbes


@pytest.fixture(scope="module")
def setup():
    P, O, patch = load_assets(band=0.4)
    sp = build_specs(3, {c: 1 for c in range(C.NCLS)}, missions=(1,), patch=patch)
    for c in range(1, C.NCLS):                     # start every threat early so that it acts in a short episode
        sp["t_on"][sp["cls"] == c] = 2.0; sp["t_off"][sp["cls"] == c] = 30.0
    return P, O, sp


class _NeverProbe:
    def __call__(self, k, e_k, pr_k, idle):
        n = e_k.shape[0]
        return dict(type=np.zeros(n, int), omega=np.zeros(n), amp=np.zeros(n), dur=np.zeros(n))


def test_evidence_and_labels(setup):
    P, O, sp = setup
    o = C.simulate(sp, P, O, rng_seed=1, T=8.0)
    assert o["E"].shape == (C.NCLS, 80, C.NCH) and np.isfinite(o["E"]).all()
    assert np.all(o["labels"][sp["cls"] == 0] == 0)
    for i, c in enumerate(sp["cls"]):
        assert set(np.unique(o["labels"][i])) <= {0, c}


def test_paired_noise(setup):
    """Every random number is drawn whatever the policy does: a policy that never probes
    reproduces the passive run exactly, and a probing run agrees until its first probe."""
    P, O, sp = setup
    o0 = C.simulate(sp, P, O, rng_seed=1, T=8.0)
    o1 = C.simulate(sp, P, O, policy=_NeverProbe(), rng_seed=1, T=8.0)
    assert np.array_equal(o0["E"], o1["E"])
    o2 = C.simulate(sp, P, O, policy=ScriptedProbes(5, p_nav=0.5, p_view=0.5), rng_seed=1, T=8.0)
    for i in range(sp["N"]):
        k = np.argmax(o2["probe"][i] > 0) if (o2["probe"][i] > 0).any() else o2["probe"].shape[1]
        assert np.array_equal(o0["E"][i, :k], o2["E"][i, :k])


def test_model_mismatch_context_restores_the_nominal_simulator():
    """sim.core.shifted applies a mismatch only inside its block and leaves SHIFT empty afterwards."""
    from sim import core as C
    assert C.SHIFT == {}
    with C.shifted(noise=2.0, turb=0.5):
        assert C.SHIFT == {"noise": 2.0, "turb": 0.5}
    assert C.SHIFT == {}


def test_recalibration_leaves_nominal_levels_and_rescales_stronger_noise():
    """Step 31: channels at their nominal level are untouched, channels with twice the level are halved."""
    from experiments.s31_recalibration import factors, recal, CH, K0
    rng = np.random.default_rng(0)
    N, K = 6, 200
    E = np.abs(rng.normal(1.0, 0.1, (N, K, 26)))
    ref = {0: np.mean(np.abs(E[:, :K0, CH]), axis=(0, 1))}
    mis = np.zeros(N, int)
    assert np.all(factors(E[:, :K0], mis, ref) == 1.0)
    E2 = E.copy(); E2[..., CH] *= 2.0
    c = factors(E2[:, :K0], mis, ref)
    assert np.allclose(c, 0.5, atol=0.05)
    X = recal(E2, mis, ref)
    assert np.allclose(X[:, :K0], E2[:, :K0])                    # causal: the calibration window is not changed
    assert np.allclose(np.mean(X[:, K0:, CH]), np.mean(E[:, K0:, CH]), rtol=0.05)
