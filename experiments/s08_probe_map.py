"""Step 8: separation induced by a navigation probe, closed form versus surrogate (Lemma 3).

For delays tau in {0.1, ..., 0.5} s and probe frequencies from 1 to 14 rad/s,
the Bhattacharyya distance between the navigation statistic under scripted
spoofing and under drift is measured on the surrogate loop (256 records per
cell) and compared with the closed form of Lemma 3 (Fig. 4(a), (b), (d)).

Outputs: results/probe_map.pkl        Runtime: about 10 min
"""
import time

import numpy as np
import jax.numpy as jnp
from scipy.stats import mannwhitneyu

from method import attacker as AT
from method import theory as TH
from experiments.common import save_pickle

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5]
OMEGAS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.25, 8.0, 10.0, 12.0, 14.0]
K0P = AT.PRE + 60; NP = 50          # probe start (frame) and length (frames)
N = 256


def bhatt(a, b):
    """Bhattacharyya distance between two Gaussian fits."""
    m1, m2, v1, v2 = a.mean(), b.mean(), a.var() + 1e-9, b.var() + 1e-9
    return 0.25 * (m1 - m2) ** 2 / (v1 + v2) + 0.5 * np.log((v1 + v2) / (2 * np.sqrt(v1 * v2)))


def auc(pos, neg):
    """Area under the ROC curve from the Mann-Whitney statistic."""
    return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))


def main():
    rng = np.random.default_rng(5)
    AT.calibrate(rng)
    emp = np.zeros((len(TAUS), len(OMEGAS))); aucs = np.zeros_like(emp)
    passive = np.zeros(len(TAUS))
    t0 = time.time()
    for i, tau in enumerate(TAUS):
        for j, w in enumerate(OMEGAS + [None]):
            ang = rng.uniform(0, 2 * np.pi, N)
            probe = np.zeros((N, AT.KTOT, 2))
            if w is not None:
                kk = np.arange(NP)
                s = 2.0 * np.sin(w * kk * AT.DT)
                probe[:, K0P + kk, 0] = s[None] * np.cos(ang)[:, None]; probe[:, K0P + kk, 1] = s[None] * np.sin(ang)[:, None]
            ctx = AT.sample_context(rng, N, probe=probe, exc=0.0)
            ctx["tau"] = jnp.full(N, tau)
            fd, _ = AT.rollout(ctx, False, AT.drift_bias(ctx), jnp.zeros((N, 6)))
            fs, _ = AT.rollout(ctx, True, AT.scripted_bias(ctx), jnp.tile(jnp.asarray(AT.SCRIPTED_CN0), (N, 1)))
            sd = np.asarray(fd[:, K0P + NP - 1, 6]); ss = np.asarray(fs[:, K0P + NP - 1, 6])
            if w is None:
                passive[i] = bhatt(ss, sd)
            else:
                emp[i, j] = bhatt(ss, sd); aucs[i, j] = auc(ss, sd)
        print(f"tau {tau}: emp {np.round(emp[i], 2)}  passive {passive[i]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    theo = np.array([[TH.DB(w, t, amp=2.0, N=50) for w in OMEGAS] for t in TAUS])
    save_pickle(dict(taus=TAUS, omegas=OMEGAS, emp=emp, auc=aucs, theo=theo, passive=passive), "probe_map.pkl")
    for i, t in enumerate(TAUS):
        print(f"tau {t}: empirical argmax w = {OMEGAS[int(np.argmax(emp[i]))]}, theory w* = {TH.omega_star(t):.2f}")


if __name__ == "__main__":
    main()
