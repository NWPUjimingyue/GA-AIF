"""Step 39: matched probe statistic of stage 3 (method.matched).

part calib    nominal flights without probes: whitening autoregression of the standardized innovations
              (rev/mf_var.pkl)
part check    scripted probes on drift and reshaped spoofing at fixed delays, both waveforms and both spoofers: the
              outcome of every probe under the old and the matched statistic, and their separations (rev/mf_check.pkl)

usage: python -m experiments.s39_matched calib
       python -m experiments.s39_matched check
"""
import os
import sys

import numpy as np

import config
from sim import core as C
from method.matched import fit_var
from experiments.common import (load_assets, build_specs, run, ScriptedProbes, attacker_checkpoint, load_generator,
                                reshaped_spoofing, save_pickle, load_pickle, NAV, NAV_R)

WAVES = {"s": NAV, "r": NAV_R}


def part_calib():
    P, O, patch = load_assets(band=0.4)
    sp = build_specs(3901, {0: 40}, patch=patch)
    with C.attacking(mode="extrap", log_innov=True, mf=False):
        o = run(sp, P, O, 3901 * 1000, policy=None)
    Y = o["innov"]                                       # (N, K, 2 axes, 2)
    Y = Y[:, 30:]                                        # drop the start of the flight
    seqs = [Y[n, :, a] for n in range(Y.shape[0]) for a in range(2)]
    A, S = fit_var(seqs)
    save_pickle(dict(A=A, S=S), "rev/mf_var.pkl")
    lag0 = np.cov(np.concatenate(seqs).T)
    print("innovation covariance", np.round(lag0, 3), "residual covariance", np.round(S, 3), flush=True)


def windows(o, close=60):
    """(outcome old, outcome matched, class, start frame) of every navigation probe of a scripted run."""
    out = []
    pr = o["probe"]
    for i in range(pr.shape[0]):
        k = 0; K = pr.shape[1]
        while k < K:
            if pr[i, k] == 1 and (k == 0 or pr[i, k - 1] != 1):
                e = k + close - 1
                if e < K:
                    old = o["E"][i, k:e + 1, 24].max()
                    lab = o["labels"][i, k:e + 1]
                    if lab.min() == lab.max():                  # windows that lie entirely inside one interval
                        out.append((old, o["zmf"][i, e], lab[0], k))
            k += 1
    return out


def part_check(taus=(0.1, 0.2, 0.3, 0.5), modes=("extrap", "predict"), eps=1.0, reps=4, name="rev/mf_check.pkl"):
    P, O, patch = load_assets(band=0.4)
    gp = load_generator(attacker_checkpoint())
    res = {}
    for w, nav in WAVES.items():
        for mode in modes:
            for tau in taus:
                sp = build_specs(3911, {4: reps, 6: reps}, patch=patch)
                m6 = sp["cls"] == 6
                sp = reshaped_spoofing(sp, gp, np.random.default_rng(3912))
                with C.attacking(mode=mode, tau=tau, eps=eps):
                    o = run(sp, P, O, 3911 * 1000, policy=ScriptedProbes(3913, p_nav=0.08, p_view=0.0, nav=nav))
                W = windows(o)
                res[(w, mode, tau)] = W
                z = np.array(W)
                if len(z):
                    for j, nm in ((0, "old"), (1, "matched")):
                        a = z[z[:, 2] == 6, j]; b = z[z[:, 2] == 4, j]
                        print(f"{w} {mode} tau {tau}: {nm} spoof {a.mean():.2f}+-{a.std():.2f} (n {len(a)}) "
                              f"drift {b.mean():.2f}+-{b.std():.2f} (n {len(b)}) BC {bc(a, b):.3f}", flush=True)
                save_pickle(res, name)


def bc(a, b):
    """Bhattacharyya coefficient of two samples from Gaussian fits."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    m1, m2, v1, v2 = a.mean(), b.mean(), a.var() + 1e-9, b.var() + 1e-9
    db = 0.25 * (m1 - m2) ** 2 / (v1 + v2) + 0.5 * np.log((v1 + v2) / (2 * np.sqrt(v1 * v2)))
    return float(np.exp(-db))


if __name__ == "__main__":
    if sys.argv[1] == "check_eps":
        part_check(taus=(0.2, 0.3, 0.5), modes=("predict",), eps=float(sys.argv[2]), reps=8,
                   name=f"rev/mf_check_eps{sys.argv[2]}.pkl")
    else:
        {"calib": part_calib, "check": part_check}[sys.argv[1]]()
