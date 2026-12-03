"""Step 20: deep time-series comparators on the protocols of Table I and on the masquerade set.

For each protocol and seed (the scarce subsets of step 13 at n = 2), the script
fits InceptionTime, PatchTST and TimesNet (:mod:`method.deep_baselines`) on causal
windows of the last 32 standardized frames, exactly as the TCN of step 13, and
scores them on the test set and, on the independent protocol, on the masquerade
set. The alarm threshold is fitted on the validation set.

usage: python -m experiments.s20_deep_baselines iid 0,1,2,3,4
       python -m experiments.s20_deep_baselines heldout 0,1,2

Outputs: results/sweep/deep_<protocol>_s<seed>_<model>.pkl
Runtime: about 75 min per protocol and seed for the three models (2 CPU cores)
"""
import os
import sys
import time

import numpy as np

import config
from method.assessor import NS
from method import baselines as BL
from method import metrics as MT
from method.deep_baselines import MODELS
from experiments.common import load, frame_states, evaluate, select_seeded, save_pickle, PROTOCOLS

ITERS = 2000


def run_one(proto, seed, name, data):
    """Fit one deep comparator and score it."""
    tr, va, te, ms = data
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_tr = select_seeded(tr, 2, mis_tr, seed)
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    Ftr = BL.window_features(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
    mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0); sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-3
    nz = lambda E: ((BL.window_features(E) - mu) / sd)[..., :26].astype(np.float32)
    Xs = ((Ftr - mu) / sd)[..., :26]
    nn_, kk = np.meshgrid(np.arange(Xs.shape[0]), np.arange(0, Xs.shape[1], 3), indexing="ij")
    W = BL.seq_windows(Xs, nn_.ravel(), kk.ravel()).astype(np.float32)
    t0 = time.time()
    m = MODELS[name]().fit(W, Str[nn_.ravel(), kk.ravel()], iters=ITERS, seed=seed)
    t_fit = time.time() - t0
    g = MT.best_gamma(1 - m.proba_seq(nz(va["E"][idx_va]))[..., 0], va["labels"][idx_va])
    t1 = time.time()
    Qte = m.proba_seq(nz(te["E"][idx_te]))
    t_test = (time.time() - t1) / Qte[..., 0].size
    sc, rows = evaluate(Qte, te, idx_te, g)
    out = dict(score=sc, rows=rows, time=t_fit, time_frame=t_test, final_loss=m.final_loss, iters=ITERS)
    if proto == "iid":
        s2, r2 = evaluate(m.proba_seq(nz(ms["E"])), ms, np.arange(len(ms["cls"])), g)
        out["masq"] = dict(score=s2, rows=r2)
        sp = np.mean([r["c_hat"] == 6 for r in r2 if r["c"] == 6])
        print(f"   {name}: masq spoofing recall {sp:.3f}", flush=True)
    print(f"   {name}: fit {t_fit:.0f}s mechF1 {sc['mech_f1']:.3f} domAcc {sc['dom_acc']:.3f} presF1 {sc['pres_f1']:.3f}", flush=True)
    return out


def main(proto, seeds, names):
    """Run the missing (seed, model) combinations."""
    data = (load("train"), load("val"), load("test"), load("masq"))
    for seed in seeds:
        for name in names:
            path = f"sweep/deep_{proto}_s{seed}_{name}.pkl"
            if os.path.exists(os.path.join(config.RESULTS, path)):
                continue
            print(f"== {proto} seed {seed} {name}", flush=True)
            save_pickle(run_one(proto, seed, name, data), path)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")],
         sys.argv[3].split(",") if len(sys.argv) > 3 else list(MODELS))
