"""Step 13: repeated runs and the scarcity sweep (Tables I and III, Figs. S7, S9 and S10).

For each protocol, scarcity level n (training episodes per scarce mechanism and
mission; the regime has 4n episodes per mechanism) and seed, the script fits
    AIF-GMM   passive GA-AIF with the mixture likelihood
    AIF       passive GA-AIF with the AC-VAEGAN likelihood (Eq. (8))
    AIF-MLP   passive GA-AIF with an MLP likelihood of the same architecture, no adversarial game
    ACVAEGAN  the classifier head of the AC-VAEGAN alone (AC-VAEGAN classifier)
    MLP       the MLP classifier
    RF, TCN   window comparators (XGB as well with the argument ``xgb``)
and scores them on the test set (and, at n = 2 on the independent protocol, on
the masquerade set). Seed 0 keeps the first scarce episodes; other seeds draw
them at random and also redraw the network initialisation.

Levels above 12 extend the learning curve beyond the base pool (Fig. S6): the
training and probe pools are joined with data_train_ext and data_probe_ext
(step 3 with ``ext``), every class keeps n training and n/2 probe episodes per
mission, the iterations of the AC-VAEGAN, the MLP and the TCN grow in
proportion to n so that the number of epochs stays fixed, and the masquerade
set is scored as well.

usage: python -m experiments.s13_repeated_runs iid 2 0,1,2,3,4 xgb
       python -m experiments.s13_repeated_runs heldout 2 0,1,2 xgb
       python -m experiments.s13_repeated_runs iid 1,3,6,12 0,1,2
       python -m experiments.s13_repeated_runs iid 24,48 0,1,2

Outputs: results/sweep/<protocol>_n<n>_s<seed>.pkl and results/sweep/assessor_<protocol>_s<seed>.pkl
Runtime: 4-5 min per run without XGBoost, 15-25 min with XGBoost, about 13 min at n = 24 and 25 min at n = 48
"""
import os
import sys
import time

import numpy as np

import config
from method.assessor import HybridEmission, MAIN, NS
from method.vaegan import ACVAEGAN
from method import metrics as MT
from experiments.common import (load, select_seeded, select_all, concat_sets, prep, pick_filter, classifier_Q,
                                evaluate, window_comparators, save_pickle, PROTOCOLS)

NBASE = 12   # training episodes per class and mission in data_train


def run_one(proto, n, seed, with_xgb, data):
    """Fit and score every method for one protocol, scarcity level and seed."""
    tr, pr, va, te, ms = data
    mis_tr, mis_te = PROTOCOLS[proto]
    if n > NBASE:
        idx_tr = select_all(tr, n, mis_tr, seed); idx_pr = select_all(pr, n // 2, mis_tr, seed)
    else:
        idx_tr = select_seeded(tr, n, mis_tr, seed); idx_pr = select_seeded(pr, max(1, n // 2), mis_tr, seed)
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    extra = {"masq": ms} if ((n == 2 or n > NBASE) and proto == "iid") else {}
    scale = max(1, n // NBASE)                  # epochs stay fixed beyond the base pool
    t0 = time.time()
    P = prep(tr, pr, idx_tr, idx_pr)
    res = {}
    # mixture likelihood
    f, g = pick_filter(P["em"], P, va, idx_va, (1.0, 2.0, 4.0, 8.0))
    filters = {"AIF-GMM": (f, g)}
    # AC-VAEGAN likelihood and an MLP likelihood (same network, no adversarial game)
    t1 = time.time()
    gen = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000 * scale, seed=seed + 1)
    tg = time.time() - t1
    mlp = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000 * scale, seed=seed + 1,
                                                     d_adv=0.0, lam_adv=0.0, lam_fm=0.0)
    prior = np.full(NS, 1.0 / NS)
    filters["AIF"] = pick_filter(HybridEmission(gen, prior, P["em"]), P, va, idx_va, (1.0, 2.0, 4.0))
    filters["AIF-MLP"] = pick_filter(HybridEmission(mlp, prior, P["em"]), P, va, idx_va, (1.0, 2.0, 4.0))
    for name, (f, g) in filters.items():
        Q, _ = f.run(te["E"][idx_te], use_probe=True)
        sc, rows = evaluate(Q, te, idx_te, g)
        res[name] = dict(score=sc, rows=rows, T=f.Te)
        Q0, _ = f.run(te["E"][idx_te], use_probe=True, use_prior=False)
        s0, r0 = evaluate(Q0, te, idx_te, g)
        res[name]["noprior"] = dict(score=s0, rows=r0)
        for k, d in extra.items():
            Qx, _ = f.run(d["E"], use_probe=True)
            s2, r2 = evaluate(Qx, d, np.arange(len(d["cls"])), g)
            res[name][k] = dict(score=s2, rows=r2)
        print(f"   {name}: T={f.Te} mechF1 {sc['mech_f1']:.3f} (no prior {s0['mech_f1']:.3f})", flush=True)
    # frame-wise classifiers
    for name, model in (("ACVAEGAN", gen), ("MLP", mlp)):
        g = MT.best_gamma(1 - classifier_Q(model, P["std_m"], va["E"][idx_va])[..., 0], va["labels"][idx_va])
        sc, rows = evaluate(classifier_Q(model, P["std_m"], te["E"][idx_te]), te, idx_te, g)
        res[name] = dict(score=sc, rows=rows)
        for k, d in extra.items():
            s2, r2 = evaluate(classifier_Q(model, P["std_m"], d["E"]), d, np.arange(len(d["cls"])), g)
            res[name][k] = dict(score=s2, rows=r2)
        print(f"   {name}: mechF1 {sc['mech_f1']:.3f}", flush=True)
    res["time_gen"] = tg
    which = ["RF", "TCN"] + (["XGB"] if with_xgb else [])
    res.update(window_comparators(tr, va, te, idx_tr, idx_va, idx_te, which, seed, 6 if with_xgb else 3, extra,
                                  tcn_iters=3000 * scale))
    if n == 2:
        save_pickle(dict(filt=filters["AIF"][0], gamma=filters["AIF"][1], filt_mlp=filters["AIF-MLP"][0],
                         gamma_mlp=filters["AIF-MLP"][1], filt_gmm=filters["AIF-GMM"][0], gamma_gmm=filters["AIF-GMM"][1]),
                    f"sweep/assessor_{proto}_s{seed}.pkl")
    print(f"  done {proto} n={n} seed={seed} in {time.time()-t0:.0f}s", flush=True)
    return res


def main(proto, levels, seeds, with_xgb):
    """Run the missing (seed, level) combinations."""
    tr, pr, rest = load("train"), load("probe"), (load("val"), load("test"), load("masq"))
    data = {False: (tr, pr) + rest}
    if max(levels) > NBASE:                      # extended pools only for the levels beyond the base pool
        data[True] = (concat_sets(tr, load("train_ext")), concat_sets(pr, load("probe_ext"))) + rest
    for seed in seeds:
        for n in levels:
            name = f"sweep/{proto}_n{n}_s{seed}.pkl"
            if os.path.exists(os.path.join(config.RESULTS, name)):
                continue
            print(f"== {proto} n={n} seed={seed}", flush=True)
            save_pickle(run_one(proto, n, seed, with_xgb and n == 2, data[n > NBASE]), name)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")],
         len(sys.argv) > 4 and sys.argv[4] == "xgb")
