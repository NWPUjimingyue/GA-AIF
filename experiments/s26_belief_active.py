"""Step 26: closed-loop runs of GA-AIF with belief reasoning and expected free energy probing (Tables I to III).

The trusted assessors of step 25 (sweep/assessor_b_<protocol>_s<seed>.pkl) run online in the simulator with
the same specifications, noise seeds and probe costs as the assessors of step 14:
    AIF-B      GA-AIF without red team training, belief reasoning with the red team records as reference
    AIF-RT-B   GA-AIF with red team training and belief reasoning
    AIF, AIF-RT  the Bayesian assessors of step 14 again (masquerade set only), to store their episode beliefs;
                 AIF-RT-state uses the information gain over the states (ablation M7)
on the masquerade set at kappa in {0.25, 0.5} (independent protocol) and on the test set at kappa = 0.5.

usage: python -m experiments.s26_belief_active iid 0,1,2,3,4 [AIF-B,AIF-RT-B]
       python -m experiments.s26_belief_active heldout 0,1,2 AIF-RT-B
Outputs: results/sweep/belief_active_<protocol>_s<seed>_<name>.pkl
Runtime: about 25 min per seed and assessor
"""
import os
import sys
import time

import numpy as np

import config
from experiments.common import load, load_pickle, save_pickle, load_assets, PROTOCOLS
from experiments.s14_red_team_runs import active, score, summary
from experiments.s25_belief_reasoning import episode_beliefs


def run_seed(proto, seed, name, data, assets):
    va, te, ms = data
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    level = "state" if name.endswith("-state") else "mechanism"
    name = name.replace("-state", "")
    if name in ("AIF", "AIF-RT"):                     # Bayesian assessors of step 14, rerun for the episode beliefs
        B = load_pickle(f"sweep/assessor_{'rt_' if name == 'AIF-RT' else ''}{proto}_s{seed}.pkl")
        f, g = B["filt"], B["gamma"]
    else:
        B = load_pickle(f"sweep/assessor_b_{proto}_s{seed}.pkl")
        f, g = (B["filt"], B["gamma"]) if name == "AIF-B" else (B["filt_rt"], B["gamma_rt"])
    res = {}
    for kap in ((0.5,) if level == "state" else (0.25, 0.5)):
        tag = f"active_k{kap:g}"
        res[tag] = {}
        if proto == "iid":
            o = active(ms["spec"], f, 77000, kap, assets, level=level)
            res[tag]["masq"] = dict(**score(o["Q"], o, g), **summary(o))
            res[tag]["masq"]["P"], res[tag]["masq"]["y"] = episode_beliefs(o["Q"], o, np.arange(len(o["cls"])))
            m = res[tag]["masq"]
            sp = np.mean([r["c_hat"] == 6 for r in m["rows"] if r["c"] == 6])
            dr = np.mean([r["c_hat"] == 4 for r in m["rows"] if r["c"] == 4])
            print(f"   {name} {tag} masq spoof {sp:.2f} drift {dr:.2f} probe {m['probe_frac']:.3f}", flush=True)
        if kap == 0.5 and name not in ("AIF", "AIF-RT"):
            o = active(te["spec"], f, 44000, kap, assets, idx=idx_te)
            res[tag]["test"] = dict(**score(o["Q"], o, g), **summary(o))
            res[tag]["test"]["P"], res[tag]["test"]["y"] = episode_beliefs(o["Q"], o, np.arange(len(o["cls"])))
            print(f"   {name} {tag} test mechF1 {res[tag]['test']['score']['mech_f1']:.3f} "
                  f"probe {res[tag]['test']['probe_frac']:.3f}", flush=True)
    return res


def main(proto, seeds, names):
    P_, O_, _ = load_assets(band=0.4)
    data = (load("val"), load("test"), load("masq"))
    for seed in seeds:
        for name in names:
            fn = f"sweep/belief_active_{proto}_s{seed}_{name}.pkl"
            if os.path.exists(os.path.join(config.RESULTS, fn)):
                continue
            t0 = time.time()
            print(f"== {proto} seed {seed} {name}", flush=True)
            save_pickle(run_seed(proto, seed, name, data, (P_, O_)), fn)
            print(f"  done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")],
         sys.argv[3].split(",") if len(sys.argv) > 3 else ["AIF-B", "AIF-RT-B"])
