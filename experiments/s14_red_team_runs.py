"""Step 14: repeated runs with the red team and expected free energy probing (Tables I, II, III; Fig. S7).

For each protocol and seed (same scarce subsets as step 13 at n = 2), the red
team records of the same seed are added to the training and probe pools and
    AIF-RT        passive GA-AIF with the red team,
    ACVAEGAN-RT   the AC-VAEGAN classifier with the red team,
    RF-RT         the random forest with the red team (masquerade set only)
are fitted. GA-AIF with and without the red team (the latter from step 13) then
runs in closed loop with expected free energy probing at kappa in {0.25, 0.5} on
the masquerade set and at kappa = 0.5 on the test set. The information gain at
the state level instead of the mechanism level is the ablation M7.

usage: python -m experiments.s14_red_team_runs iid 0,1,2,3,4
       python -m experiments.s14_red_team_runs heldout 0,1,2

Outputs: results/sweep/rt_<protocol>_s<seed>.pkl, results/sweep/assessor_rt_<protocol>_s<seed>.pkl
Runtime: about 1.5 h per seed (independent protocol)
"""
import os
import sys
import time

import numpy as np

import config
from method.assessor import HybridEmission, EFEPolicy, MAIN, NS
from method.vaegan import ACVAEGAN
from method import metrics as MT
from method import baselines as BL
from experiments.common import (load, load_pickle, save_pickle, frame_states, evaluate, merge, select_seeded, prep,
                                pick_filter, classifier_Q, load_assets, run, subset_spec, NAV, VIEW, PROTOCOLS)


def active(spec, filt, seed, kap, assets, idx=None, level="mechanism", nmc=48):
    """Closed-loop run with expected free energy probing at cost kap."""
    P_, O_ = assets
    sub = subset_spec(spec, idx) if idx is not None else spec
    pol = EFEPolicy(filt, cost=(0.0, kap, kap), nav=dict(NAV), view=dict(VIEW), seed=seed, nmc=nmc, level=level)
    o = run(sub, P_, O_, seed, policy=pol, chunk=1000)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
    return o


def score(Q, d, gamma):
    """Scores and episode rows of beliefs Q on all episodes of d."""
    sc, rows = evaluate(Q, d, np.arange(len(d["cls"])), gamma)
    return dict(score=sc, rows=rows)


def summary(o):
    """Probing time, fraction of probed episodes and minimum clearance of a closed-loop run."""
    return dict(probe_frac=float((o["probe"] > 0).mean()), ep_probed=float((o["probe"] > 0).any(1).mean()),
                minsep=o["minsep"].copy())


def run_seed(proto, seed, data, assets):
    """All red team fits and closed-loop runs of one protocol and seed."""
    tr, pr, va, te, ms, rtt, rtp = data
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    te_sub = {k: (v[idx_te] if isinstance(v, np.ndarray) and v.shape[:1] == (len(te["cls"]),) else v) for k, v in te.items() if k != "spec"}
    n = 2
    idx_tr = select_seeded(tr, n, mis_tr, seed); idx_pr = select_seeded(pr, 1, mis_tr, seed)
    j_t = select_seeded(rtt, n, mis_tr, seed); j_p = select_seeded(rtp, 1, mis_tr, seed)
    trm = merge(tr, idx_tr, rtt, j_t); prm = merge(pr, idx_pr, rtp, j_p)
    Pm = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    gen = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(Pm["Xm"], Pm["sm"], iters=4000, seed=seed + 1)
    f_rt, g_rt = pick_filter(HybridEmission(gen, np.full(NS, 1.0 / NS), Pm["em"]), Pm, va, idx_va, (1.0, 2.0, 4.0))
    base = load_pickle(f"sweep/assessor_{proto}_s{seed}.pkl")
    f0, g0 = base["filt"], base["gamma"]
    res = {}
    # passive
    for name, f, g in (("AIF", f0, g0), ("AIF-RT", f_rt, g_rt)):
        res[name] = dict(test=score(f.run(te["E"][idx_te])[0], te_sub, g))
        if proto == "iid":
            res[name]["masq"] = score(f.run(ms["E"])[0], ms, g)
        print(f"   {name} passive: test mechF1 {res[name]['test']['score']['mech_f1']:.3f}", flush=True)
    # comparators with the red team
    gq = MT.best_gamma(1 - classifier_Q(gen, Pm["std_m"], va["E"][idx_va])[..., 0], va["labels"][idx_va])
    res["ACVAEGAN-RT"] = dict(test=score(classifier_Q(gen, Pm["std_m"], te["E"][idx_te]), te_sub, gq))
    if proto == "iid":
        res["ACVAEGAN-RT"]["masq"] = score(classifier_Q(gen, Pm["std_m"], ms["E"]), ms, gq)
        Ftr = BL.window_features(trm["E"]); Str = frame_states(trm)
        mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0); sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-3
        rf = BL.RF().fit(((Ftr[:, ::3] - mu) / sd).reshape(-1, Ftr.shape[-1]), Str[:, ::3].ravel(), seed=seed)
        prob = lambda E: rf.proba(((BL.window_features(E) - mu) / sd).reshape(-1, Ftr.shape[-1])).reshape(E.shape[:2] + (NS,))
        gr = MT.best_gamma(1 - prob(va["E"][idx_va])[..., 0], va["labels"][idx_va])
        res["RF-RT"] = dict(masq=score(prob(ms["E"]), ms, gr))
    # active
    for name, f, g in (("AIF", f0, g0), ("AIF-RT", f_rt, g_rt)):
        for kap in (0.25, 0.5):
            tag = f"active_k{kap:g}"
            res[name][tag] = {}
            if proto == "iid":
                o = active(ms["spec"], f, 77000, kap, assets)
                res[name][tag]["masq"] = dict(**score(o["Q"], o, g), **summary(o))
            if kap == 0.5:
                o = active(te["spec"], f, 44000, kap, assets, idx=idx_te)
                res[name][tag]["test"] = dict(**score(o["Q"], o, g), **summary(o))
                print(f"   {name} {tag} test mechF1 {res[name][tag]['test']['score']['mech_f1']:.3f} probe {res[name][tag]['test']['probe_frac']:.3f}", flush=True)
            if proto == "iid":
                m = res[name][tag]["masq"]
                sp = np.mean([r["c_hat"] == 6 for r in m["rows"] if r["c"] == 6])
                print(f"   {name} {tag} masq spoof {sp:.2f} probe {m['probe_frac']:.3f}", flush=True)
    # ablation M7: information gain over the states instead of the mechanisms
    res["AIF-RT"]["state_k0.5"] = {}
    if proto == "iid":
        o = active(ms["spec"], f_rt, 77000, 0.5, assets, level="state")
        res["AIF-RT"]["state_k0.5"]["masq"] = dict(**score(o["Q"], o, g_rt), **summary(o))
    o = active(te["spec"], f_rt, 44000, 0.5, assets, idx=idx_te, level="state")
    res["AIF-RT"]["state_k0.5"]["test"] = dict(**score(o["Q"], o, g_rt), **summary(o))
    print(f"   AIF-RT state-level test mechF1 {res['AIF-RT']['state_k0.5']['test']['score']['mech_f1']:.3f}", flush=True)
    save_pickle(dict(filt=f_rt, gamma=g_rt), f"sweep/assessor_rt_{proto}_s{seed}.pkl")
    return res


def main(proto, seeds):
    """Run the missing seeds."""
    P_, O_, _ = load_assets(band=0.4)
    data = (load("train"), load("probe"), load("val"), load("test"), load("masq"), load("redteam_train"), load("redteam_probe"))
    for seed in seeds:
        name = f"sweep/rt_{proto}_s{seed}.pkl"
        if os.path.exists(os.path.join(config.RESULTS, name)):
            continue
        t0 = time.time()
        print(f"== {proto} seed {seed}", flush=True)
        save_pickle(run_seed(proto, seed, data, (P_, O_)), name)
        print(f"  done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
