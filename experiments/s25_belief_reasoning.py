"""Step 25: belief reasoning of GA-AIF and the evidential comparators on the benchmark (Sections III-E and V, Tables I to III).

For each protocol and seed of steps 13 and 14 (regime S2), the script reuses the fitted assessors
(sweep/assessor_<protocol>_s<seed>.pkl without and sweep/assessor_rt_<protocol>_s<seed>.pkl with the
red team) and adds
    AIF-B       passive GA-AIF with belief reasoning: after every update the belief is discounted by the local
                reliability of the assessor, estimated on the K_TRUST nearest reference frames (validation frames
                and every red team record, used here for the reliabilities only), and mapped back by the
                plausibility transformation (method/evidential.py, TrustedFilter)
    AIF-RT-B    the red team assessor with belief reasoning; its reference frames are the validation frames
                and the red team records not used in its training
    EDL, TMC, EKNN   evidential comparators trained on the frames of GA-AIF (TMC: one view per evidence
                block); the evidence activation and the weight of the Kullback-Leibler term of EDL and TMC are
                selected on the validation set; with the suffix -RT they are trained with the red team records
                as well (masquerade set)
Every method is also scored by its cautious report: the mechanisms whose episode belief reaches eps times
the largest one, with eps chosen for the utility u65 on the validation episodes and the held-out red team
records.

usage: python -m experiments.s25_belief_reasoning iid 0,1,2,3,4
       python -m experiments.s25_belief_reasoning heldout 0,1,2
Outputs: results/sweep/belief_<protocol>_s<seed>.pkl and sweep/assessor_b_<protocol>_s<seed>.pkl
Runtime: about 15 min per seed
"""
import os
import sys
import time

import numpy as np

import config
from sim.core import NCLS
from method.assessor import Filter, transform, MAIN, NS, STATE_CLS
from method import metrics as MT
from method import evidential as EV
from experiments.common import (load, load_pickle, save_pickle, frame_states, evaluate, merge, select_seeded, prep,
                                PROTOCOLS)

BLOCKS = [range(0, 5), range(5, 8), range(8, 15), range(15, 18), range(18, 22), range(22, 24)]   # dyn act nav lnk vis saf
K_TRUST = 200                                    # reference frames that define the local reliability
GRID = [dict(act="relu", lam_max=1.0), dict(act="relu", lam_max=0.1), dict(act="softplus", lam_max=0.1)]


def episode_beliefs(Q, d, idx):
    """Mechanism belief over the active frames of every threat episode (n, NCLS - 1) and the true mechanism (n,)."""
    lab = d["labels"][idx]; cls = d["cls"][idx]
    P, y = [], []
    for i in range(len(cls)):
        m = lab[i] == cls[i]
        if cls[i] == 0 or m.sum() < 3:
            continue
        q = Q[i, m].mean(0); cm = np.zeros(NCLS); np.add.at(cm, STATE_CLS, q)
        cm = cm[1:] / max(cm[1:].sum(), 1e-12)
        P.append(cm); y.append(cls[i] - 1)
    return np.array(P), np.array(y)


def cautious(Qv, va, idx_va, Qs, Qh=None):
    """eps on the validation episodes (and the held-out red team episodes Qh = (Q, d, idx)) and the utilities of
    the cautious report on each set of Qs."""
    Pv, yv = episode_beliefs(Qv, va, idx_va)
    if Qh is not None:
        Ph, yh = episode_beliefs(*Qh)
        Pv, yv = np.concatenate([Pv, Ph]), np.concatenate([yv, yh])
    eps = EV.best_eps(Pv, yv)
    out = dict(eps=eps)
    for k, (Q, d, idx) in Qs.items():
        P, y = episode_beliefs(Q, d, idx)
        out[k] = EV.utility(EV.cautious_sets(P, eps), y)
        out[k]["sets"] = EV.cautious_sets(P, eps); out[k]["y"] = y
    return out


def trust_context(f, refs, step=2):
    """Local reliability of the assessor f from reference episodes refs = [(dataset, idx)]: standardized evidence,
    the assessor's own beliefs and the true states of every step-th frame."""
    X, Q, S = [], [], []
    for d, idx in refs:
        Qd, _ = f.run(d["E"][idx], use_probe=True)
        Xd = f.std_main(transform(d["E"][idx])[..., MAIN])
        X.append(Xd[:, ::step].reshape(-1, len(MAIN))); Q.append(Qd[:, ::step].reshape(-1, NS))
        S.append(frame_states(d)[idx][:, ::step].ravel())
    return EV.ContextualTrust(np.concatenate(X), np.concatenate(Q), np.concatenate(S), NS, k=K_TRUST)


def score_filter(name, f, g, sets, res, va, idx_va, hold):
    """Scores and cautious utilities of a filter on the evaluation sets; g = None selects the alarm threshold."""
    Qs = {k: (f.run(d["E"][idx], use_probe=True)[0], d, idx) for k, (d, idx) in sets.items()}
    Qv = f.run(va["E"][idx_va], use_probe=True)[0]
    if g is None:
        g = MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va])
    Qh = (f.run(hold[0]["E"][hold[1]], use_probe=True)[0],) + hold
    res[name] = {k: dict(zip(("score", "rows"), evaluate(Q, d, idx, g))) for k, (Q, d, idx) in Qs.items()}
    res[name]["cautious"] = cautious(Qv, va, idx_va, Qs, Qh)
    res[name]["T"] = f.Te; res[name]["gamma"] = g
    msg = " ".join(f"{k} F1 {res[name][k]['score']['mech_f1']:.3f} u65 {res[name]['cautious'][k]['u65']:.3f}" for k in Qs)
    print(f"   {name}: T={f.Te} {msg}", flush=True)


def Q_frames(prob, d, idx):
    """Frame-wise probabilities (n, K, NS) and ignorance (n, K) of a comparator on the standardized frames d['X']."""
    X = d["X"][idx]
    p, u = prob(X.reshape(-1, X.shape[-1]))
    return p.reshape(X.shape[:2] + (NS,)), u.reshape(X.shape[:2])


def val_score(prob, va, idx_va):
    """Selection score on the validation set: mechanism macro-F1 plus half the presence F1."""
    Qv, _ = Q_frames(prob, va, idx_va)
    gam = MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va])
    sc, _ = evaluate(Qv, va, idx_va, gam)
    return sc["mech_f1"] + 0.5 * sc["pres_f1"]


def score_frames(name, prob, sets, res, va, idx_va, hold):
    """Scores of a frame-wise comparator whose ``prob`` maps standardized frames (n, 24) to (probabilities, ignorance)."""
    Qv, _ = Q_frames(prob, va, idx_va)
    gam = MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va])
    Qs = {k: (Q_frames(prob, d, idx)[0], d, idx) for k, (d, idx) in sets.items()}
    Qh = (Q_frames(prob, *hold)[0],) + hold
    res[name] = {k: dict(zip(("score", "rows"), evaluate(Q, d, idx, gam))) for k, (Q, d, idx) in Qs.items()}
    res[name]["cautious"] = cautious(Qv, va, idx_va, Qs, Qh)
    msg = " ".join(f"{k} F1 {res[name][k]['score']['mech_f1']:.3f} u65 {res[name]['cautious'][k]['u65']:.3f}" for k in Qs)
    print(f"   {name}: {msg}", flush=True)


def comparators(tag, Xm, sm, sets, res, va, idx_va, seed, hold):
    """EDL, TMC and EK-NN trained on the standardized frames (Xm, sm); EDL and TMC select their evidence activation
    and the weight of the Kullback-Leibler term on the validation set."""
    for name in ("EDL", "TMC", "EKNN"):
        t0 = time.time()
        if name == "EKNN":
            m, kw = EV.EKNN(NS).fit(Xm, sm, seed=seed), {}
        else:
            make = (lambda: EV.EDL(NS)) if name == "EDL" else (lambda: EV.TMC(NS, [list(b) for b in BLOCKS]))
            cand = [(make().fit(Xm, sm, iters=4000, seed=seed + 1, **kw), kw) for kw in GRID]
            m, kw = max(cand, key=lambda c: val_score(c[0].opinion, va, idx_va))
        score_frames(name + tag, m.opinion, sets, res, va, idx_va, hold)
        res[name + tag]["time"] = time.time() - t0; res[name + tag]["hyper"] = kw


def run_seed(proto, seed, data):
    tr, pr, va, te, ms, rtt, rtp = data
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    idx_tr = select_seeded(tr, 2, mis_tr, seed); idx_pr = select_seeded(pr, 1, mis_tr, seed)
    j_t = select_seeded(rtt, 2, mis_tr, seed); j_p = select_seeded(rtp, 1, mis_tr, seed)
    hold_t = np.setdiff1d(np.where(np.isin(rtt["mission"], mis_tr))[0], j_t)
    hold_p = np.setdiff1d(np.where(np.isin(rtp["mission"], mis_tr))[0], j_p)
    sets = {"test": (te, idx_te)}
    if proto == "iid":
        sets["masq"] = (ms, np.arange(len(ms["cls"])))
    res = {}
    hold = (rtt, hold_t)                                            # held-out red team episodes (selection of eps)
    # ---- GA-AIF without the red team: Bayesian update and belief reasoning (red team records as reference only)
    A0 = load_pickle(f"sweep/assessor_{proto}_s{seed}.pkl"); f0, g0 = A0["filt"], A0["gamma"]
    score_filter("AIF", f0, g0, sets, res, va, idx_va, hold)
    ref0 = [(va, idx_va), (rtt, np.where(np.isin(rtt["mission"], mis_tr))[0]), (rtp, np.where(np.isin(rtp["mission"], mis_tr))[0])]
    fb = EV.TrustedFilter(f0, trust_context(f0, ref0))
    score_filter("AIF-B", fb, None, sets, res, va, idx_va, hold)
    # ---- GA-AIF with the red team
    A1 = load_pickle(f"sweep/assessor_rt_{proto}_s{seed}.pkl"); f1, g1 = A1["filt"], A1["gamma"]
    score_filter("AIF-RT", f1, g1, sets, res, va, idx_va, hold)
    f1b = EV.TrustedFilter(f1, trust_context(f1, [(va, idx_va), (rtt, hold_t), (rtp, hold_p)]))
    score_filter("AIF-RT-B", f1b, None, sets, res, va, idx_va, hold)
    save_pickle(dict(filt=fb, gamma=res["AIF-B"]["gamma"], filt_rt=f1b, gamma_rt=res["AIF-RT-B"]["gamma"]),
                f"sweep/assessor_b_{proto}_s{seed}.pkl")
    # ---- evidential comparators on the frames of GA-AIF
    P = prep(tr, pr, idx_tr, idx_pr)
    std = P["std_m"]
    for d in [va, te, rtt] + ([ms] if proto == "iid" else []):
        d["X"] = std(transform(d["E"])[..., MAIN]).astype(np.float32)
    comparators("", P["Xm"], P["sm"], sets, res, va, idx_va, seed, hold)
    if proto == "iid":                                              # with the red team records (masquerade set)
        trm = merge(tr, idx_tr, rtt, j_t); prm = merge(pr, idx_pr, rtp, j_p)
        Pm = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
        for d in (va, te, ms, rtt):
            d["X"] = Pm["std_m"](transform(d["E"])[..., MAIN]).astype(np.float32)
        comparators("-RT", Pm["Xm"], Pm["sm"], sets, res, va, idx_va, seed, hold)
    for d in (va, te, ms, rtt):
        d.pop("X", None)
    return res


def extras(proto, seed, data):
    """Cautious reports of the frame classifiers (MLP, AC-VAEGAN classifier) and of passive GA-AIF with the MLP
    likelihood (variants M1 to M3 of the ablation), from the assessors of step 13."""
    from experiments.common import classifier_Q
    tr, pr, va, te, ms, rtt, rtp = data
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    j_t = select_seeded(rtt, 2, mis_tr, seed)
    hold = (rtt, np.setdiff1d(np.where(np.isin(rtt["mission"], mis_tr))[0], j_t))
    sets = {"test": (te, idx_te)}
    if proto == "iid":
        sets["masq"] = (ms, np.arange(len(ms["cls"])))
    A0 = load_pickle(f"sweep/assessor_{proto}_s{seed}.pkl")
    res = {}
    score_filter("AIF-MLP", A0["filt_mlp"], A0["gamma_mlp"], sets, res, va, idx_va, hold)
    for name, f in (("ACVAEGAN", A0["filt"]), ("MLP", A0["filt_mlp"])):
        for d in [va, te, rtt] + ([ms] if proto == "iid" else []):
            d["X"] = f.std_main(transform(d["E"])[..., MAIN]).astype(np.float32)
        prob = lambda X, g=f.em.gen: (g.classify(X), np.zeros(len(X)))
        score_frames(name, prob, sets, res, va, idx_va, hold)
    for d in (va, te, ms, rtt):
        d.pop("X", None)
    return res


def main(proto, seeds):
    data = (load("train"), load("probe"), load("val"), load("test"), load("masq"), load("redteam_train"), load("redteam_probe"))
    for seed in seeds:
        name = f"sweep/belief_{proto}_s{seed}.pkl"
        if os.path.exists(os.path.join(config.RESULTS, name)):
            continue
        t0 = time.time()
        print(f"== {proto} seed {seed}", flush=True)
        save_pickle(run_seed(proto, seed, data), name)
        print(f"  done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "extras":                     # python -m experiments.s25_belief_reasoning extras iid 0,1,2,3,4
        data = tuple(load(n) for n in ("train", "probe", "val", "test", "masq", "redteam_train", "redteam_probe"))
        for s in [int(x) for x in sys.argv[3].split(",")]:
            fn = f"sweep/belief_extra_{sys.argv[2]}_s{s}.pkl"
            if not os.path.exists(os.path.join(config.RESULTS, fn)):
                save_pickle(extras(sys.argv[2], s, data), fn)
    else:
        main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
