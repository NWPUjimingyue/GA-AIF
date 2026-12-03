"""Step 33: passive assessors against the number of red team records, and their transfer to other attackers.

For seeds 0 to 4 and 0, 2, 12 or 48 red team records per mission of attacker A0 (0, 8, 48 or 192 records) added to the
default training pool, every passive method of Table I is trained as in steps 13 and 14 (scarce split of the seed,
class-balanced weights, threshold on the validation set):
    XGB, RF, TCN       window comparators of step 13,
    MLP, ACVAEGAN      frame classifiers of step 13 (same network, without and with the adversarial game),
    EDL, TMC           evidential comparators of step 25,
    AIF                passive GA-AIF with the AC-VAEGAN likelihood.
Every model attributes the masquerade sets of A0 (step 6), A1 and A2 (step 32); A1 is trained independently of A0,
and A2 adapts A0 to the red team detector of the defender.

usage: python -m experiments.s33_redteam_curve 0,1,2,3,4
Outputs: results/rev/rt_curve.pkl                                       Runtime: about 10 min per seed and level
"""
import os
import sys
import time

import numpy as np

import config
from method.assessor import HybridEmission, MAIN, NS, transform
from method.vaegan import ACVAEGAN
from method import metrics as MT
from method import evidential as EV
from experiments.common import (load, load_pickle, save_pickle, select_seeded, merge, prep, pick_filter, classifier_Q,
                                evaluate, window_comparators, PROTOCOLS)

LEVELS = (0, 2, 12, 48)
SETS = ("masq", "masq_s1", "masq_adapt")
OUT = "rev/rt_curve2.pkl"           # stage 3: episode scores in the rows (operating points), EK-NN
LEVELS_RUN = (2, 12, 48)
if os.environ.get("S33_EXACT"):     # passive sets flown with the exact anticipating spoofer (step 40, part pdata)
    SETS = ("masq_x", "masq_s1_x", "masq_adapt_x"); OUT = "rev/rt_curve2x.pkl"; LEVELS_RUN = (2, 12)


def pick_rt(d, n, missions, seed):
    """n red team records per mission of pool d, drawn with the seed."""
    rng = np.random.default_rng(3000 + seed); keep = []
    for m in missions:
        idx = np.where(d["mission"] == m)[0]
        keep += list(rng.permutation(idx)[:n])
    return np.array(sorted(keep), int)


def masq_scores(Q, d, gamma):
    """Recall of reshaped spoofing and drift and the pair accuracy on a masquerade set."""
    sc, rows = evaluate(Q, d, np.arange(len(d["cls"])), gamma)
    sp = np.mean([r["c_hat"] == 6 for r in rows if r["c"] == 6]); dr = np.mean([r["c_hat"] == 4 for r in rows if r["c"] == 4])
    return dict(spoof=float(sp), drift=float(dr), pair=float(0.5 * (sp + dr)), rows=rows)


_MASQ = {}


def masq_sets():
    """Masquerade sets of A0, A1 and A2 (waits until step 32 has written them)."""
    if not _MASQ:
        for k in SETS:
            while not os.path.exists(os.path.join(config.RESULTS, f"data_{k}.pkl")):
                time.sleep(30)
            time.sleep(5)
            _MASQ[k] = load(k)
    return _MASQ


def run_one(seed, n, data):
    tr, pr, va, te, rtb, rtp = data
    mis, _ = PROTOCOLS["iid"]
    idx_va = np.where(np.isin(va["mission"], mis))[0]; idx_te = np.arange(len(te["cls"]))
    idx_tr = select_seeded(tr, 2, mis, seed); idx_pr = select_seeded(pr, 1, mis, seed)
    if n > 0:
        trm = merge(tr, idx_tr, rtb, pick_rt(rtb, n, mis, seed))
        prm = merge(pr, idx_pr, rtp, select_seeded(rtp, 1, mis, seed))
    else:
        trm = merge(tr, idx_tr, tr, np.array([], int)); prm = merge(pr, idx_pr, pr, np.array([], int))
    allt, allp = np.arange(len(trm["cls"])), np.arange(len(prm["cls"]))
    P = prep(trm, prm, allt, allp)
    res = {}
    gen = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1)
    mlp = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1,
                                                     d_adv=0.0, lam_adv=0.0, lam_fm=0.0)
    f, g = pick_filter(HybridEmission(gen, np.full(NS, 1.0 / NS), P["em"]), P, va, idx_va, (1.0, 2.0, 4.0))
    probs = {"AIF": (lambda E: f.run(E, use_probe=True)[0], g)}
    for name, model in (("ACVAEGAN", gen), ("MLP", mlp)):
        pf = (lambda E, model=model: classifier_Q(model, P["std_m"], E))
        probs[name] = (pf, MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    ek = EV.EKNN(NS).fit(P["Xm"], P["sm"], seed=seed)
    pf = (lambda E, mm=ek: (lambda X: mm.opinion(X.reshape(-1, X.shape[-1]))[0].reshape(X.shape[:2] + (NS,)))(
        P["std_m"](transform(E)[..., MAIN]).astype(np.float32)))
    probs["EKNN"] = (pf, MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    from experiments.s28_stress_tests import BL_BLOCKS
    for name, make in (("EDL", lambda: EV.EDL(NS)), ("TMC", lambda: EV.TMC(NS, [list(b) for b in BL_BLOCKS()]))):
        mm = make().fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1, act="softplus", lam_max=0.1)
        pf = (lambda E, mm=mm: (lambda X: mm.opinion(X.reshape(-1, X.shape[-1]))[0].reshape(X.shape[:2] + (NS,)))(
            P["std_m"](transform(E)[..., MAIN]).astype(np.float32)))
        probs[name] = (pf, MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    masq = masq_sets()
    for name, (pf, gm) in probs.items():
        sc, _ = evaluate(pf(te["E"]), te, idx_te, gm)
        res[name] = dict(test=sc, **{k: masq_scores(pf(d["E"]), d, gm) for k, d in masq.items()})
    wc = window_comparators(trm, va, te, allt, idx_va, idx_te, ["XGB", "RF", "TCN"], seed, 6, masq)
    for name, r in wc.items():
        res[name] = dict(test=r["score"])
        for k in masq:
            rows = r[k]["rows"]
            sp = np.mean([x["c_hat"] == 6 for x in rows if x["c"] == 6]); dr = np.mean([x["c_hat"] == 4 for x in rows if x["c"] == 4])
            res[name][k] = dict(spoof=float(sp), drift=float(dr), pair=float(0.5 * (sp + dr)), rows=rows)
    return res


def main(seeds):
    data_names = ("train", "probe", "val", "test", "redteam_big", "redteam_probe")
    tr, pr, va, te, rtb, rtp = (load(n) for n in data_names)
    path = os.path.join(config.RESULTS, OUT)
    out = load_pickle(OUT) if os.path.exists(path) else {}
    for seed in seeds:
        for n in LEVELS_RUN:
            if (seed, n) in out:
                continue
            t0 = time.time()
            out[(seed, n)] = run_one(seed, n, (tr, pr, va, te, rtb, rtp))
            save_pickle(out, OUT)
            r = out[(seed, n)]
            print(f"seed {seed} n_rt {4 * n}: " + " | ".join(
                f"{m} sp " + "/".join(f"{r[m][k]['spoof']:.2f}" for k in SETS) + f" dr {r[m][SETS[0]]['drift']:.2f}"
                for m in r) + f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")])
