"""Step 11: closed-loop runs of the active assessor (expected free energy probing).

The assessor of a setting runs online inside the simulator and issues probes by
expected free energy with probe cost kappa. The same specifications and seeds
as the passive datasets are used, so passive and active runs are paired.

usage: python -m experiments.s11_active_assessment <setting> <test|masq> <kappa,...>
    e.g. scarce_iid+rt test 0.5      and      scarce_iid+rt masq 0.25,0.5

Outputs: results/active_<setting>_<set>_<kappas>.pkl with one entry per kappa
         (tag "active_k<kappa>": beliefs Q, probes, scores, episode rows, and the
         entropy Hgate compared with the cost, the idle flag and the decision of every frame)        Runtime: 10-20 min per kappa
"""
import sys
import time

import numpy as np

from sim import core as C
from method.assessor import EFEPolicy
from experiments.common import load, load_assets, load_pickle, save_pickle, subset_spec, evaluate, summary_line, NAV, VIEW

SEEDS = {"test": 44 * 1000, "masq": 77000}     # same noise seeds as the passive datasets


def run_active(spec, seed, key, cost, tag, P, O, mode="efe"):
    """Simulate a specification with the EFE policy of assessor ``key``; returns outputs and the threshold."""
    A = load_pickle(f"assessor_{key}.pkl")
    filt, gamma = A["filt"], A["gamma"]
    pol = EFEPolicy(filt, cost=cost, nav=dict(NAV), view=dict(VIEW), mode=mode, seed=seed)
    outs = []
    for s in range(0, spec["N"], 400):
        idx = np.arange(s, min(s + 400, spec["N"]))
        sub = subset_spec(spec, idx)
        pol.reset(len(idx))
        t0 = time.time()
        o = C.simulate(sub, P, O, policy=pol, rng_seed=seed + s, record=True)
        o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
        o["Hgate"] = np.stack(pol.Hgate, 1).astype(np.float32)   # entropy compared with the cost (Theorem 3)
        o["idle"] = np.stack(pol.idle, 1); o["decision"] = np.stack(pol.dec, 1)
        outs.append(o)
        print(f"   {tag}: {idx[-1]+1}/{spec['N']} in {time.time()-t0:.0f}s", flush=True)
    res = {k: np.concatenate([o[k] for o in outs], 0) for k in outs[0]}
    return res, gamma


def main(key, dname, costs):
    P, O, _ = load_assets(band=0.4)
    d = load(dname)
    mis_te = (0, 1, 2, 3) if "iid" in key else (3,)
    idx = np.where(np.isin(d["mission"], mis_te))[0]
    spec = d["spec"]
    out = {}
    for kap in costs:
        tag = f"active_k{kap:g}"
        res, gamma = run_active(spec, SEEDS[dname], key, (0.0, kap, kap), tag, P, O)
        sub = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (spec["N"],) else v) for k, v in res.items()}
        sc, rows = evaluate(res["Q"][idx], sub, np.arange(len(idx)), gamma)
        res["score"] = sc; res["rows"] = rows
        out[tag] = res
        pr = (res["probe"][idx] > 0)
        print(f"  {tag}: {summary_line(sc)}", flush=True)
        print(f"     probing time {pr.mean():.3f}; episodes probed {(pr.any(1)).mean():.2f}", flush=True)
    save_pickle(out, f"active_{key}_{dname}_" + "_".join(f"{c:g}" for c in costs) + ".pkl")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [float(c) for c in sys.argv[3].split(",")])
