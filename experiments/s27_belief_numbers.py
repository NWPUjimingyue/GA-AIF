"""Step 27: numbers of the belief reasoning study quoted in Section V-D (printed, mean and standard deviation over seeds).

usage: python -m experiments.s27_belief_numbers            aggregates of steps 25 and 26
       python -m experiments.s27_belief_numbers timing     time of one online step with and without belief reasoning
"""
import os
import pickle
import sys
import time

import numpy as np

import config
from method import evidential as EV

SW = os.path.join(str(config.RESULTS), "sweep")


def load(fn):
    p = os.path.join(SW, fn)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def ms(v, mult=100, nd=1):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    return f"{mult * v.mean():.{nd}f}+-{mult * v.std():.{nd}f} (n={len(v)})" if len(v) else "--"


def rec(rows, c):
    r = [x for x in rows if x["c"] == c]
    return float(np.mean([x["c_hat"] == c for x in r])) if r else np.nan


def meta(sets, y, cls):
    """Shares of episodes of class cls (index of the mechanism minus one) reported as the correct singleton,
    as a meta-class that holds the truth, and wrongly."""
    m = y == cls; s = sets[m]
    return ((s.sum(1) == 1) & s[:, cls]).mean(), ((s.sum(1) > 1) & s[:, cls]).mean(), (~s[:, cls]).mean()


def main():
    for proto, seeds in (("iid", range(5)), ("heldout", range(3))):
        B = [load(f"belief_{proto}_s{s}.pkl") for s in seeds]
        B = [b for b in B if b is not None]
        print(f"== {proto}: {len(B)} seeds")
        if not B:
            continue
        for k in ("AIF", "AIF-B", "AIF-RT", "AIF-RT-B", "EDL", "TMC", "EKNN", "EDL-RT", "TMC-RT", "EKNN-RT"):
            if k not in B[0]:
                continue
            te = [b[k]["test"]["score"] for b in B]
            line = (f"  {k:9s} test F1 {ms([s['mech_f1'] for s in te])} pres {ms([s['pres_f1'] for s in te])} "
                    f"delay {ms([s['delay'] for s in te], 1, 2)} u65 {ms([b[k]['cautious']['test']['u65'] for b in B])} "
                    f"imprecise {ms([b[k]['cautious']['test']['imprecise'] for b in B])}")
            if "masq" in B[0][k]:
                line += (f"\n            masq spoof {ms([rec(b[k]['masq']['rows'], 6) for b in B])} "
                         f"drift {ms([rec(b[k]['masq']['rows'], 4) for b in B])} "
                         f"u65 {ms([b[k]['cautious']['masq']['u65'] for b in B])} eps {ms([b[k]['cautious']['eps'] for b in B], 1, 2)}")
                ms_sp = [meta(b[k]["cautious"]["masq"]["sets"], b[k]["cautious"]["masq"]["y"], 5) for b in B]
                ms_dr = [meta(b[k]["cautious"]["masq"]["sets"], b[k]["cautious"]["masq"]["y"], 3) for b in B]
                line += (f"\n            spoof: singleton {ms([x[0] for x in ms_sp])} meta {ms([x[1] for x in ms_sp])} wrong {ms([x[2] for x in ms_sp])}"
                         f"\n            drift: singleton {ms([x[0] for x in ms_dr])} meta {ms([x[1] for x in ms_dr])} wrong {ms([x[2] for x in ms_dr])}")
            print(line)
        for name in ("AIF", "AIF-RT", "AIF-B", "AIF-RT-B", "AIF-RT-state"):
            A = [load(f"belief_active_{proto}_s{s}_{name}.pkl") for s in seeds]
            idx = [i for i, a in enumerate(A) if a is not None]
            if not idx:
                continue
            eps_key = name.replace("-state", "")
            for tag in ("active_k0.25", "active_k0.5"):
                M = [A[i][tag].get("masq") for i in idx if tag in A[i]]
                T = [A[i][tag].get("test") for i in idx if tag in A[i]]
                line = f"  active {name:13s} {tag}"
                if M and M[0] is not None:
                    u = [EV.utility(EV.cautious_sets(m["P"], B[i][eps_key]["cautious"]["eps"]), m["y"])["u65"]
                         for i, m in zip(idx, M) if i < len(B)]
                    line += (f" masq spoof {ms([rec(m['rows'], 6) for m in M])} drift {ms([rec(m['rows'], 4) for m in M])} "
                             f"probe {ms([m['probe_frac'] for m in M])} u65 {ms(u)}")
                if T and T[0] is not None:
                    line += (f" | test F1 {ms([t['score']['mech_f1'] for t in T])} probe {ms([t['probe_frac'] for t in T])} "
                             f"delay {ms([t['score']['delay'] for t in T], 1, 2)}")
                print(line)


def timing(n_ep=4):
    """Time of one online filter step for a single vehicle, Bayesian and with belief reasoning (Section V-F)."""
    from method.assessor import transform, MAIN
    B = load("assessor_b_iid_s0.pkl"); M = pickle.load(open(os.path.join(str(config.RESULTS), "data_masq.pkl"), "rb"))
    ft = B["filt_rt"]; fb = ft.f; ctx = ft.ctx
    if not hasattr(ctx, "X"):                          # assessors pickled before the exhaustive search
        ctx.X = np.asarray(ctx.nn._fit_X, np.float32); ctx.k = ctx.nn.n_neighbors
    print(f"reference frames {len(ctx.X)}, neighbours {ctx.k}")
    E = M["E"][:n_ep]
    for name, f in (("Bayesian", fb), ("belief reasoning", ft)):
        ts = []
        for i in range(len(E)):
            f.reset(1)
            for k in range(E.shape[1]):
                t0 = time.perf_counter(); f.step(E[i:i + 1, k], np.zeros(1, int)); ts.append(time.perf_counter() - t0)
        ts = 1e3 * np.array(ts[5:])
        print(f"  {name:16s} step {ts.mean():.2f} ms (median {np.median(ts):.2f}, 95th percentile {np.percentile(ts, 95):.2f})")


if __name__ == "__main__":
    timing() if len(sys.argv) > 1 and sys.argv[1] == "timing" else main()
