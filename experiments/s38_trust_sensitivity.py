"""Step 38: sensitivity of belief reasoning to its reference set and parameters (stage 2; Section S7-D).

GA-AIF of seed 0 with the sine probe flies the masquerade sets of A0 and A1 against the compensating spoofer, with
    the minimum support n_s in {10, 20, 40},
    the reliability cap beta_max in {0.8, 0.9, 0.95, none},
    a reference set of validation frames only (no red team records), which changes the base rate of spoofing frames.

Outputs: results/rev/trust_sens.pkl                                       Runtime: about 20 min
"""
import os

import numpy as np

import config
from experiments.common import load, load_pickle, save_pickle, load_assets, PROTOCOLS
from experiments import s34_probe_v2 as S
from experiments.s25_belief_reasoning import trust_context
from method import evidential as EV

CONFIGS = [("ns", 10), ("ns", 40), ("cap", 0.8), ("cap", 0.95), ("cap", None), ("ref", "val")]


def main():
    assets = load_assets(band=0.4)[:2]
    A = load_pickle("rev/assessor_v2s_s0.pkl"); g = A["gamma_b"]
    va = load("val"); mis, _ = PROTOCOLS["iid"]; idx_va = np.where(np.isin(va["mission"], mis))[0]
    path = os.path.join(config.RESULTS, "rev/trust_sens.pkl")
    out = load_pickle("rev/trust_sens.pkl") if os.path.exists(path) else {}
    for k in ("masq", "masq_s1"):
        d = load(k)
        for cfg in CONFIGS:
            if (k, cfg) in out:
                continue
            f = A["filt_b"]; f.pair_cap = S.PAIR_CAP; f.ctx.min_support = S.MIN_SUPPORT
            if cfg[0] == "ns":
                f.ctx.min_support = cfg[1]
            elif cfg[0] == "cap":
                f.pair_cap = cfg[1]
            else:
                ctx = trust_context(A["filt"], [(va, idx_va)]); ctx.min_support = S.MIN_SUPPORT
                f = EV.TrustedFilter(A["filt"], ctx, feedback=False, split=True); f.pair_cap = S.PAIR_CAP
            o = S.active(d["spec"], f, 77000, S.KAPPA, assets, S.WAVES["s"], "extrap")
            r = S.score(o, o, g); out[(k, cfg)] = dict(spoof=r["spoof"], drift=r["drift"], probe=r["probe_frac"])
            save_pickle(out, "rev/trust_sens.pkl")
            print(k, cfg, {a: round(b, 3) for a, b in out[(k, cfg)].items()}, flush=True)


if __name__ == "__main__":
    main()
