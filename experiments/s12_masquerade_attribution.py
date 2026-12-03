"""Step 12: passive and active attribution of the first seed on the masquerade set.

Collects the passive beliefs of the assessors with and without the red team on
the masquerade set and the active runs of step 11 (used by Fig. 2). The
five-seed comparison of Table II is produced by step 14.

Outputs: results/masq_results.pkl        Runtime: about 1 min
"""
import os

import numpy as np

import config
from experiments.common import load, load_pickle, save_pickle, evaluate


def main():
    ms = load("masq")
    idx = np.arange(len(ms["cls"]))
    out = {}
    for key in ["scarce_iid", "scarce_iid+rt"]:
        A = load_pickle(f"assessor_{key}.pkl")
        Q, _ = A["filt"].run(ms["E"], use_probe=True)
        sc, rows = evaluate(Q, ms, idx, A["gamma"])
        out[(key, "passive")] = dict(score=sc, rows=rows, Q=Q.astype(np.float32))
        path = os.path.join(config.RESULTS, f"active_{key}_masq_0.25_0.5.pkl")
        if os.path.exists(path):
            AA = load_pickle(os.path.basename(path))
            for tag, act in AA.items():
                out[(key, tag)] = dict(score=act["score"], rows=act["rows"], Q=act["Q"], probe=act["probe"], cls=act["cls"])
    for k, v in out.items():
        r = v["rows"]
        sp = [x for x in r if x["c"] == 6]; dr = [x for x in r if x["c"] == 4]
        pr = (v["probe"] > 0).mean() if "probe" in v else 0.0
        print(f"{k}: spoofing recall {np.mean([x['c_hat'] == 6 for x in sp]):.2f} drift recall {np.mean([x['c_hat'] == 4 for x in dr]):.2f} "
              f"pair {v['score']['spoof_vs_drift']:.2f} probing time {pr:.3f}")
    save_pickle(out, "masq_results.pkl")


if __name__ == "__main__":
    main()
