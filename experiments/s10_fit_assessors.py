"""Step 10: fit the GA-AIF assessors of the first seed (used by the figures and the sensitivity study).

For each setting the scarce regime S2 keeps 8 training and 4 probe episodes per
information and intelligence mechanism. The AC-VAEGAN likelihood, the probe
factor, the Markov prior, the evidence temperature and the alarm threshold are
fitted (Algorithm 1), and the passive assessor is scored on the test set.

Settings (argument, comma separated; default all four):
    scarce_iid, scarce_heldout          scarce records only
    scarce_iid+rt, scarce_heldout+rt    with the red team records added to training

Outputs: results/assessor_<setting>.pkl (filter and alarm threshold)        Runtime: about 2 min per setting
"""
import sys

import numpy as np

from experiments.common import (load, select, merge, fit_assessor, evaluate, save_pickle, summary_line, PROTOCOLS)

SETTINGS = ["scarce_iid", "scarce_heldout", "scarce_iid+rt", "scarce_heldout+rt"]


def fit_setting(key, tr, pr, va, te):
    """Fit, score and save the assessor of one setting."""
    rt = key.endswith("+rt")
    regime, proto = key.replace("+rt", "").split("_")
    nsc = 2 if regime == "scarce" else 12
    mis_tr, mis_te = PROTOCOLS[proto]
    idx_tr = select(tr, nsc, mis_tr); idx_pr = select(pr, max(1, nsc // 2), mis_tr)
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]; idx_te = np.where(np.isin(te["mission"], mis_te))[0]
    if rt:
        rtt, rtp = load("redteam_train"), load("redteam_probe")
        j_t = select(rtt, nsc, mis_tr); j_p = select(rtp, max(1, nsc // 2), mis_tr)
        tr = merge(tr, idx_tr, rtt, j_t); pr = merge(pr, idx_pr, rtp, j_p)
        idx_tr = np.arange(len(tr["cls"])); idx_pr = np.arange(len(pr["cls"]))
    filt, gamma, _ = fit_assessor(tr, pr, va, idx_tr, idx_pr, idx_va, seed=0)
    Q, _ = filt.run(te["E"][idx_te], use_probe=True)
    sc, _ = evaluate(Q, te, idx_te, gamma)
    save_pickle(dict(filt=filt, gamma=gamma), f"assessor_{key}.pkl")
    print(f"  passive GA-AIF: T={filt.Te} {summary_line(sc)}", flush=True)


def main(keys):
    """Fit the assessors of the given settings."""
    tr, pr, va, te = load("train"), load("probe"), load("val"), load("test")
    for key in keys:
        print(f"== {key}", flush=True)
        fit_setting(key, tr, pr, va, te)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else SETTINGS)
