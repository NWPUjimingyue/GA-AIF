"""Step 23: separate false alarms per flight on the real flights of RflyMAD.

An alarm episode starts at a frame where 1 - q(nominal) first reaches the threshold gamma of the
fold; an episode that starts on a frame without fault counts as a separate false alarm. Prints the
mean number per test flight over the five folds for every method of step 21.
"""
import os
import pickle
import sys
import numpy as np

import config
from experiments.s21_real_flight import flights

METHODS = ["XGB", "RF", "TCN", "InceptionTime", "PatchTST", "TimesNet", "MLP", "ACVAEGAN-C",
           "EDL", "TMC", "EKNN", "GA-AIF-mix", "GA-AIF", "GA-AIF-B"]


def onsets(Q, y, gamma):
    a = (1 - Q[:, 0].astype(float)) >= gamma
    start = a & ~np.r_[False, a[:-1]]
    return int((start & (y == 0)).sum())


def main(regime):
    F, _ = flights()
    Y = {f["name"]: f["y"] for f in F}
    for m in METHODS:
        per = []
        for fold in range(5):
            fn = os.path.join(config.RESULTS, "sweep", f"real_{regime}_f{fold}_{m}.pkl")
            if not os.path.exists(fn):
                continue
            d = pickle.load(open(fn, "rb"))
            n = [onsets(Q, Y[k], d["gamma"]) for k, Q in d["Q"].items()]
            per.append(np.mean(n))
        if per:
            print(f"{regime} {m:14s} folds {len(per)}  false alarms per flight {np.mean(per):5.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
