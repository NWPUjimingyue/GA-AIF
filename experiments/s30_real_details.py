"""Step 30: protocol, false alarms per flight hour, detection delays and isolation on the real flights (Tables S5 and S14, Fig. S13, Section S7-L).

For the flights of RflyMAD (step 21, full regime, five folds) this step lists, per mechanism, the number of
flights, their airborne duration, the onset of the fault and its duration, and the injection modes. For every
method it then pools the five test folds and reports
    false alarms per fault-free flight hour   rising edges of the alarm 1 - q(nominal) >= gamma on fault-free frames
    detection delay                           onset to the first alarm on a fault frame (median and quartiles)
    missed faults                             fault flights without any alarm on a fault frame
    isolation accuracy                        fault flights attributed to the injected mechanism
and the operating characteristic (false alarms per hour, missed faults, median delay) over the thresholds GRID.

usage: python -m experiments.s30_real_details
Outputs: results/stress/real_details.pkl
"""
import os
import pickle

import numpy as np

import config
from method.realdata import NAMES
from experiments.s21_real_flight import flights
from experiments.common import save_pickle

METHODS = ["XGB", "RF", "TCN", "InceptionTime", "PatchTST", "TimesNet", "MLP", "ACVAEGAN-C", "EDL", "TMC", "EKNN",
           "GA-AIF-mix", "GA-AIF", "GA-AIF-B"]


def protocol(F):
    out = {}
    for m in range(len(NAMES)):
        G = [f for f in F if f["mech"] == m]
        dur = np.array([len(f["y"]) / 10 for f in G])
        row = dict(n=len(G), dur=dur, modes=sorted(set(f["fmode"] for f in G)))
        if m > 0:
            row["onset"] = np.array([np.argmax(f["y"] > 0) / 10 for f in G])
            row["fault_dur"] = np.array([(f["y"] > 0).sum() / 10 for f in G])
            row["par"] = np.array([f["fpar"][0] for f in G])
        out[NAMES[m]] = row
    return out


GRID = np.unique(np.r_[np.linspace(0.3, 0.95, 14), 1 - np.array([24, 16, 12, 8, 6, 4, 3, 2, 1]) / 512,
                       1 - np.array([3, 2, 1]) / 2048])


def curve(F, name):
    """False alarms per fault-free hour, missed faults and median delay for every threshold of GRID."""
    Y = {f["name"]: f["y"] for f in F}; M = {f["name"]: f["mech"] for f in F}
    rises, free, miss, dl = np.zeros(len(GRID)), 0, np.zeros(len(GRID)), [[] for _ in GRID]
    for fold in range(5):
        d = pickle.load(open(os.path.join(config.RESULTS, "sweep", f"real_full_f{fold}_{name}.pkl"), "rb"))
        for k, Q in d["Q"].items():
            y = Y[k]; rho = 1 - Q[:, 0].astype(float); free += int((y == 0).sum())
            for j, g in enumerate(GRID):
                a = rho >= g; start = a & ~np.r_[False, a[:-1]]
                rises[j] += int((start & (y == 0)).sum())
                if M[k] > 0:
                    on = np.argmax(y > 0); hit = np.where(a[on:] & (y[on:] > 0))[0]
                    if len(hit):
                        dl[j].append(hit[0] / 10)
                    else:
                        miss[j] += 1
    return np.stack([GRID, rises / (free / 36000), [np.median(x) if x else np.nan for x in dl], miss], 1)


def method_stats(F, name):
    Y = {f["name"]: f["y"] for f in F}; M = {f["name"]: f["mech"] for f in F}
    rises, free, delays, missed, iso, nfault = 0, 0, [], 0, [], 0
    for fold in range(5):
        fn = os.path.join(config.RESULTS, "sweep", f"real_full_f{fold}_{name}.pkl")
        if not os.path.exists(fn):
            return None
        d = pickle.load(open(fn, "rb")); g = d["gamma"]
        for k, Q in d["Q"].items():
            y = Y[k]; a = (1 - Q[:, 0].astype(float)) >= g
            start = a & ~np.r_[False, a[:-1]]
            rises += int((start & (y == 0)).sum()); free += int((y == 0).sum())
            if M[k] > 0:
                nfault += 1
                on = np.argmax(y > 0); hit = np.where(a[on:] & (y[on:] > 0))[0]
                if len(hit):
                    delays.append(hit[0] / 10)
                else:
                    missed += 1
        iso += [r["c_hat"] == r["c"] for r in d["rows"] if r["c"] > 0]
    delays = np.array(delays)
    return dict(fa_per_h=rises / (free / 10 / 3600), delays=delays, missed=missed, n_fault=nfault,
                isolation=float(np.mean(iso)), delay_med=float(np.median(delays)),
                delay_q=(float(np.quantile(delays, 0.25)), float(np.quantile(delays, 0.75))))


def main():
    F, _ = flights()
    out = dict(protocol=protocol(F), hours=sum(len(f["y"]) for f in F) / 36000,
               free_hours=sum((f["y"] == 0).sum() for f in F) / 36000)
    for m in METHODS:
        r = method_stats(F, m)
        if r is not None:
            r["curve"] = curve(F, m); out[m] = r
            print(f"{m:14s} FA/h {r['fa_per_h']:6.1f}  delay med {r['delay_med']:.2f} s IQR {r['delay_q'][0]:.2f}-"
                  f"{r['delay_q'][1]:.2f}  missed {r['missed']}/{r['n_fault']}  isolation {100 * r['isolation']:.1f}%")
    save_pickle(out, "stress/real_details.pkl")


if __name__ == "__main__":
    main()
