"""Step 24: stealthy GPS spoofing on the PX4 records of Finn et al. (2024) (Section S4-E).

The archive holds 360 PX4 SITL flights on straight, curved and random routes,
216 of them under a GPS spoofer that shifts the reported position by several
metres within seconds of its onset and then holds the offset. Evidence frames
come from method/finn_extract.py (navigation consistency channels at 10 Hz).
The model has two states, nominal flight and spoofing. GA-AIF uses the
AC-VAEGAN likelihood, the Markov prior fitted on the training labels and the
evidence temperature chosen on validation flights; the comparators are the
AC-VAEGAN classifier, the MLP, XGBoost, the random forest and the TCN on the
same evidence as in step 21. Five folds by flight, stratified by route and class;
a fifth of the training flights validates the temperature and the alarm threshold.

Spoofed frames make up most of the records, so an alarm that never switches off
already scores a high frame F1. The alarm threshold is therefore set on the
validation flights so that 90 % of the normal flights raise no alarm. Scores at
this threshold: detected spoofed flights, alarm-free normal test flights, alarm
recall in the first 10 s after the onset and after the offset has settled (from
15 s after the onset), and the median delay; the frame AUC of the alarm
statistic is threshold-free.

Input: $GAAIF_RESULTS/finn/feat/*.npz (method/finn_extract.py)
Usage: python -m experiments.s24_px4_spoofing FOLD [METHODS]
       python -m experiments.s24_px4_spoofing table      (writes tab_px4.tex into the paper folder)
Outputs: sweep/px4_f<fold>_<method>.pkl
"""
import glob
import os
import pickle
import sys
import time
import warnings

import numpy as np
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
import config
from method.finn_extract import CHANNELS
from method.vaegan import ACVAEGAN
from method import baselines as BL
from experiments.s21_real_flight import window_feats, run_filter, seq_windows

ROOT = os.path.join(config.RESULTS, "finn")
KEEP = [i for i, c in enumerate(CHANNELS) if c != "hdg_res"]
NM = 2
STRIDE = 4
CLEAN = 0.9        # fraction of normal validation flights kept free of alarms
TEMPS = (1.0, 2.0, 4.0, 8.0, 16.0)
METHODS = ["GA-AIF", "ACVAEGAN-C", "MLP", "XGB", "RF", "TCN"]


def flights():
    F = []
    for fn in sorted(glob.glob(os.path.join(ROOT, "feat", "*.npz"))):
        d = np.load(fn)
        F.append(dict(E=d["E"][:, KEEP].astype(np.float64), y=d["y"].astype(int), traj=str(d["traj"]),
                      cls=str(d["cls"]), name=str(d["name"])))
    return F


def splits(F, fold, seed=0):
    s = np.array([f"{f['traj']}_{f['cls']}" for f in F])
    tr_all, te = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(s, s, np.arange(len(F))))[fold]
    a, b = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed + fold).split(tr_all, s[tr_all]))
    return tr_all[a], tr_all[b], te


class Prep:
    """NaN filling and standardization fitted on the nominal frames of the training flights."""

    def fit(self, Fs):
        X = np.concatenate([f["E"][f["y"] == 0] for f in Fs])
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isfinite(X), X, self.med)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-3
        return self

    def __call__(self, E):
        X = np.where(np.isfinite(E), E, self.med)
        return np.clip((X - self.mu) / self.sd, -12, 12).astype(np.float32)


def fit_transition(seqs, pseudo=0.25):
    C = np.full((NM, NM), pseudo)
    for s in seqs:
        np.add.at(C, (s[:-1], s[1:]), 1.0)
    return C / C.sum(1, keepdims=True)


def clean_gamma(Qs, Fs):
    """Threshold that keeps the fraction CLEAN of the normal flights free of alarms."""
    mx = [float((1 - Q[:, 0]).max()) for Q, f in zip(Qs, Fs) if not f["y"].any()]
    return float(np.quantile(mx, CLEAN)) + 1e-9


def score(Qs, Fs, gamma):
    rho = [1 - Q[:, 0] for Q in Qs]
    y = np.concatenate([f["y"] for f in Fs]) > 0
    auc = roc_auc_score(y, np.concatenate(rho))
    on, st, allf, det, clean, delays = [], [], [], [], [], []
    for r, f in zip(rho, Fs):
        a, yy = r > gamma, f["y"] > 0
        if yy.any():
            k0 = int(np.argmax(yy))
            allf.append(a[yy]); on.append(a[k0:k0 + 100][yy[k0:k0 + 100]]); st.append(a[k0 + 150:][yy[k0 + 150:]])
            det.append(bool(a[yy].any()))
            hit = np.where(a[k0:])[0]
            if len(hit):
                delays.append(hit[0] / 10.0)
        else:
            clean.append(not a.any())
    return dict(auc=auc, rec=np.concatenate(allf).mean(), rec_onset=np.concatenate(on).mean(),
                rec_settled=np.concatenate(st).mean(), det=float(np.mean(det)), clean=float(np.mean(clean)),
                delay=float(np.median(delays)) if delays else np.nan)


def main(fold, which):
    F = flights()
    tr, va, te = splits(F, fold)
    prep = Prep().fit([F[i] for i in tr])
    X = {i: prep(F[i]["E"]) for i in range(len(F))}
    Wf = {i: window_feats(X[i]) for i in range(len(F))}
    Wtr = np.concatenate([Wf[i][::STRIDE] for i in tr]); ytr = np.concatenate([F[i]["y"][::STRIDE] for i in tr])
    mu, sd = Wtr.mean(0), Wtr.std(0) + 1e-3
    Wf = {i: ((w - mu) / sd).astype(np.float32) for i, w in Wf.items()}
    Wtr = ((Wtr - mu) / sd).astype(np.float32)
    A = fit_transition([F[i]["y"] for i in tr]); q0 = np.array([0.9, 0.1])
    Fva, Fte = [F[i] for i in va], [F[i] for i in te]
    out_dir = os.path.join(config.RESULTS, "sweep"); os.makedirs(out_dir, exist_ok=True)
    fn_of = lambda name: os.path.join(out_dir, f"px4_f{fold}_{name}.pkl")
    seed, cache = fold, {}

    def norm(p):
        p = np.maximum(p[:, :NM], 0); return p / np.maximum(p.sum(1, keepdims=True), 1e-12)

    def finish(name, prob, gamma, Te, t_fit):
        Q = [prob(i) for i in te]
        sc = score(Q, Fte, gamma)
        with open(fn_of(name), "wb") as fh:
            pickle.dump(dict(score=sc, gamma=gamma, Te=Te, time=t_fit, fold=fold,
                             Q={F[i]["name"]: q.astype(np.float16) for q, i in zip(Q, te)}), fh)
        print(f"px4 f{fold} {name:11s} auc {sc['auc']*100:5.1f} det {sc['det']*100:5.1f} clean {sc['clean']*100:5.1f} "
              f"rec {sc['rec']*100:5.1f} onset {sc['rec_onset']*100:5.1f} settled {sc['rec_settled']*100:5.1f} "
              f"delay {sc['delay']:.1f} Te {Te} fit {t_fit:.0f}s", flush=True)

    def gamma_of(prob):
        return clean_gamma([prob(i) for i in va], Fva)

    for name in which:
        if os.path.exists(fn_of(name)):
            continue
        t0 = time.time()
        if name in ("GA-AIF", "ACVAEGAN-C", "MLP"):
            key = "mlp" if name == "MLP" else "gen"
            if key not in cache:
                kw = dict(d_adv=0.0, lam_adv=0.0, lam_fm=0.0) if key == "mlp" else {}
                gen = ACVAEGAN(Wtr.shape[1], NM, seed=seed + 1).fit(Wtr, ytr, iters=4000, seed=seed + 1, **kw)
                cache[key] = (lambda Z, g=gen: np.log(g.classify(Z) + 1e-4) + np.log(NM), time.time() - t0)
            ll, t_fit = cache[key]
            if name == "GA-AIF":
                best = None
                for Te in TEMPS:
                    Qv = [run_filter(ll(Wf[i]), A, Te, q0) for i in va]
                    g = clean_gamma(Qv, Fva)
                    v = score(Qv, Fva, g)["rec"]
                    if best is None or v > best[0]:
                        best = (v, Te, g)
                _, Te, gamma = best
                finish(name, lambda i, Te=Te: run_filter(ll(Wf[i]), A, Te, q0), gamma, Te, time.time() - t0)
            else:
                prob = lambda i, ll=ll: np.exp(ll(Wf[i]) - logsumexp(ll(Wf[i]), 1, keepdims=True))
                finish(name, prob, gamma_of(prob), None, t_fit)
        elif name in ("XGB", "RF"):
            m = (BL.XGB() if name == "XGB" else BL.RF()).fit(Wtr, ytr, seed=seed)
            prob = lambda i, m=m: norm(m.proba(Wf[i]))
            finish(name, prob, gamma_of(prob), None, time.time() - t0)
        elif name == "TCN":
            Ws, idx = seq_windows([X[i] for i in tr])
            ys = np.concatenate([F[i]["y"][k] for i, k in zip(tr, idx)])
            m = BL.TCN().fit(Ws, ys, iters=3000, seed=seed)
            prob = lambda i, m=m: norm(m.proba_seq(X[i][None])[0])
            finish(name, prob, gamma_of(prob), None, time.time() - t0)


ROWS = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("MLP", "MLP"),
        ("ACVAEGAN-C", "AC-VAEGAN classifier"), ("GA-AIF", "Passive GA-AIF")]
COLS = [("auc", "Frame AUC"), ("det", "Detected"), ("rec_onset", "First 10 s"), ("rec_settled", "Settled")]


def table():
    """Table S5: mean and standard deviation over the five folds, best value of each column in bold."""
    vals = {}
    for m, _ in ROWS:
        S = [pickle.load(open(f, "rb"))["score"] for f in sorted(glob.glob(os.path.join(config.RESULTS, "sweep", f"px4_f*_{m}.pkl")))]
        vals[m] = [(100 * np.mean([x[k] for x in S]), 100 * np.std([x[k] for x in S])) for k, _ in COLS]
    best = [max(vals[m][j][0] for m, _ in ROWS) for j in range(len(COLS))]
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Passive detection of stealthy GPS spoofing on the PX4 records of \cite{finn2024detecting} (percent, mean and standard deviation over five folds; detected spoofed flights and alarm coverage of the spoofed frames at the threshold that keeps 90\% of the normal validation flights free of alarms)}\label{tab:px4}",
         r"\footnotesize", r"\setlength{\tabcolsep}{1.6pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Alarm coverage} \\",
         r"\cmidrule(l){4-5}",
         r"Method & " + " & ".join(c for _, c in COLS) + r" \\", r"\midrule"]
    for m, label in ROWS:
        cells = []
        for j, (mu, sd) in enumerate(vals[m]):
            t = f"{mu:.1f}"
            cells.append((r"\textbf{" + t + "}" if abs(mu - best[j]) < 0.05 else t) + f"\\sd{{{sd:.1f}}}")
        L.append(label + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(config.PAPER, "tab_px4.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    for m, label in ROWS:
        S = [pickle.load(open(f, "rb"))["score"] for f in sorted(glob.glob(os.path.join(config.RESULTS, "sweep", f"px4_f*_{m}.pkl")))]
        print(f"{label:22s}", "  ".join(f"{mu:5.1f}±{sd:4.1f}" for mu, sd in vals[m]),
              f"alarm-free normal flights {100 * np.mean([x['clean'] for x in S]):.1f}")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(); sys.exit()
    fold = int(sys.argv[1])
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else METHODS
    main(fold, which)
