"""Step 22: table of the validation on real flights (Table IV) and summary numbers.

Reads sweep/real_<regime>_f<fold>_<method>.pkl of step 21 and writes
tab_real.tex into the paper folder: macro-F1 of the mechanism and presence F1 with
all training flights and with four flights per fault mechanism, as mean and standard
deviation over the five folds. The detection delays are printed.
"""
import os
import sys
import pickle
import numpy as np

import config

ROWS = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("InceptionTime", "InceptionTime"),
        ("PatchTST", "PatchTST"), ("TimesNet", "TimesNet"), ("MLP", "MLP"), ("ACVAEGAN-C", "AC-VAEGAN classifier"),
        ("EDL", "EDL"), ("TMC", "TMC"), ("EKNN", "EK-NN"),
        ("GA-AIF-mix", "Passive GA-AIF, mixture"), ("GA-AIF", "Passive GA-AIF"),
        ("GA-AIF-B", "Passive GA-AIF + BR")]
REGIMES = ("full", "scarce")
FOLDS = range(5)


def load(regime, method):
    out = []
    for f in FOLDS:
        fn = os.path.join(config.RESULTS, "sweep", f"real_{regime}_f{f}_{method}.pkl")
        if os.path.exists(fn):
            with open(fn, "rb") as fh:
                out.append(pickle.load(fh))
    return out


def stat(rs, key, scale=100.0):
    v = np.array([r["score"][key] for r in rs], float) * scale
    return (np.nanmean(v), np.nanstd(v)) if len(v) else (np.nan, np.nan)


def table():
    cols = [("full", "mech_f1", 100, 1, max), ("full", "pres_f1", 100, 1, max),
            ("scarce", "mech_f1", 100, 1, max), ("scarce", "pres_f1", 100, 1, max)]
    vals = {m: [stat(load(r, m), k, s) for r, k, s, _, _ in cols] for m, _ in ROWS}
    best, second = [], []                              # bold: best, underline: second best (rounded as printed)
    for j, (_, _, _, nd, op) in enumerate(cols):
        xs = sorted({round(vals[m][j][0], nd) for m, _ in ROWS if np.isfinite(vals[m][j][0])}, reverse=op is max)
        best.append(xs[0] if xs else np.nan); second.append(xs[1] if len(xs) > 1 else np.nan)
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Attribution and detection on the real flights of RflyMAD (percent, mean and standard deviation over five folds; best in bold, second best underlined). PatchTST and TimesNet are run only with all training flights, and BR marks belief reasoning}\label{tab:real}",
             r"\footnotesize", r"\setlength{\tabcolsep}{1.6pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{All training flights} & \multicolumn{2}{c}{Four flights per fault} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Method & Mech. F1 & Presence F1 & Mech. F1 & Presence F1 \\", r"\midrule"]
    for m, label in ROWS:
        cells = []
        for j, (_, _, _, nd, _) in enumerate(cols):
            mu, sd = vals[m][j]
            if not np.isfinite(mu):
                cells.append("--"); continue
            s = f"{mu:.{nd}f}"
            if round(mu, nd) == best[j]:
                s = r"\textbf{" + s + "}"
            elif round(mu, nd) == second[j]:
                s = r"\underline{" + s + "}"
            cells.append(s + f"\\sd{{{sd:.{nd}f}}}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(config.PAPER, "tab_real.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return vals


def hil():
    """Section S4-D: macro-F1 and presence F1 with the hardware-in-the-loop flights added to the real training
    flights (hil, hiln16, hiln8) or replacing them (hilonly), against the real-only regimes."""
    pairs = [("full", "hil"), ("n16", "hiln16"), ("n8", "hiln8"), ("full", "hilonly")]
    for m in ("GA-AIF", "ACVAEGAN-C", "XGB"):
        for a, b in pairs:
            ra, rb = load(a, m), load(b, m)
            if len(ra) < 5 or len(rb) < 5:
                continue
            fa, fb = stat(ra, "mech_f1", 100), stat(rb, "mech_f1", 100)
            pa, pb = stat(ra, "pres_f1", 100), stat(rb, "pres_f1", 100)
            print(f"{m:11s} {a:5s} -> {b:8s} macro-F1 {fa[0]:5.1f} -> {fb[0]:5.1f} ({fb[0] - fa[0]:+5.1f})   "
                  f"presence F1 {pa[0]:5.1f} -> {pb[0]:5.1f} ({pb[0] - pa[0]:+5.1f})")


if __name__ == "__main__":
    if sys.argv[1:] == ["hil"]:
        hil(); sys.exit()
    vals = table()
    for m, label in ROWS:
        d = stat(load("full", m), "delay", 1.0)
        print(f"{label:28s}", "  ".join(f"{mu:6.2f}±{sd:5.2f}" for mu, sd in vals[m]), f"delay {d[0]:.2f}")
