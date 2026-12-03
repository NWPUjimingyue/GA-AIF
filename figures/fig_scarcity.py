"""Fig. S6: attribution and presence against the number of training episodes per scarce mechanism.

Annotated heat maps of the mean over three seeds on the independent protocol; the best method of each
column is framed and bold. (a) Mechanism macro-F1. (b) Presence F1.
Up to 48 episodes only the information and intelligence mechanisms are scarce; at 96 and 192 episodes
(right of the dashed line) every class holds this number of episodes (extended pools of step 3).

Data: results/sweep/<protocol>_n<n>_s<seed>.pkl (step 13).
"""
import pickle, os
import numpy as np
from matplotlib.patches import Rectangle
from figures.style import RES, plt, COL2, save, M_COL, heat_axes, CM_ATTR, CM_DET


def main():
    R = RES
    LEV = [1, 2, 3, 6, 12, 24, 48]; EPS = [4 * n for n in LEV]
    SEP = LEV.index(12) + 0.5                     # beyond this column every class holds the same number of episodes

    def get(proto, n, key, metric):
        v = []
        for s in range(3):
            p = f"{R}/sweep/{proto}_n{n}_s{s}.pkl"
            if os.path.exists(p):
                r = pickle.load(open(p, "rb"))
                if key in r:
                    v.append(r[key]["score"][metric])
        return np.array(v)

    STY = [("RF", "Random forest", M_COL["RF"], "v"), ("TCN", "TCN", M_COL["TCN"], "D"),
           ("MLP", "MLP", M_COL["MLP"], "x"), ("ACVAEGAN", "AC-VAEGAN classifier", M_COL["ACVAEGAN"], "P"),
           ("AIF-GMM", "GA-AIF, mixture", M_COL["GMM"], "s"), ("AIF-MLP", "GA-AIF, MLP", M_COL["AIFMLP"], "^"),
           ("AIF", "GA-AIF, AC-VAEGAN", M_COL["AIF"], "o")]
    M = {m: np.array([[100 * get("iid", n, k, m).mean() for n in LEV] for k, *_ in STY]) for m in ("mech_f1", "pres_f1")}
    S = {m: np.array([[100 * get("iid", n, k, m).std() for n in LEV] for k, *_ in STY]) for m in ("mech_f1", "pres_f1")}

    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.23), gridspec_kw=dict(wspace=0.04))
    for j, (m, title, cmap) in enumerate((("mech_f1", "(a) Mechanism macro-F1 (%)", CM_ATTR), ("pres_f1", "(b) Presence F1 (%)", CM_DET))):
        a = ax[j]; heat_axes(a); Z = M[m]
        lo, hi = Z.min() - 1, Z.max() + 9                     # lighter scale keeps the numbers legible
        a.imshow(Z, cmap=cmap, aspect="auto", vmin=lo, vmax=hi)
        for r in range(Z.shape[0]):                           # one number per cell: the mean over seeds
            for c in range(Z.shape[1]):
                dark_cell = (Z[r, c] - lo) / (hi - lo) > 0.6
                best = np.round(Z[r, c], 1) == np.round(Z[:, c], 1).max()   # ties at the printed precision
                a.text(c, r, f"{Z[r, c]:.1f}", ha="center", va="center", fontsize=7,
                       color="white" if dark_cell else "black", fontweight="bold" if best else "normal")
        for x in np.arange(-0.5, Z.shape[1], 1.0):            # white gaps separate the cells
            a.axvline(x, color="white", lw=1.6)
        for y in np.arange(-0.5, Z.shape[0], 1.0):
            a.axhline(y, color="white", lw=1.6)
        for c in range(Z.shape[1]):
            Zr = np.round(Z[:, c], 1)
            for r in np.where(Zr == Zr.max())[0]:
                a.add_patch(Rectangle((c - 0.44, r - 0.4), 0.88, 0.8, fill=False, edgecolor="k", lw=1.0))
        a.axvline(SEP, color="k", lw=0.9, ls=(0, (3, 2)))
        a.set_xticks(range(len(EPS))); a.set_xticklabels([str(e) for e in EPS])
        a.set_yticks(range(len(STY))); a.set_yticklabels([s[1] for s in STY] if j == 0 else [])
        a.tick_params(length=0)
        a.set_xlabel("Training episodes per scarce class")
        a.set_title(title, loc="left")
        for sp in a.spines.values():
            sp.set_visible(False)
    save(fig, "fig_scarcity")
    print("macro-F1 (rows methods, columns episodes)\n", np.round(M["mech_f1"], 1))
    print("presence F1\n", np.round(M["pres_f1"], 1))
    print("largest standard deviation over seeds", max(S[m].max() for m in S))


if __name__ == "__main__":
    main()
