"""Sec. S5-B: masquerade attacker on the surrogate loop, passive ceiling during training and by natural excitation.

The bound drawn in (a) is the right side of Eq. (S1) of Lemma S1, 1 - H_b^{-1}(log 2 - JS), evaluated at the
Jensen-Shannon estimate (V + log 4) / 2 of the better detector.

Data: results/gan_ceiling.pkl (step 5).
"""
import pickle
import numpy as np
from scipy.optimize import brentq
from figures.style import RES, plt, COL2, save, C_MOD, C_INF, C_GRY


def hb(p):
    """Binary entropy in nats."""
    p = min(max(p, 1e-300), 1 - 1e-16)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def ceiling(js):
    """Bound of Lemma S1: 1 - H_b^{-1}(log 2 - JS), with H_b^{-1} the inverse on [0, 1/2]."""
    target = np.log(2) - max(float(js), 0.0)
    if target <= 0:
        return 1.0
    if target >= np.log(2):
        return 0.5
    return 1.0 - brentq(lambda p: hb(p) - target, 1e-300, 0.5)


def main():
    rows = pickle.load(open(f"{RES}/gan_ceiling.pkl", "rb"))
    it_rows = [r for r in rows if r[0] == "iter"]
    ex_rows = [r for r in rows if r[0] == "exc"]
    bound = lambda js: np.array([ceiling(v) for v in np.atleast_1d(js)])

    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.05), gridspec_kw=dict(wspace=0.2, left=0.065, right=0.99, bottom=0.19, top=0.86))
    # (a) along generator training
    for exc, col, mk, lab in [(0.0, C_MOD, "o", "zero excitation"), (None, C_INF, "s", "random excitation")]:
        r = sorted([x for x in it_rows if x[2] == exc], key=lambda x: x[1])
        its = np.array([x[1] for x in r]); best = np.array([max(x[3], x[4]) for x in r]); js = np.array([x[5] for x in r])
        ax[0].plot(its, best, color=col, marker=mk, ls="-", label=f"detector, {lab}")
    ax[0].axvline(600, color="0.35", ls=":", lw=0.8)
    ax[0].annotate("selected checkpoint", xy=(600, 0.905), xytext=(680, 0.75), fontsize=6.5, ha="left",
                   arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.6, mutation_scale=6))
    ax[0].set_xlabel("Generator iteration"); ax[0].set_ylabel("Best detector accuracy")
    ax[0].set_ylim(0.5, 1.012); ax[0].set_title("(a) Passive detection during attacker training", loc="left")
    ax[0].axhline(0.5, color="0.5", lw=0.6)
    ax[0].legend(loc="lower center", fontsize=6.2, ncol=2, columnspacing=0.9, handlelength=1.8, borderaxespad=0.3)
    # (b) by natural excitation
    excs = sorted(set(x[2] for x in ex_rows))
    w = 0.2; x0 = np.arange(len(excs))
    for k, (kind, probed, col, hatch, lab) in enumerate([("scripted", False, C_GRY, "", "scripted, passive"),
                                                          ("gan", False, C_INF, "///", "reshaped, passive"),
                                                          ("gan", True, C_MOD, "xx", "reshaped, probed")]):
        acc = [max(x[4], x[5]) for e in excs for x in ex_rows if x[1] == kind and x[2] == e and x[3] == probed]
        ax[1].bar(x0 + (k - 1) * w, acc, width=w, color=col, alpha=0.85 if hatch else 0.6, hatch=hatch, edgecolor="k", lw=0.4, label=lab)
    ax[1].set_xticks(x0); ax[1].set_xticklabels([f"{e:g}" for e in excs])
    ax[1].set_xlabel("Natural excitation level"); ax[1].set_ylabel("Best detector accuracy")
    ax[1].set_ylim(0.5, 1.09); ax[1].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax[1].set_title("(b) Masquerade and probing", loc="left")
    ax[1].legend(loc="upper center", fontsize=6.5, ncol=3, columnspacing=1.0, handlelength=1.4, borderaxespad=0.25)
    save(fig, "fig_gan")


if __name__ == "__main__":
    main()
