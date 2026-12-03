"""Sec. S5-C: max-min probe design. (a) Mean of 1 - BC over the delays 0.1 to 0.5 s for the compensating, the
anticipating and the cancelling spoofer, for the sine (S), random probes with holds of 0.1 to 0.3 s (R1 to R3) and
narrow-band probes. (b) Decay rate R_tau(T_h) of the error bound of Theorem 2(ii), Eq. (rate), against the delay for
four hold lengths.

Data: results/rev/design.pkl (step 35, part design).
usage: python -m figures.fig_design
"""
import pickle
import numpy as np
from figures.style import RES, plt, save, C_INF, C_PHY, C_MOD, NAVY, BLUE, LBLUE, GRAY

COL = {"extrap": C_INF, "predict": C_PHY, "opt": C_MOD}
LAB = {"extrap": "Compensating", "predict": "Anticipating", "opt": "Cancelling"}
HATCH = {"extrap": "", "predict": "////", "opt": "...."}


def load(p):
    return pickle.load(open(f"{RES}/{p}", "rb"))


def main():
    """Sec. S5-C: max-min probe design, mean of 1 - BC over the delays 0.1 to 0.5 s for both spoofers."""
    from figures.style import COL2
    d = load("rev/design.pkl")
    names = [("sine", 0.1, "S"), ("random", 0.1, "R1"), ("random", 0.2, "R2"),
             ("random", 0.3, "R3"), ("narrow", 0.2, "N2"), ("narrow", 0.4, "N4")]
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.75), gridspec_kw=dict(wspace=0.28, width_ratios=[1.25, 1]))
    ax = axs[0]
    x = np.arange(len(names)); w = 0.27
    for j, mode in enumerate(("extrap", "predict", "opt")):
        v = [100 * np.mean(1 - np.exp(-d[(k, h, mode)])) for k, h, _ in names]
        ax.bar(x + (j - 1) * w, v, w, color=COL[mode], edgecolor="k", lw=0.4, hatch=HATCH[mode], label=LAB[mode])
    ax.set_xticks(x); ax.set_xticklabels([n for _, _, n in names]); ax.set_xlabel("Probe")
    ax.set_ylim(0, 128); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_ylabel(r"Mean $1-\mathrm{BC}$ (%)")
    ax.legend(loc="upper center", ncol=3, fontsize=6.5, columnspacing=1.0, handlelength=1.6)
    b = axs[1]; taus = np.asarray(d["taus"], float)
    for h, col, mk in ((0.1, NAVY, "o"), (0.2, BLUE, "s"), (0.3, LBLUE, "^"), (0.5, GRAY, "D")):
        b.plot(taus, d["rate"][h], color=col, marker=mk, ms=3.2, lw=1.0, mec="k" if col == LBLUE else col, mew=0.4,
               label=rf"$T_h={h}$ s")
    b.set_yscale("log"); b.set_ylim(1e-3, 3); b.set_xlim(0.08, 0.52); b.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    b.set_xlabel(r"Spoofer delay $\tau$ (s)"); b.set_ylabel(r"Rate $R_\tau(T_h)$ (nats/s)")
    b.legend(loc="lower right", ncol=1, fontsize=6.3, handlelength=1.6)
    save(fig, "fig_design", COL2, panels=list(axs))


if __name__ == "__main__":
    main()
