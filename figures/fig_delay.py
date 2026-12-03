"""Fig. 4: probe separation, attribution error and closed-loop attribution against the spoofer delay and model.

(a) Bhattacharyya distance D_B of Lemma 3 and Theorem 1 for a known spoofer in calm air (lines; compensating, anticipating
    and cancelling spoofer), closed form of Lemma 3 (crosses) and the slope tau^6 of Lemma S2; triangles mark
    zero separation.
(b) Smallest attribution error against the cancelling spoofer with equal prior masses (Theorem 2): sine (dashed),
    mean over the random probe (solid) and the bound of Eq. (peup) (dotted), against the probe duration.
(c) Bhattacharyya coefficient of the outcome: known spoofer (thin lines), generalized likelihood ratio over the
    22 candidates (thick lines), over 33 candidates with the cancelling spoofer (dash-dotted, random probe against the
    cancelling spoofer) and closed loop in calm air (markers, delay bins).
(d) Closed-loop recall of reshaped spoofing by delay bin in turbulence.

The recall against three spoofers outside the candidate set and against the model error of the anticipating spoofer is
quoted in Section V-E from the same summary (fig_delay.json, keys "spoofers" and "model_error").

Data: results/rev/theory3.pkl and theory3x.pkl (step 44, part ext), theory.pkl and error.pkl (step 35); closed-loop values from step 43
(results/rev/numbers3.json) summarized in figures/data/fig_delay.json.
"""
import json
import pickle

import numpy as np
from matplotlib.lines import Line2D
from figures.style import RES, DATA, plt, COL2, save, NAVY, BLUE, RED, GRAY, grid

COL = {"extrap": RED, "predict": NAVY, "opt": BLUE}
MK = {"extrap": "v", "predict": "o", "opt": "D"}
WAVE = {"r": ("random", "-", "o"), "s": ("sine", "--", "s")}


def load(p):
    return pickle.load(open(f"{RES}/{p}", "rb"))


def main():
    th = load("rev/theory3.pkl"); thx = load("rev/theory3x.pkl"); old = load("rev/theory.pkl"); er = load("rev/error.pkl")
    D = json.load(open(f"{DATA}/fig_delay.json"))
    taus = np.asarray(th["taus"], float); cen = np.array(D["bins"])
    fig = plt.figure(figsize=(COL2, 1.92))
    gs = grid(fig, 1, 4, top=0.22)                    # one row of four equal panels, as in Fig. 2
    ax = [fig.add_subplot(gs[0, j]) for j in range(4)]

    # (a) separation of a known spoofer
    a = ax[0]; floor = 1.6e-4
    for mode in ("extrap", "predict", "opt"):
        for w in ("r", "s"):
            kind, ls, mk = WAVE[w]
            v = np.asarray(th[(mode, kind, "DB")], float)
            a.plot(taus, np.where(v > floor, v, np.nan), color=COL[mode], ls=ls, lw=1.0, marker=MK[mode], ms=2.4,
                   markevery=(2, 4), mfc="white" if w == "s" else COL[mode], mew=0.6)
            z = v <= floor
            if z.any():
                a.plot(taus[z], np.full(z.sum(), floor), ls="none", marker="v", ms=3.0, color=COL[mode],
                       mfc="white" if w == "s" else COL[mode], mew=0.6)
    a.plot(old["taus"], old["closed"], ls="none", marker="x", color="k", ms=3.6, mew=0.8)
    tg = np.array([0.1, 0.35]); a.plot(tg, 2e-4 * (tg / 0.1) ** 6, color=GRAY, ls=":", lw=1.0)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-4, 2e3); a.set_xlim(0.017, 0.6)
    a.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5]); a.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    a.xaxis.set_minor_formatter(plt.NullFormatter()); a.set_yticks([1e-4, 1e-2, 1, 1e2])
    a.set_xlabel(r"Spoofer delay $\tau$ (s)"); a.set_ylabel(r"$D_{\mathrm{B}}$ (nats)")
    a.legend([Line2D([], [], ls="none", marker="x", color="k", ms=3.6), Line2D([], [], color=GRAY, ls=":")],
             ["Closed form", r"Slope $\tau^{6}$"], loc="upper left", fontsize=6.5, handlelength=1.4)

    # (b) attribution error against the probe duration (Theorem 2)
    b = ax[1]; durs = np.asarray(er["durs"], float)
    for tau, mk in ((0.2, "o"), (0.3, "^")):
        r = er[tau]; col = BLUE
        b.plot(durs, r["pe_rand_opt"], color=col, ls="-", marker=mk, ms=3.2, lw=1.0)
        b.plot(durs, r["bound_rand_opt"], color=col, ls=":", lw=1.0, marker=mk, ms=2.2, mfc="white", mew=0.5)
        b.plot(durs, r["pe_sine_opt"], color=col, ls="--", marker=mk, ms=3.0, mfc="white", lw=1.0)
    b.set_yscale("log"); b.set_ylim(5e-5, 0.8); b.set_xlim(0, 10.4); b.set_xticks([0, 2, 4, 6, 8, 10])
    b.set_xlabel(r"Probe duration $T_{\mathrm{w}}$ (s)"); b.set_ylabel(r"Attribution error $P_{\mathrm{e}}$")
    b.legend([Line2D([], [], color=BLUE, marker="o", ms=3.2), Line2D([], [], color=BLUE, marker="^", ms=3.2),
              Line2D([], [], color="0.3", ls=":"), Line2D([], [], color="0.3", ls="--")],
             [r"Random, $\tau=0.2$ s", r"Random, $\tau=0.3$ s", "Upper bound", "Sine"], loc="lower left",
             fontsize=6.3, handlelength=1.8)

    # (c) Bhattacharyya coefficient of the outcome
    c = ax[2]
    for mode in ("extrap", "predict"):
        for w in ("r", "s"):
            kind, ls, mk = WAVE[w]
            c.plot(taus, th[(mode, kind, "BC_known")], color=COL[mode], ls=ls, lw=0.55)
            c.plot(taus, th[(mode, kind, "BC_glr")], color=COL[mode], ls=ls, lw=1.5)
            v = D["bc_calm"].get(f"{mode}|{w}")
            if v:
                c.plot(cen, v, ls="none", marker=mk, ms=3.6, color=COL[mode], mfc="white" if w == "s" else COL[mode],
                       mew=0.8)
    c.plot(taus, th[("opt", "random", "BC_known")], color=BLUE, ls="-", lw=0.55)
    c.plot(taus, th[("opt", "random", "BC_glr")], color=BLUE, ls="-", lw=1.5)
    c.plot(taus, thx[("opt", "random", "BC_glr")], color=BLUE, ls="-.", lw=1.5)
    c.set_xlim(0.0, 0.52); c.set_ylim(-0.03, 1.62); c.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    c.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    c.set_xlabel(r"Spoofer delay $\tau$ (s)"); c.set_ylabel("Bhattacharyya coefficient")
    c.legend([Line2D([], [], color="0.3", lw=0.55), Line2D([], [], color="0.3", lw=1.5),
              Line2D([], [], color=BLUE, ls="-.", lw=1.5), Line2D([], [], color="0.3", ls="none", marker="o", ms=3.6)],
             ["Known", "22 candidates", "33 candidates", "Closed loop"],
             loc="upper right", ncol=1, fontsize=6.0, handlelength=1.6, labelspacing=0.25, borderaxespad=0.2)

    # (d) closed-loop recall by delay bin, turbulence
    d = ax[3]
    for mode in ("extrap", "predict"):
        for w in ("r", "s"):
            kind, ls, mk = WAVE[w]
            V = np.array(D["recall_turb"][f"{mode}|{w}"], float)
            d.errorbar(cen, V[:, 0], yerr=V[:, 1], color=COL[mode], ls=ls, marker=mk, ms=3.6, lw=1.0,
                       mfc="white" if w == "s" else COL[mode], capsize=1.3, elinewidth=0.6)
    d.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]); d.set_xlim(0.0, 0.52); d.set_ylim(-4, 104)
    d.set_xlabel(r"Spoofer delay $\tau$ (s)"); d.set_ylabel("Recall of reshaped spoofing (%)")

    h = [Line2D([], [], color=RED, lw=1.2, marker="v", ms=3.0), Line2D([], [], color=NAVY, lw=1.2, marker="o", ms=3.0),
         Line2D([], [], color=BLUE, lw=1.2, marker="D", ms=2.6),
         Line2D([], [], color="0.3", ls="-", marker="o", ms=3.6), Line2D([], [], color="0.3", ls="--", marker="s", ms=3.6,
                                                                          mfc="white")]
    fig.legend(h, ["Compensating spoofer", "Anticipating spoofer", "Cancelling spoofer", "Random probe", "Sine probe"],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.94), handlelength=2.2, columnspacing=1.4)
    save(fig, "fig_delay", COL2, panels=list(ax))


if __name__ == "__main__":
    main()
