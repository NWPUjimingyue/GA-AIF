"""Fig. 2: passive and active attribution of reshaped spoofing of A0 in calm air and in turbulence.

Recall of reshaped spoofing of every method at its own operating point (open markers) and at the validation operating
point (filled markers with the standard deviation over five seeds; the threshold of the pair that keeps a drift recall
of 96% on the validation set of the same attacker, condition and spoofer), joined by a thin line. Passive methods with
12 (dark red circles) and 52 (grey squares) red team records, GA-AIF with 12 records (navy diamonds).

Data: results/rev/numbers3.json (step 43) when present, otherwise the recovered values in figures/data/fig_curve.json.
"""
import json
import os

import numpy as np
from matplotlib.lines import Line2D
from figures.style import RES, DATA, plt, COL2, save, NAVY, RED, GRAY

ROWS = [("GA", "r", "GA-AIF, random"), ("GA", "s", "GA-AIF, sine"), ("AIF", None, "Passive GA-AIF"),
        ("ACVAEGAN", None, "AC-VAEGAN cl."), ("MLP", None, "MLP"), ("XGB", None, "XGBoost"), ("RF", None, "RF"),
        ("TCN", None, "TCN"), ("EDL", None, "EDL"), ("TMC", None, "TMC"), ("EKNN", None, "EK-NN")]
PANELS = [("calm", "extrap", "Calm air, compensating"), ("turb", "extrap", "Turbulence, compensating"),
          ("calm", "predict", "Calm air, anticipating"), ("turb", "predict", "Turbulence, anticipating")]
REC = [(12, RED, "o", 0.18), (52, GRAY, "s", -0.18)]


def values(A="A0"):
    """{(cond, mode, row label, records): (own, val, val_sd)} from the pipeline or from the recovered values."""
    p = f"{RES}/rev/numbers3.json"
    out = {}
    if os.path.exists(p):
        N = json.load(open(p)); act, pas = N["active"], N["passive"]
        for cond, mode, _ in PANELS:
            for m, w, lab in ROWS:
                if m == "GA":
                    e = act.get(f"{cond}|{A}|{mode}|{w}")
                    if e:
                        out[(cond, mode, lab, "GA")] = (e["spoof"][0], e["spoof_val"][0], e["spoof_val"][1])
                else:
                    for n, *_ in REC:
                        e = pas.get(f"{m}|{n}|{cond}|{A}|{mode}")
                        if e:
                            out[(cond, mode, lab, str(n))] = (e["spoof"][0], e["spoof_val"][0], e["spoof_val"][1])
        return out
    for k, v in json.load(open(f"{DATA}/fig_curve.json")).items():
        out[tuple(k.split("|"))] = (v["own"], v["val"], v["val_sd"])
    return out


def dumbbell(ax, y, e, col, mk, ms=3.8):
    own, val, sd = e
    ax.plot([own, val], [y, y], color=col, lw=0.7, zorder=2)
    ax.errorbar(val, y, xerr=sd, color=col, lw=0.6, capsize=1.3, zorder=2, ls="none")
    ax.plot(own, y, marker=mk, ms=ms, mfc="white", mec=col, mew=0.8, ls="none", zorder=3)
    ax.plot(val, y, marker=mk, ms=ms, mfc=col, mec=col, mew=0.8, ls="none", zorder=3)


def main():
    V = values()
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2), sharey=True, gridspec_kw=dict(wspace=0.07))
    ys = np.arange(len(ROWS))[::-1].astype(float)
    for ax, (cond, mode, title) in zip(axs, PANELS):
        ax.axhspan(ys[1] - 0.5, ys[0] + 0.5, color="#eef2f8", lw=0, zorder=0)
        for y, (m, w, lab) in zip(ys, ROWS):
            if m == "GA":
                if (cond, mode, lab, "GA") in V:
                    dumbbell(ax, y, V[(cond, mode, lab, "GA")], NAVY, "D", 3.6)
            else:
                for n, col, mk, dy in REC:
                    if (cond, mode, lab, str(n)) in V:
                        dumbbell(ax, y + dy, V[(cond, mode, lab, str(n))], col, mk)
        ax.set_xlim(-3, 103); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel("Recall of reshaped spoofing (%)")
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(ys); axs[0].set_yticklabels([r[2] for r in ROWS]); axs[0].set_ylim(-0.6, len(ROWS) - 0.4)
    h = [Line2D([], [], color=NAVY, marker="D", ms=3.6, lw=0.7), Line2D([], [], color=RED, marker="o", ms=3.8, lw=0.7),
         Line2D([], [], color=GRAY, marker="s", ms=3.8, lw=0.7),
         Line2D([], [], color="0.25", marker="o", ms=3.8, ls="none", mfc="white"),
         Line2D([], [], color="0.25", marker="o", ms=3.8, ls="none")]
    lab = ["GA-AIF, 12 records", "Passive, 12 records", "Passive, 52 records", "Own operating point",
           "Validation operating point"]
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.955), handlelength=2.0, columnspacing=1.6)
    save(fig, "fig_curve", COL2, panels=list(axs))


if __name__ == "__main__":
    main()
