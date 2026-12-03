"""Fig. 3: parts of GA-AIF and probe selection in turbulence (set of A0, five seeds).

(a) Ablations with the random probe: recall against the compensating (dark red) and the anticipating spoofer (light
    blue) and drift recall (diamonds).
(b) Trigger rules with the random probe against the probing time of nominal episodes (filled markers for the
    compensating, open markers for the anticipating spoofer).

The mean balanced accuracy on the set of two confusable pairs and the cost of probing (probing time by episode type,
change of the smallest clearance, time to attribution) are quoted in Section V-D from the same summary.

Data: the closed-loop runs of step 42 (results/rev/r3<part>_s<seed>.pkl) summarized in figures/data/fig_active.json.
"""
import json

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figures.style import DATA, LANG, plt, COL2, save, grid, equal_row, NAVY, LBLUE, RED

MK = {"Drift named": "D", "Threshold rule": "h", "Random": "o", "Periodic": "s", "Alarm": "v", "Entropy": "^",
      "Benign cause named": "P", "Expected free energy": "*"}


def main():
    A = json.load(open(f"{DATA}/fig_active.json"))
    fig = plt.figure(figsize=(COL2, 1.92))
    gs = grid(fig, 1, 2, top=0.36)                                  # two panels of equal size, as in Fig. 5
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    # (a) ablations
    a = ax[0]; Ab = A["ablation"]; n = len(Ab["rows"]); y = np.arange(n)[::-1]; h = 0.36
    c = np.array(Ab["comp"]); t = np.array(Ab["antic"])
    a.barh(y + h / 2, c[:, 0], h, xerr=c[:, 1], color=RED, edgecolor=RED, lw=0.5, error_kw=dict(lw=0.5, capsize=1.0))
    a.barh(y - h / 2, t[:, 0], h, xerr=t[:, 1], color=LBLUE, edgecolor=NAVY, lw=0.5, error_kw=dict(lw=0.5, capsize=1.0))
    a.plot(Ab["drift"], y, ls="none", marker="D", ms=3.0, mfc="white", mec="k", mew=0.6)
    a.set_yticks(y); a.set_yticklabels(Ab["rows"], fontsize=5.6 if LANG == "zh" else 6.6); a.tick_params(axis="y", length=0)
    a.set_xlim(0, 104); a.set_ylim(-0.7, n - 0.3); a.set_xlabel("Recall (%)")
    a.legend([Patch(color=RED), Patch(facecolor=LBLUE, edgecolor=NAVY, lw=0.5),
              Line2D([], [], ls="none", marker="D", ms=3.0, mfc="white", mec="k")],
             ["Compensating", "Anticipating", "Drift"], loc="lower center", ncol=3,
             bbox_to_anchor=(0.42, 0.995), fontsize=6.5, handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)

    # (b) trigger rules, one confusable pair
    b = ax[1]; T = A["triggers"]
    dodge = {"Drift named": -0.8, "Threshold rule": 0.8, "Periodic": -0.6, "Alarm": 0.6}     # coincident probing times
    for i, rule in enumerate(T["rules"]):
        x = T["probe_nom"][i] + dodge.get(rule, 0.0); ms = 6.2 if rule == "Expected free energy" else 3.8
        for v, filled in ((T["comp"][i], True), (T["antic"][i], False)):
            col = RED if filled else NAVY
            b.errorbar(x, v[0], yerr=v[1], color=col, lw=0.6, capsize=1.2, ls="none", zorder=2)
            b.plot(x, v[0], marker=MK[rule], ms=ms, mfc=col if filled else "white", mec=col, mew=0.7, ls="none", zorder=3)
    b.set_xlim(-2, 50); b.set_ylim(15, 90)
    b.set_xlabel("Probing time, nominal (%)"); b.set_ylabel("Recall of reshaped spoofing (%)")

    rules = ["Expected free energy", "Drift named", "Threshold rule", "Random", "Benign cause named", "Periodic",
             "Alarm", "Entropy"]
    names = {"Expected free energy": "EFE"}
    hh = [Line2D([], [], ls="none", marker=MK[r], ms=5.5 if r.startswith("Exp") else 3.6, mfc="0.35", mec="0.35")
          for r in rules]
    b.legend(hh, [names.get(r, r) for r in rules], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.995),
             fontsize=6.3, handlelength=1.0, columnspacing=0.9, handletextpad=0.3, borderaxespad=0.1)
    save(fig, "fig_active", COL2, panels=ax, after_fit=lambda: equal_row(fig, ax))


if __name__ == "__main__":
    main()
