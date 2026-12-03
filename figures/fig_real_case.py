"""Fig. S3: real-flight case studies: four RflyMAD test flights with injected faults, assessed by passive GA-AIF.

Top: standardized evidence of ten logged channels (the inputs of the assessor, standardized on the nominal
training frames of the fold); bottom: mechanism belief stacked as the injected mechanism, the other fault
mechanisms and nominal flight, with the alarm threshold and the first alarm.

Data: real/feat (RflyMAD extraction) and sweep/real_full_f<fold>_GA-AIF.pkl (step 21).
usage: python -m figures.fig_real_case
"""
import os
import pickle

import numpy as np
from matplotlib.patches import Patch

from figures.style import RES, plt, COL2, save, C_PHY, C_INF, C_MOD, CM_EVID, evid_norm, heat_axes
from method.realdata import load, Prep, NAMES
from method.rfly_extract import CHANNELS
from experiments.s21_real_flight import splits

CASES = [("Real-Motor__acce__416_1", "(a) Motor fault"), ("Real-Sensors__acce-acce__434_1", "(b) Accelerometer fault"),
         ("Real-Sensors__velocity-baro__300_1", "(c) Barometer fault"), ("Real-Sensors__acce-GPS__450_1", "(d) GNSS fault")]
SHOW = [("att_err", "attitude error"), ("rate_err", "rate error"), ("mot_spread", "motor spread"),
        ("mot_maxdev", "motor deviation"), ("acc_dev", "accel. deviation"), ("gyr_std", "gyro spread"),
        ("baro_dev", "baro deviation"), ("inn_baro", "baro innovation"), ("inn_gps_pos", "GNSS innovation"),
        ("tr_pos", "position test ratio")]


def case(F, name):
    """Evidence standardized as the assessor sees it, belief, threshold and labels of one test flight."""
    i = [k for k, f in enumerate(F) if f["name"] == name][0]
    for fold in range(5):
        p = f"{RES}/sweep/real_full_f{fold}_GA-AIF.pkl"
        d = pickle.load(open(p, "rb"))
        if name in d["Q"]:
            break
    tr, va, te = splits(F, "full", fold)
    prep = Prep().fit([F[k] for k in tr])
    X = prep(F[i]["E"])[:, [CHANNELS.index(c) for c, _ in SHOW]]
    return X, d["Q"][name], d["gamma"], F[i]["y"], F[i]["mech"]


def main():
    F, _ = load(os.path.join(RES, "real", "feat"))
    data = [case(F, n) for n, _ in CASES]
    fig = plt.figure(figsize=(COL2, 2.42))
    gs = fig.add_gridspec(2, len(CASES), height_ratios=[1.55, 1], hspace=0.12, wspace=0.07,
                          left=0.115, right=0.995, top=0.915, bottom=0.27)
    for j, ((X, Q, g, y, m), (_, title)) in enumerate(zip(data, CASES)):
        t = np.arange(len(y)) * 0.1
        k0 = np.where(y > 0)[0][0]
        a = fig.add_subplot(gs[0, j]); heat_axes(a)
        im = a.imshow(X.T, aspect="auto", cmap=CM_EVID, norm=evid_norm(), interpolation="nearest",
                      extent=[t[0], t[-1] + 0.1, len(SHOW) - 0.5, -0.5])
        a.axvline(t[k0], color="k", lw=0.8, ls=(0, (3, 1.5)))
        a.set_yticks(range(len(SHOW))); a.set_yticklabels([n for _, n in SHOW] if j == 0 else [], fontsize=6.3)
        a.tick_params(axis="y", length=1.5, pad=1.5); a.set_xticklabels([])
        a.set_title(title, loc="left")
        b = fig.add_subplot(gs[1, j]); b.grid(False)
        other = np.clip(1 - Q[:, 0] - Q[:, m], 0, 1)
        b.stackplot(t, Q[:, m], other, Q[:, 0], colors=[C_PHY, C_INF, "#d4d4d4"], lw=0, step="mid", alpha=0.92,
                    labels=["injected mechanism", "other faults", "nominal"])
        b.axhline(g, color="k", lw=0.7, ls=(0, (1, 1)))
        b.axvline(t[k0], color="k", lw=0.8, ls=(0, (3, 1.5)))
        hit = k0 + np.where(1 - Q[k0:, 0] >= g)[0][0]
        b.plot([t[hit]], [1.0], marker="v", color=C_MOD, ms=4.5, clip_on=False, zorder=5)
        b.set_xlim(t[0], t[-1] + 0.1); a.set_xlim(t[0], t[-1] + 0.1)
        b.set_ylim(0, 1); b.set_yticks([0, 1]); b.set_yticklabels(["0", "1"] if j == 0 else [])
        if j == 0:
            b.set_ylabel("Belief", labelpad=1)
        b.set_xlabel("Time since take-off (s)", labelpad=1)
        print(f"{title}: length {t[-1]:.1f}s onset {t[k0]:.1f}s alarm delay {t[hit] - t[k0]:.1f}s "
              f"mean belief in the injected mechanism after onset {Q[k0:, m].mean():.2f}")
    cax = fig.add_axes([0.115, 0.06, 0.2, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-3, 0, 3, 6])
    cb.set_label("Standardized evidence", fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=6.5, length=1.5)
    hd = [Patch(facecolor=C_PHY, label="injected mechanism"), Patch(facecolor=C_INF, label="other faults"),
          Patch(facecolor="#d4d4d4", label="nominal"),
          plt.Line2D([], [], color="k", lw=0.8, ls=(0, (3, 1.5)), label="fault injected"),
          plt.Line2D([], [], color="k", lw=0.7, ls=(0, (1, 1)), label=r"threshold $\gamma$"),
          plt.Line2D([], [], color=C_MOD, marker="v", ls="none", ms=4.5, label="first alarm")]
    fig.legend(handles=hd, loc="lower left", bbox_to_anchor=(0.36, 0.005), ncol=6, fontsize=6.5, handlelength=1.5,
               columnspacing=0.9)
    save(fig, "fig_real_case", width=COL2)


if __name__ == "__main__":
    main()
