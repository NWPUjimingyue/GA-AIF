"""Fig. 5: ROS 2 software-in-the-loop test of GA-AIF.

(a) Time from the publication of a frame to the arrival of its probe command at the simulator (filled boxes) and
    processing time of the assessor (open boxes) against the number of vehicles on two CPU cores; boxes from the 25th
    to the 75th and whiskers from the 1st to the 99th percentile, with the share of missed frame deadlines above.
(b) Spoofing and drift beliefs of one reshaped spoofing episode with probes in the ROS 2 run (lines) and offline
    (markers), and the spoofing belief of the passive ROS 2 run; threat interval shaded, probe windows as bars.

Data: figures/data/fig_ros.json, written by ``python -m gaaif_ros.analyse`` (ros2/gaaif_ros).
"""
import json

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figures.style import DATA, plt, COL2, save, grid, NAVY, BLUE, LBLUE, RED, GRAY, LGRAY


def main():
    R = json.load(open(f"{DATA}/fig_ros.json"))
    fig = plt.figure(figsize=(COL2, 1.50))
    gs = grid(fig, 1, 2)                              # two panels of equal size, spacing as in Figs. 3 and 4
    b = fig.add_subplot(gs[0]); c = fig.add_subplot(gs[1])

    T = R["timing"]; ns = sorted(int(n) for n in T); xs = np.arange(len(ns))
    for off, key, fc in ((-0.17, "latency", NAVY), (0.17, "compute", "white")):
        st = []
        for n in ns:
            p1, q1, md, q3, p99, _ = T[str(n)][key]
            st.append(dict(whislo=p1, q1=q1, med=md, q3=q3, whishi=p99, fliers=[]))
        bp = b.bxp(st, positions=xs + off, widths=0.3, patch_artist=True, showfliers=False,
                   medianprops=dict(color="white" if fc == NAVY else NAVY, lw=0.9), whiskerprops=dict(lw=0.6, color=NAVY),
                   capprops=dict(lw=0.6, color=NAVY), boxprops=dict(lw=0.6))
        for patch in bp["boxes"]:
            patch.set_facecolor(fc); patch.set_edgecolor(NAVY)
    b.axhline(100, color=RED, ls="--", lw=0.8)
    b.text(-0.45, 104, "frame period", fontsize=6.2, color=RED, va="bottom")
    for x, n in zip(xs, ns):
        b.text(x, 226, f"{T[str(n)]['miss']:.0f}%" if T[str(n)]['miss'] >= 0.5 else "0%", ha="center", fontsize=6.0)
    b.set_xticks(xs); b.set_xticklabels([str(n) for n in ns]); b.tick_params(axis="x", length=0)
    b.set_ylim(0, 250); b.set_xlim(-0.6, len(ns) - 0.4)
    b.set_xlabel("Vehicles on two cores"); b.set_ylabel("Time per frame (ms)")
    b.legend([Patch(facecolor=NAVY, edgecolor=NAVY), Patch(facecolor="white", edgecolor=NAVY, lw=0.6)],
             ["Round trip", "Assessor"], loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=6.3, handlelength=1.1)

    tr = R["trace"]
    if tr:
        t = np.array(tr["t"]); on = np.array(tr["active"]) > 0; pr = np.array(tr["probe"]) > 0
        c.fill_between(t, 0, 1.0, where=on, color="#ececec", lw=0, step="mid")
        c.fill_between(t, 1.03, 1.08, where=pr, color=BLUE, lw=0, step="mid")
        c.plot(t, tr["spoof_ros"], color=NAVY, lw=1.1)
        c.plot(t, tr["drift_ros"], color=RED, lw=1.1)
        c.plot(t, tr["spoof_passive"], color=GRAY, lw=0.9, ls="--")
        sub = slice(5, None, 12)
        c.plot(t[sub], np.array(tr["spoof_off"])[sub], ls="none", marker="o", ms=2.6, mfc="white", mec=NAVY, mew=0.6)
        c.plot(t[sub], np.array(tr["drift_off"])[sub], ls="none", marker="s", ms=2.6, mfc="white", mec=RED, mew=0.6)
        c.set_xlim(0, 40); c.set_ylim(-0.02, 1.42); c.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        c.set_xlabel("Time (s)"); c.set_ylabel("Mechanism belief")
        c.legend([Line2D([], [], color=NAVY, lw=1.1), Line2D([], [], color=RED, lw=1.1),
                  Line2D([], [], color=GRAY, ls="--", lw=0.9), Line2D([], [], ls="none", marker="o", ms=2.6, mfc="white",
                                                                     mec="0.2"),
                  Patch(color=BLUE)], ["Spoofing", "Drift", "Spoofing, passive", "Offline", "Probe"],
                 loc="upper center", ncol=3, fontsize=6.2, handlelength=1.4, columnspacing=0.8)
    save(fig, "fig_ros", COL2, panels=[b, c])


if __name__ == "__main__":
    main()
