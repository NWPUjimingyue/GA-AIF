"""Fig. S4: (a) detection rate versus viewpoint and (b) the viewpoint probe statistic, two equal panels and a legend
column.

Data: results/texture_eval.pkl (step 9), data_probe.pkl (step 3).
"""
import pickle
import numpy as np
from figures.style import RES, COL2, save, two_panels_and_legend, C_PHY, C_INT, C_INT2, C_GRY, C_MOD
from matplotlib.patches import Patch
from method.assessor import probe_state


def main():
    T = pickle.load(open(f"{RES}/texture_eval.pkl", "rb"))
    pr = pickle.load(open(f"{RES}/data_probe.pkl", "rb"))
    dh = T["dh"]
    fig, ax, lax = two_panels_and_legend()                  # two equal panels and a legend column
    a = ax[0]
    a.axvspan(0, 1.5, color=C_MOD, alpha=0.10, lw=0)
    a.text(0.75, 1.03, "viewpoint probe", ha="center", fontsize=6.5, color=C_MOD)
    a.plot(dh, T["clean"], color=C_GRY, ls="-", marker="o", ms=3.5, mfc="w", label="clean pillar")
    for c, mk in [(0.09, "s"), (0.06, "D"), (0.03, "v")]:
        a.plot(dh, T[("lowvis", c)], color=C_PHY, ls="--", marker=mk, ms=3, label=f"low visibility, contrast {c:g}")
    a.plot(dh, T[("patch", 0.4)], color=C_INT, ls="-", marker="^", ms=3.5, label="adversarial patch (EOT)")
    a.plot(dh, T[("masq", 10.0)], color=C_INT, ls=":", marker="P", ms=3.5, label="patch with feature matching")
    a.plot(dh, T[("trigger", 0.6)], color=C_INT2, ls="-.", marker="x", ms=3.5, label="backdoor trigger, 0.6 m")
    a.set_xlabel("Altitude offset from cruise (m)"); a.set_ylabel("Detection rate")
    a.set_ylim(-0.02, 1.09); a.set_xlim(-2.05, 2.05)
    # (b) view probe statistic by class, without and with the probe
    pi = probe_state(pr["probe"]); lab = pr["labels"]; E = pr["E"]
    classes = [(0, "Nominal", C_GRY), (5, "Low vis.", C_PHY), (9, "Patch", C_INT), (10, "Backdoor", C_INT2)]
    b = ax[1]
    pos = []; data = []; cols = []
    for i, (c, nm, col) in enumerate(classes):
        for j, p_ in enumerate([0, 2]):
            sel = (lab == c) & (pi == p_) if c else (lab == 0) & (pi == p_) & (pr["cls"][:, None] == 0)
            v = np.arcsinh(E[sel][:, 25] / 0.05)
            data.append(v[np.isfinite(v)]); pos.append(i * 2.6 + j * 1.05); cols.append((col, p_))
    vp = b.violinplot(data, positions=pos, widths=0.9, showextrema=False, showmedians=True)
    for body, (col, p_) in zip(vp["bodies"], cols):
        body.set_facecolor(col); body.set_alpha(0.75 if p_ else 0.3); body.set_edgecolor("k"); body.set_linewidth(0.4)
        if p_:
            body.set_hatch("////")
    vp["cmedians"].set_color("k"); vp["cmedians"].set_linewidth(0.8)
    for x_, v in zip(pos, data):                            # interquartile range as a thin bar inside each violin
        q1, q3 = np.percentile(v, [25, 75])
        b.plot([x_, x_], [q1, q3], color="k", lw=1.6, solid_capstyle="butt", zorder=3)
    b.set_xticks([i * 2.6 + 0.52 for i in range(len(classes))]); b.set_xticklabels([c[1] for c in classes])
    b.set_ylabel(r"$\sinh^{-1}$(statistic / 0.05)")
    b.set_yticks([-2, 0, 2, 4])
    h, l = a.get_legend_handles_labels()
    h += [Patch(facecolor="0.6", alpha=0.3, edgecolor="k", lw=0.4),
          Patch(facecolor="0.6", alpha=0.75, edgecolor="k", lw=0.4, hatch="////")]
    l += ["no probe", "viewpoint probe"]
    lax.legend(h, l, loc="center left", bbox_to_anchor=(0, 0.5), fontsize=6.3, handlelength=2.2, frameon=False,
               borderaxespad=0)
    save(fig, "fig_vision", COL2, panels=ax)


if __name__ == "__main__":
    main()
