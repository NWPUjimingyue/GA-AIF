"""Fig. S7: probe decisions of GA-AIF and the check of Theorem 3.

(a) Information gain of the navigation probe against the lower bound of Theorem 3 for the two most probable
    mechanisms, both waveforms (five seeds, turbulent masquerade set of A0); the upper bound IG <= H is checked in the
    numbers of step 43.
(b) One reshaped spoofing episode of the first seed: passive and trusted beliefs, probes and their outcomes.

Data: results/rev/r3dec_{r,s}_s<seed>.pkl (step 42, turbulent masquerade set of A0, compensating spoofer).
"""
import os
import pickle
import numpy as np
from figures.style import RES, COL2, save, two_panels_and_legend, C_MOD, C_INF, C_PHY, C_GRY
from matplotlib.patches import Patch
from method.assessor import MECH

KAPPA = 0.15


def main():
    D, D0 = {}, {}
    for w in ("r", "s"):
        L = [pickle.load(open(f"{RES}/rev/r3dec_{w}_s{s}.pkl", "rb")) for s in range(5)
             if os.path.exists(f"{RES}/rev/r3dec_{w}_s{s}.pkl")]
        D[w] = dict(dec=[x for l in L for x in l["dec"]]); D0[w] = L[0]
    fig, axs, lax = two_panels_and_legend()                 # two equal panels and a legend column
    ax = [None] + axs
    # (a) information gain against the lower bound of Theorem 3 (the upper bound IG <= H holds on every frame)
    for w, col, mk, lab in (("r", C_MOD, "o", "random"), ("s", C_PHY, "^", "sine")):
        d = [x for x in D[w]["dec"] if np.isfinite(x["ig_nav"])]
        B = np.array([x["bound"] for x in d]); IG = np.array([x["ig_nav"] for x in d])
        ax[1].scatter(B, IG, s=4, color=col, marker=mk, alpha=0.5, lw=0, label=f"{lab} probe", rasterized=True)
    ax[1].plot([-0.1, 0.7], [-0.1, 0.7], color="k", lw=0.7, ls="--", label="IG = bound")
    ax[1].axvline(KAPPA, color=C_MOD, lw=0.9, ls=":", label=r"$\kappa_\pi$")
    ax[1].set_xlim(-0.02, 0.4); ax[1].set_ylim(-0.02, 0.45)
    ax[1].set_xlabel("Lower bound of Theorem 3 (nats)"); ax[1].set_ylabel("Information gain (nats)")
    # (b) episode
    R = D0["r"]; cls = R["cls"]; tau = R["tau"]
    def clean(i):                       # first probe after the onset, a visible outcome and a hold until the end
        lab = R["labels"][i]; on = np.where(lab > 0)[0]
        st = np.where(np.diff(np.r_[0, (R["probe"][i] > 0).astype(int)]) == 1)[0]
        qs = (R["Q"][i] @ MECH)[:, 6]
        return len(on) and len(st) and st[0] >= on[0] and qs[on[-1]] > 0.8 and (R["QM"][i] @ MECH)[:on[0], 4].max() < 0.3
    cand = [i for i in range(len(cls)) if cls[i] == 6 and 0.25 <= tau[i] <= 0.45 and clean(i)]
    i = cand[0]
    t = np.arange(R["Q"].shape[1]) * 0.1
    qt = R["Q"][i] @ MECH; qm = R["QM"][i] @ MECH
    lab = R["labels"][i]; on = np.where(lab > 0)[0]
    ax[2].axvspan(t[on[0]], t[on[-1]], color="0.92", lw=0)
    pr = R["probe"][i] > 0
    for s0 in np.where(np.diff(np.r_[0, pr.astype(int)]) == 1)[0]:
        e0 = s0 + np.argmax(~pr[s0:]) if (~pr[s0:]).any() else len(pr)
        ax[2].axvspan(t[s0], t[min(e0, len(t) - 1)], facecolor="none", edgecolor=C_MOD, hatch="////", lw=0)
        ax[2].axvline(t[min(s0 + 60, len(t) - 1)], color=C_MOD, lw=0.8, ls="-")
    ax[2].plot(t, qm[:, 6], color=C_GRY, ls="--", lw=1.0, label="passive belief, spoofing")
    ax[2].plot(t, qt[:, 6], color=C_INF, lw=1.2, label="trusted belief, spoofing")
    ax[2].plot(t, qt[:, 4], color=C_PHY, lw=1.0, ls="-.", label="trusted belief, drift")
    ax[2].set_xlim(0, 40); ax[2].set_ylim(-0.03, 1.03)
    ax[2].set_xlabel("Time (s)"); ax[2].set_ylabel("Mechanism belief")
    h, l = [], []
    for a_ in ax[1:]:
        hh_, ll_ = a_.get_legend_handles_labels(); h += hh_; l += ll_
    h += [Patch(facecolor="0.92", lw=0), Patch(facecolor="none", edgecolor=C_MOD, hatch="////", lw=0)]
    l += ["spoofing interval", "probe window"]
    lax.legend(h, l, loc="center left", bbox_to_anchor=(0, 0.5), fontsize=6.3, markerscale=2.2, handlelength=2.2,
               frameon=False, borderaxespad=0)
    save(fig, "fig_efe", COL2, panels=axs)
    print(f"episode {i}, spoofer delay {tau[i]:.2f} s (quoted in the caption)")


if __name__ == "__main__":
    main()
