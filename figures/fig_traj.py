"""Additional figure, not in the paper: a reshaped spoofing and a drift episode of the masquerade set, passive versus active.

Top: navigation probe statistic (Table S3) in the passive and the active run; middle and bottom:
mechanism beliefs of passive and active GA-AIF with the red team, stacked as spoofing, drift, nominal
flight and the other mechanisms.

Data: results/masq_results.pkl (step 12), data_masq.pkl (step 6), active_scarce_iid+rt_masq_0.25_0.5.pkl (step 11).
"""
import pickle
import numpy as np
from figures.style import RES, plt, COL1, save, C_MOD, C_INF, C_PHY, C_GRY
from method.assessor import MECH


def load_runs(R=RES):
    """Passive and active runs of the first seed with the red team on the masquerade set."""
    Mres = pickle.load(open(f"{R}/masq_results.pkl", "rb"))
    P = Mres[("scarce_iid+rt", "passive")]
    A = pickle.load(open(f"{R}/active_scarce_iid+rt_masq_0.25_0.5.pkl", "rb"))["active_k0.5"]
    return P, A


def pick(P, A, c, alt):
    """The most typical episode of class c that the passive assessor attributes to alt and the active one
    to c with at least one probe while the threat acts; ties are broken by how nominal the belief is
    outside the threat interval."""
    cls = A["cls"]; lab = A["labels"]
    rp = {r["i"]: r for r in P["rows"]}; ra = {r["i"]: r for r in A["rows"]}
    QA = A["Q"].astype(float) @ MECH
    best, bi = -1, None
    for i in np.where(cls == c)[0]:
        if rp[i]["c_hat"] != alt or ra[i]["c_hat"] != c:
            continue
        on = lab[i] == c
        if not (A["probe"][i][on] > 0).any():
            continue
        sc = QA[i][~on, 0].mean()
        if sc > best:
            best, bi = sc, i
    return bi


def spoofing_episode(R=RES):
    """Reshaped spoofing episode quoted by experiments.report_numbers."""
    P, A = load_runs(R)
    return pick(P, A, 6, 4)


def main():
    R = RES
    P, A = load_runs(R)
    EP = pickle.load(open(f"{R}/data_masq.pkl", "rb"))["E"]
    cls = A["cls"]; lab = A["labels"]
    rp = {r["i"]: r for r in P["rows"]}; ra = {r["i"]: r for r in A["rows"]}
    QP = P["Q"].astype(float) @ MECH; QA = A["Q"].astype(float) @ MECH

    cases = [(6, 4, "reshaped spoofing"), (4, 4, "benign drift")]
    fig, ax = plt.subplots(3, 2, figsize=(COL1, 3.25), sharex=True, gridspec_kw=dict(hspace=0.14, wspace=0.1, height_ratios=[0.8, 1, 1]))
    t = np.arange(lab.shape[1]) * 0.1
    picked = []
    for col, (c, alt, name) in enumerate(cases):
        i = pick(P, A, c, alt); picked.append(i)
        on = lab[i] == c; pr = A["probe"][i] > 0
        a = ax[0, col]
        a.fill_between(t, 0, 1, where=on, color=C_GRY, alpha=0.15, lw=0, step="mid", transform=a.get_xaxis_transform())
        a.fill_between(t, 0, 1, where=pr, facecolor="none", edgecolor=C_MOD, lw=0, step="mid", hatch="////", transform=a.get_xaxis_transform())
        a.plot(t, EP[i][:, 24], color=C_GRY, lw=0.9, ls="--", label="passive run")
        a.plot(t, A["E"][i][:, 24], color=C_MOD, lw=0.9, label="active run")
        a.set_ylim(0, 1.0); a.set_yticks([0, 0.5, 1.0])
        if col == 0:
            a.set_ylabel("Nav. probe\nstatistic")
        else:
            a.set_yticklabels([])
        a.set_title(f"({'ab'[col]}) {name.capitalize()}", loc="left")
        k0, k1 = np.where(on)[0][[0, -1]]
        for row, (Q, title) in enumerate([(QP, "passive"), (QA, "active")], start=1):
            a = ax[row, col]; a.grid(False)
            # belief composition: spoofing, drift and nominal stacked, the remaining mechanisms on top
            parts = [Q[i][:, 6], Q[i][:, 4], Q[i][:, 0]]
            a.stackplot(t, *parts, 1 - sum(parts), colors=[C_INF, C_PHY, "#d4d4d4", "white"], lw=0, step="mid",
                        labels=["spoofing", "drift", "nominal", "other"], alpha=0.92)
            a.plot(t, 1 - parts[2] - (1 - sum(parts)), color="k", lw=0.35, drawstyle="steps-mid")
            for kk in (k0, k1):
                a.axvline(t[kk], color="k", lw=0.8, ls=(0, (3, 1.5)))
            if row == 2:
                a.fill_between(t, 0, 1, where=pr, facecolor="none", edgecolor="white", lw=0, step="mid", hatch="////")
                a.fill_between(t, 0, 1, where=pr, facecolor="none", edgecolor=C_MOD, lw=0.9, step="mid")
            a.set_ylim(0, 1); a.set_xlim(8, 40); a.set_yticks([0, 0.5, 1.0])
            if col == 0:
                a.set_ylabel(f"Belief, {title}")
            else:
                a.set_yticklabels([])
            if row == 2:
                a.set_xlabel("Time (s)")
    from matplotlib.patches import Patch
    h, l = ax[2, 0].get_legend_handles_labels()
    h[-1] = Patch(facecolor="white", edgecolor="0.5", lw=0.4)
    h0, l0 = ax[0, 0].get_legend_handles_labels()
    hx = [Patch(facecolor=C_GRY, alpha=0.2, lw=0), Patch(facecolor="0.8", edgecolor=C_MOD, hatch="////", lw=0.6),
          plt.Line2D([], [], color="k", lw=0.8, ls=(0, (3, 1.5)))]
    H = h + hx + h0; L = l + ["threat active", "probing", "threat onset, end"] + l0
    order = [0, 1, 2, 3, 4, 6, 5, 7, 8]                     # columns: belief parts | threat | probing and runs
    fig.legend([H[k] for k in order], [L[k] for k in order], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.085), handlelength=1.6, columnspacing=0.8, fontsize=6.3)
    save(fig, "fig_traj")
    print("episodes", picked, [(rp[i]["c_hat"], ra[i]["c_hat"]) for i in picked])


if __name__ == "__main__":
    main()
