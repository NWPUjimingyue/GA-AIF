"""Evidence thumbnails embedded in the TikZ schematics of the threat scene and the framework (Figs. S1 and 1).

Data: results/patches.pkl (step 2), data_test.pkl (step 3), data_masq.pkl (step 6), data_redteam_train.pkl (step 7),
assessor_scarce_iid+rt.pkl (step 10), genq/genq_n2_s0.pkl (step 15).
"""
import os, pickle
import numpy as np

import config
from figures.style import RES, plt, C_PHY, C_INF, C_INT, CM_EVID
from matplotlib.colors import TwoSlopeNorm   # icons: stronger contrast than the colour bar of Fig. S5
from method.assessor import transform, MAIN


def main():
    R = RES
    OUT = str(config.PAPER_FIGS / "thumbs")
    os.makedirs(OUT, exist_ok=True)
    f = pickle.load(open(f"{R}/assessor_scarce_iid+rt.pkl", "rb"))["filt"]
    te = pickle.load(open(f"{R}/data_test.pkl", "rb"))
    ms = pickle.load(open(f"{R}/data_masq.pkl", "rb"))
    rt = pickle.load(open(f"{R}/data_redteam_train.pkl", "rb"))
    Z = lambda d: f.std_main(transform(d["E"])[..., MAIN])
    Zte, Zms, Zrt = Z(te), Z(ms), Z(rt)
    t = np.arange(400) * 0.1
    W, H = 0.95, 0.58


    def frame(ax):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_linewidth(0.5); s.set_color("0.45")


    def trace(name, Zd, d, i, chans, col, ylim=(-4, 9)):
        fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
        c = d["cls"][i]; on = d["labels"][i] == c
        ax.fill_between(t, ylim[0], ylim[1], where=on, color="0.88", lw=0, step="mid")
        for ch, ls in chans:
            ax.plot(t, Zd[i][:, ch], color=col, ls=ls, lw=0.7)
        ax.set_xlim(0, 40); ax.set_ylim(*ylim); frame(ax)
        fig.savefig(f"{OUT}/{name}.pdf", facecolor="white"); plt.close(fig)


    def episodes(d, c, k, seed=0):
        idx = np.where(d["cls"] == c)[0]
        return np.random.default_rng(seed).choice(idx, k, replace=False)


    NAV = [(9, "-"), (11, "--")]
    VIS = [(18, "-"), (20, "--")]
    for j, i in enumerate(episodes(te, 4, 3, 1)):
        trace(f"drift{j}", Zte, te, i, NAV, C_PHY)
    for j, (c, ch, col) in enumerate([(6, NAV, C_INF), (7, [(10, "-"), (12, "--")], C_INF), (9, VIS, C_INT)]):
        trace(f"threat{j}", Zte, te, episodes(te, c, 1, 2)[0], ch, col)
    for j, i in enumerate(episodes(rt, 6, 3, 3)):
        trace(f"redteam{j}", Zrt, rt, i, NAV, C_INF)
    for j, i in enumerate(episodes(ms, 6, 3, 4)):
        trace(f"masq{j}", Zms, ms, i, NAV, C_INF)

    # frames as heat maps (real and synthesized by the AC-VAEGAN, GNSS spoofing grade 2)
    g = pickle.load(open(f"{R}/genq/genq_n2_s0.pkl", "rb"))["samples"][17]
    rng = np.random.default_rng(1)
    for name, M in (("real", g["real"][np.sort(rng.choice(len(g["real"]), 40, replace=False))]),
                    ("syn", g["syn"]["AC-VAEGAN"][:40])):
        fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
        ax.imshow(M.T, aspect="auto", cmap=CM_EVID, norm=TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=3), interpolation="nearest"); frame(ax)
        fig.savefig(f"{OUT}/frames_{name}.pdf", facecolor="white"); plt.close(fig)

    # texture of the adversarial patch as printed on the obstacle of the threat scene
    pat = pickle.load(open(f"{R}/patches.pkl", "rb"))
    fig = plt.figure(figsize=(0.4, 0.4)); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(pat[0.4], cmap="gray", vmin=0, vmax=1, interpolation="nearest"); frame(ax)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    fig.savefig(f"{OUT}/patch_tex.pdf", facecolor="white"); plt.close(fig)
    print("thumbnails written to", OUT, sorted(os.listdir(OUT)))

if __name__ == "__main__":
    main()
