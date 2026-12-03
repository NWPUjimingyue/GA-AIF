"""Fig. S2: mechanism signatures over the evidence blocks (class means standardized by nominal frames).

The cosine similarities of the passive signatures between mechanisms quoted in Section S3 are printed by this script.

Data: results/data_train.pkl and data_probe.pkl (step 3).
"""
import pickle
import numpy as np
from figures.style import RES, plt, save, CM_DET, MECH_SHORT
from matplotlib.colors import LogNorm
from sim.core import CLASSES
from method.assessor import transform, probe_state


def main():
    tr = pickle.load(open(f"{RES}/data_train.pkl", "rb"))
    pr = pickle.load(open(f"{RES}/data_probe.pkl", "rb"))
    X = transform(tr["E"]); lab = tr["labels"]
    nom = X[lab == 0][:, :24]
    mu, sd = nom.mean(0), nom.std(0) + 1e-3
    Z = np.zeros((11, 26))
    for c in range(11):
        m = lab == c
        Z[c, :24] = (X[m][:, :24].mean(0) - mu) / sd
    Xp = transform(pr["E"]); pi = probe_state(pr["probe"]); lp = pr["labels"]
    for ch, p_ in [(24, 1), (25, 2)]:
        ref = Xp[(lp == 0) & (pi == p_)][:, ch]
        for c in range(11):
            sel = (lp == c) & (pi == p_)
            Z[c, ch] = (Xp[sel][:, ch].mean() - ref.mean()) / (ref.std() + 1e-3) if sel.any() else 0
    names = ["Tracking", "Velocity", "Dist. xy", "Dist. z", "Thrust", "Cmd. resp.", "Saturation", "Gyro var.",
             "NIS", "Innov. bias", "C/N$_0$ mean", "C/N$_0$ spread", "Outage", "Acc. bias", "Baro res.",
             "Pkt. loss", "Latency", "SNR", "Det.\u2013radar", "Entropy", "OOD", "Flicker", "Min. range", "Avoid. acc.",
             "Nav. probe", "View probe"]          # channel names of Table S3
    blocks = [("dyn", 0, 5), ("act", 5, 8), ("nav", 8, 15), ("lnk", 15, 18), ("vis", 18, 22), ("saf", 22, 24), ("prb", 24, 26)]
    fig = plt.figure(figsize=(5.19, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[26, 0.55], wspace=0.03, left=0.105, right=0.905, bottom=0.30, top=0.90)
    ax = fig.add_subplot(gs[0]); cax = fig.add_subplot(gs[1])
    A = np.clip(np.abs(Z), 0.05, 50)
    im = ax.imshow(A, cmap=CM_DET, norm=LogNorm(vmin=0.05, vmax=50), aspect="auto"); ax.grid(False)
    for c in range(11):
        for j in range(26):
            if np.abs(Z[c, j]) >= 1.0:
                ax.text(j, c, "+" if Z[c, j] > 0 else "−", ha="center", va="center", fontsize=6.5,
                        color="w" if A[c, j] > 3 else "k")
    ax.set_xticks(np.arange(-0.5, 26, 1), minor=True); ax.set_yticks(np.arange(-0.5, 11, 1), minor=True)
    ax.grid(which="minor", color="w", lw=0.6, ls="-"); ax.tick_params(which="minor", length=0)
    for _, a, b in blocks[1:]:
        ax.axvline(a - 0.5, color="0.25", lw=0.9)
    for b in [0.5, 5.5, 8.5]:
        ax.axhline(b, color="0.25", lw=0.9)
    for nm, a, b in blocks:
        ax.text((a + b - 1) / 2, -0.9, nm, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(26)); ax.set_xticklabels(names, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.set_yticks(range(11)); ax.set_yticklabels(MECH_SHORT, fontsize=6.5)
    cb = fig.colorbar(im, cax=cax); cb.set_label("Mean shift (nominal s.d.)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    # cosine similarity of the passive signatures (24 channels), quoted in the text
    P = Z[1:, :24]; P = P / np.linalg.norm(P, axis=1, keepdims=True); S = P @ P.T
    for i in range(1, 10):
        for j in range(i):
            if abs(S[i, j]) >= 0.2:
                print(f"cosine similarity {MECH_SHORT[i + 1]} / {MECH_SHORT[j + 1]}: {S[i, j]:.2f}")
    save(fig, "fig_signature", 5.19)


if __name__ == "__main__":
    main()
