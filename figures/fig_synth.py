"""Fig. S5: real versus synthetic evidence of scarce states; also the AC-VAEGAN training curves (fig_train, not in the paper).

Data: results/genq/genq_n2_s<seed>.pkl (step 15).
"""
import pickle, glob
import numpy as np
from figures.style import RES, plt, COL2, save, C_MOD, C_INF, C_INT, C_PHY, C_GRY, CM_EVID, evid_norm


def main():
    R = RES
    G = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{R}/genq/genq_n2_s*.pkl"))]
    G = [g for g in G if "history" in g]

    # ---------------------------------------------------------------- training curves
    def curve(key):
        its = np.array([h["it"] for h in G[0]["history"]])
        V = np.array([[h[key] for h in g["history"]] for g in G])
        return its, V.mean(0), V.min(0), V.max(0)

    fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.99), gridspec_kw=dict(wspace=0.32))
    for key, col, ls, mk, lab in (("rec", C_MOD, "-", "o", "reconstruction"), ("kl", C_GRY, "--", "s", "KL divergence")):
        it, m, lo, hi = curve(key)
        ax[0].plot(it, m, color=col, ls=ls, marker=mk, markevery=10, label=lab); ax[0].fill_between(it, lo, hi, color=col, alpha=0.15, lw=0)
    ax[0].set_yscale("symlog", linthresh=10); ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Loss")
    ax[0].set_title("(a) Encoder and decoder", loc="left"); ax[0].legend(loc="upper right", fontsize=6.5)
    for key, col, ls, mk, lab in (("D", C_INF, "-", "o", r"discriminator $\mathcal{L}_D$"), ("adv", C_PHY, "--", "s", "adversarial (generator)"),
                                  ("ac", C_INT, ":", "^", "auxiliary (generator)")):
        it, m, lo, hi = curve(key)
        ax[1].plot(it, m, color=col, ls=ls, marker=mk, markevery=10, label=lab); ax[1].fill_between(it, lo, hi, color=col, alpha=0.15, lw=0)
    ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("Loss"); ax[1].set_ylim(0, 12.5)
    ax[1].set_title("(b) Adversarial game", loc="left"); ax[1].legend(loc="upper right", fontsize=6.5, ncol=1)
    for key, col, ls, mk, lab in (("val_acc", C_MOD, "-", "o", "real validation frames"), ("syn_acc", C_INF, "--", "s", "synthetic frames")):
        it, m, lo, hi = curve(key)
        ax[2].plot(it, 100 * m, color=col, ls=ls, marker=mk, markevery=10, label=lab); ax[2].fill_between(it, 100 * lo, 100 * hi, color=col, alpha=0.15, lw=0)
    ax[2].set_xlabel("Iteration"); ax[2].set_ylabel("State accuracy (%)"); ax[2].set_ylim(0, 100)
    ax[2].set_title("(c) Classifier head", loc="left"); ax[2].legend(loc="lower right", fontsize=6.5)
    save(fig, "fig_train")

    # ---------------------------------------------------------------- real versus synthetic frames
    g = G[0]
    states = [(17, "GNSS spoofing"), (20, "GNSS jamming"), (23, "Link DoS"), (26, "Adversarial patch")]   # grade 2 each
    CH = list(range(24))
    fig = plt.figure(figsize=(COL2, 2.62))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.2], hspace=0.45, wspace=0.2,
                          left=0.075, right=0.905, top=0.93, bottom=0.08)
    rng = np.random.default_rng(1)
    for j, (s, name) in enumerate(states):
        real = g["samples"][s]["real"]; syn = g["samples"][s]["syn"]["AC-VAEGAN"]
        rr = real[np.sort(rng.choice(len(real), 50, replace=False))]; ss = syn[:50]
        for i, (M, lab) in enumerate(((rr, "real"), (ss, "AC-VAEGAN"))):
            a = fig.add_subplot(gs[i, j])
            im = a.imshow(M.T, aspect="auto", cmap=CM_EVID, norm=evid_norm(), interpolation="nearest"); a.grid(False)
            a.set_yticks([0, 5, 8, 15, 18, 22])
            a.set_yticklabels(["dyn", "act", "nav", "lnk", "vis", "saf"] if j == 0 else [], fontsize=6.5)
            a.set_xticks([])
            if i == 0:
                a.set_title(f"({'abcd'[j]}) {name}", loc="left")
            a.set_xlabel(f"{lab} frames", labelpad=1, fontsize=6.5)
        a = fig.add_subplot(gs[2, j])
        for k, col, ls, mk in (("real", "k", "-", None), ("AC-VAEGAN", C_MOD, "--", "o"), ("AC-GAN", C_INF, ":", "s"), ("CVAE", C_PHY, "-.", "^")):
            M = real if k == "real" else g["samples"][s]["syn"][k]
            a.plot(CH, M.mean(0), color=col, ls=ls, marker=mk, ms=2.5, lw=0.9, label=k)
        a.fill_between(CH, real.mean(0) - real.std(0), real.mean(0) + real.std(0), color=C_GRY, alpha=0.2, lw=0)
        a.set_xticks([0, 5, 8, 15, 18, 22]); a.set_xticklabels(["dyn", "act", "nav", "lnk", "vis", "saf"], fontsize=6.5)
        lo_ = min(-4, real.mean(0).min() - 1); hi_ = max(9, real.mean(0).max() + 2)
        a.set_ylim(lo_, hi_ * (1.6 if j == 3 else 1.1))
        if j == 0:
            a.set_ylabel("Frame mean")
        if j == 3:
            a.legend(loc="upper left", fontsize=6.2, ncol=2, handlelength=1.8, columnspacing=0.6, handletextpad=0.4)
    cax = fig.add_axes([0.92, 0.40, 0.01, 0.53]); cb = fig.colorbar(im, cax=cax); cb.set_label("Standardized evidence", fontsize=6.5)
    save(fig, "fig_synth")
    print("seeds", len(G))
    # numbers quoted in Section IV-C
    it, m, _, _ = curve("rec")
    print("reconstruction loss of the seed mean first negative at iteration", int(it[np.argmax(m < 0)]) if (m < 0).any() else None)
    for s, name in states:
        real = g["samples"][s]["real"]; lo_b, hi_b = real.mean(0) - real.std(0), real.mean(0) + real.std(0)
        out = {k: round(100 * float(np.mean((g["samples"][s]["syn"][k].mean(0) < lo_b) | (g["samples"][s]["syn"][k].mean(0) > hi_b))), 1)
               for k in ("AC-VAEGAN", "AC-GAN", "CVAE")}
        print(f"{name}: channel means outside the one standard deviation band of the real frames (%)", out)


if __name__ == "__main__":
    main()
