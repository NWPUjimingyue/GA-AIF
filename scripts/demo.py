"""Five-minute demonstration of GA-AIF on new closed-loop episodes.

Uses only the pretrained files in ``assets/`` (detector, patches, attacker and a
fitted assessor), so it runs without the full pipeline:

1. one episode of every mechanism on one mission, plus reshaped spoofing
   episodes produced by the trained masquerade attacker;
2. the assessor runs online inside the closed loop, once passively and once with
   expected free energy probing; both runs share every random number, so they
   differ only by the probes;
3. a table of the attributed mechanisms and a figure of the beliefs.

usage: python -m scripts.demo [--assessor scarce_iid+rt] [--kappa 0.5] [--mission 1] [--reshaped 2] [--seed 2026]
"""
import argparse
import time

import numpy as np

import config
from sim import core as C
from method.assessor import EFEPolicy, MECH
from method import metrics as MT
from experiments.common import load_assets, load_pickle, build_specs, load_generator, reshaped_spoofing, NAV, VIEW


def episodes(args, patch):
    """Two batches: one episode of each class on the chosen mission (scripted spoofer), and
    reshaped spoofing from the trained attacker (checkpoint 600) on every mission."""
    sp1 = build_specs(args.seed, {c: 1 for c in range(C.NCLS)}, missions=(args.mission,), patch=patch)
    sp2 = build_specs(args.seed + 1, {6: args.reshaped}, patch=patch)
    sp2 = reshaped_spoofing(sp2, load_generator(600), np.random.default_rng(args.seed + 2), exc=0.0)
    return [(sp1, [C.SHORT[c] for c in sp1["cls"]]), (sp2, ["Spoof*"] * sp2["N"])]


def run(sp, P, O, filt, kappa, mode, seed):
    """Closed-loop run of a batch with the assessor online (mode 'passive' or 'efe')."""
    pol = EFEPolicy(filt, cost=(0.0, kappa, kappa), nav=dict(NAV), view=dict(VIEW), mode=mode, seed=seed)
    pol.reset(sp["N"])
    t0 = time.time()
    o = C.simulate(sp, P, O, policy=pol, rng_seed=seed)
    o["Q"] = np.stack(pol.Q, 1)
    print(f"  {mode:7s} run: {sp['N']} episodes of 40 s simulated in {time.time()-t0:.0f} s")
    return o


def attribution(o):
    """Attributed mechanism of every episode ("-" when the threat never acted)."""
    rows = {r["i"]: r for r in MT.event_attribution(o["Q"], o["labels"], o["cls"], o["grade"])}
    return [C.SHORT[rows[i]["c_hat"]] if i in rows else "-" for i in range(len(o["cls"]))]


def plot(o_p, o_a, ap_, aa_, path):
    """Mechanism beliefs of one reshaped spoofing episode, passive and active (prefers an episode
    that the passive run attributes to drift)."""
    from figures.style import plt, COL2, C_PHY, C_INF, C_MOD
    cand = [j for j in range(len(ap_)) if ap_[j] != "Spoof" and aa_[j] == "Spoof"] or list(range(len(ap_)))
    i = cand[0]
    t = np.arange(o_p["Q"].shape[1]) * C.DTF
    fig, ax = plt.subplots(2, 1, figsize=(COL2 * 0.6, 3.2), sharex=True, gridspec_kw=dict(hspace=0.15))
    for a, o, title in ((ax[0], o_p, "passive"), (ax[1], o_a, "active")):
        qm = o["Q"][i] @ MECH
        on = o["labels"][i] == 6
        a.fill_between(t, 0, 1, where=on, color="0.9", step="mid", lw=0, label="spoofing active")
        if (o["probe"][i] > 0).any():
            a.fill_between(t, 0, 1, where=o["probe"][i] > 0, facecolor="none", edgecolor=C_MOD, hatch="////", lw=0,
                           step="mid", label="probe")
        a.plot(t, qm[:, 6], color=C_INF, lw=1.3, label="spoofing")
        a.plot(t, qm[:, 4], color=C_PHY, lw=1.3, ls="--", label="drift")
        a.plot(t, qm[:, 0], color="0.4", lw=0.9, ls=":", label="nominal")
        a.set_ylim(0, 1.02); a.set_ylabel(f"Belief ({title})")
    h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
    hl = dict(zip(l0 + l1, h0 + h1))
    fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    ax[1].set_xlabel("Time (s)")
    fig.subplots_adjust(top=0.88)
    fig.savefig(path, dpi=200)
    print(f"  belief trajectories of a reshaped spoofing episode saved to {path}")


def main():
    """Run the demonstration."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--assessor", default="scarce_iid+rt", help="fitted assessor (scarce_iid or scarce_iid+rt)")
    ap.add_argument("--kappa", type=float, default=0.5, help="probe cost in nats")
    ap.add_argument("--mission", type=int, default=1, help="0 straight, 1 zigzag, 2 arc, 3 multiharmonic")
    ap.add_argument("--reshaped", type=int, default=2, help="reshaped spoofing episodes per mission")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    P, O, patch = load_assets(band=0.4)
    A = load_pickle(f"assessor_{args.assessor}.pkl")
    print(f"GA-AIF demo: assessor {args.assessor}, kappa = {args.kappa} nats")
    batches = []
    for k, (sp, names) in enumerate(episodes(args, patch)):
        o_p = run(sp, P, O, A["filt"], args.kappa, "passive", args.seed + 10 * k)
        o_a = run(sp, P, O, A["filt"], args.kappa, "efe", args.seed + 10 * k)
        batches.append((sp, names, o_p, o_a, attribution(o_p), attribution(o_a)))
    print()
    print(f"{'true':>7} {'domain':>13} {'passive':>8} {'active':>8} {'probing':>8}")
    for sp, names, o_p, o_a, ap_, aa_ in batches:
        for i, n in enumerate(names):
            c = sp["cls"][i]
            print(f"{n:>7} {C.DOMAINS[C.DOMAIN_OF[c]]:>13} {ap_[i]:>8} {aa_[i]:>8} {100 * (o_a['probe'][i] > 0).mean():7.1f}%")
    sp, names, o_p, o_a, ap_, aa_ = batches[1]
    print(f"\nreshaped spoofing (Spoof*) attributed to spoofing: passive {sum(x == 'Spoof' for x in ap_)}/{len(ap_)}, "
          f"active {sum(x == 'Spoof' for x in aa_)}/{len(aa_)}")
    config.PREVIEW.mkdir(parents=True, exist_ok=True)
    plot(o_p, o_a, ap_, aa_, config.PREVIEW / "demo_beliefs.png")


if __name__ == "__main__":
    main()
