"""Step 32: further masquerade attackers for the transfer study of the red team (Section V-C).

Two attackers complement the attacker A0 of step 4 (checkpoint 600):
    A1     trained like A0 from an independent seed (seed 1, 600 iterations),
    A2     the attacker of the next round: it starts from A0 and is trained for 600 more iterations to fool both a fresh
           discriminator and the frozen red team detector that the defender trained on the records of A0.
For A1 and A2 the masquerade set of step 6 is simulated again with the same specifications, seeds and benign
episodes, so only the reshaped spoofing differs. Larger red team pools of A0 and A1 (48 records per mission) feed
the learning curve of step 33.

usage: python -m experiments.s32_attackers train,data
Outputs: results/gan_attacker_s1.pkl, results/gan_attacker_adapt.pkl, results/data_masq_{s1,adapt}.pkl,
         results/data_redteam_big.pkl, results/data_redteam_big_s1.pkl                     Runtime: about 40 min
"""
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

from method import attacker as AT
from experiments.common import (load_assets, build_specs, run, load_generator, load_pickle, save_pickle,
                                reshaped_spoofing)


def gen_of(tag):
    """Generator of attacker A0 ("a0"), A1 ("s1") or A2 ("adapt")."""
    if tag == "a0":
        return load_generator(600)
    G = load_pickle(f"gan_attacker_{tag}.pkl")
    return jax.tree_util.tree_map(jnp.asarray, G["saved"][600])


def part_train():
    t0 = time.time()
    saved, _, hist = AT.train_gan(seed=1, iters=600, B=128, ckpts=(300, 600), exc=0.0)
    save_pickle(dict(saved=saved, hist=hist, mu=np.asarray(AT.FEAT_MU), sd=np.asarray(AT.FEAT_SD)), "gan_attacker_s1.pkl")
    print(f"A1 trained in {time.time() - t0:.0f} s", flush=True)
    G0 = load_pickle("gan_attacker.pkl")
    AT.FEAT_MU, AT.FEAT_SD = jnp.asarray(G0["mu"]), jnp.asarray(G0["sd"])
    gp0 = load_generator(600)
    t0 = time.time()
    d0, _ = AT.train_detector(gp0, seed=5, iters=800)
    acc = dict(red_team_detector_on_A0=AT.detector_accuracy(d0, gp0))
    saved = AT.train_adapted(gp0, d0, seed=6, iters=600)
    gp2 = jax.tree_util.tree_map(jnp.asarray, saved[600])
    acc["red_team_detector_on_A2"] = AT.detector_accuracy(d0, gp2)
    d2, _ = AT.train_detector(gp2, seed=7, iters=800)
    acc["fresh_detector_on_A2"] = AT.detector_accuracy(d2, gp2)
    d1, _ = AT.train_detector(gp0, seed=8, iters=800)
    acc["fresh_detector_on_A0"] = AT.detector_accuracy(d1, gp0)
    print("surrogate detector accuracies", {k: round(v, 3) for k, v in acc.items()}, f"({time.time() - t0:.0f} s)",
          flush=True)
    save_pickle(dict(saved=saved, d0=d0, acc=acc), "gan_attacker_adapt.pkl")


def masq_spec(gp, patch):
    """Specifications of the masquerade set of step 6 with the reshaped spoofing of generator ``gp``."""
    sp = build_specs(77, {0: 3, 4: 12, 6: 12}, patch=patch)
    rng = np.random.default_rng(78)
    ctx = AT.sample_context(rng, sp["N"], exc=0.0)
    ctx["alpha"] = jnp.asarray(np.where(sp["cls"] == 6, sp["alpha"], 0.5))
    ctx["dirn"] = jnp.asarray(np.arctan2(sp["spoof_dir"][:, 1], sp["spoof_dir"][:, 0]))
    b, cn0 = AT.generate(gp, ctx)
    sp["spoof_prof"] = np.asarray(b); sp["spoof_cn0"] = np.asarray(cn0)
    return sp


def part_data():
    P, O, patch = load_assets(band=0.4)
    for tag in ("s1", "adapt"):
        sp = masq_spec(gen_of(tag), patch)
        out = run(sp, P, O, 77000); out["spec"] = sp
        save_pickle(out, f"data_masq_{tag}.pkl")
        print("masquerade set of", tag, sp["N"], flush=True)
    for tag, name, seed in (("a0", "redteam_big", 93), ("s1", "redteam_big_s1", 95)):
        sp = build_specs(seed, {6: 48}, patch=patch)
        sp = reshaped_spoofing(sp, gen_of(tag), np.random.default_rng(seed + 1))
        out = run(sp, P, O, seed * 1000); out["spec"] = sp
        save_pickle(out, f"data_{name}.pkl")
        print(name, sp["N"], flush=True)


if __name__ == "__main__":
    for p in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["train", "data"]):
        dict(train=part_train, data=part_data)[p]()
