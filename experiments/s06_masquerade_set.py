"""Step 6: masquerade test set (reshaped spoofing versus benign drift).

Per mission: 12 episodes of spoofing reshaped by the selected attacker
checkpoint, 12 episodes of benign GNSS drift and 3 nominal episodes, simulated
in the full closed loop with seeds disjoint from all other sets.

Outputs: results/data_masq.pkl (48 + 48 + 12 episodes)        Runtime: about 5 min
"""
import numpy as np
import jax.numpy as jnp

from method import attacker as AT
from experiments.common import load_assets, build_specs, run, attacker_checkpoint, load_generator, save_pickle


def main():
    P, O, patch = load_assets(band=0.4)
    best_it = attacker_checkpoint()
    print("attacker checkpoint", best_it, flush=True)
    gp = load_generator(best_it)
    sp = build_specs(77, {0: 3, 4: 12, 6: 12}, patch=patch)   # per mission: 3 nominal, 12 drift, 12 spoofing
    N = sp["N"]
    rng = np.random.default_rng(78)
    ctx = AT.sample_context(rng, N, exc=0.0)
    ctx["alpha"] = jnp.asarray(np.where(sp["cls"] == 6, sp["alpha"], 0.5))
    ctx["dirn"] = jnp.asarray(np.arctan2(sp["spoof_dir"][:, 1], sp["spoof_dir"][:, 0]))
    b, cn0 = AT.generate(gp, ctx)
    sp["spoof_prof"] = np.asarray(b)
    sp["spoof_cn0"] = np.asarray(cn0)
    print("reshaped spoofer (C/N0 mean, spread, fading, Doppler, position noise, velocity noise):",
          np.asarray(cn0)[sp["cls"] == 6].mean(0).round(3), flush=True)
    out = run(sp, P, O, 77000)
    out["spec"] = sp
    save_pickle(out, "data_masq.pkl")


if __name__ == "__main__":
    main()
