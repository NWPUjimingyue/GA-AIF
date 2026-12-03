"""Step 7: red team records, reshaped spoofing simulated in the full loop for training.

The trained generator (selected checkpoint) produces 6 spoofing episodes per
mission for the training pool and 3 per mission for the probe pool (with random
probes); the scarce regime keeps 2 and 1 of them per mission, that is 8 and 4
records (Section V-A). Seeds are disjoint from the masquerade test set.

Outputs: results/data_redteam_{train,probe}.pkl        Runtime: about 3 min
"""
import numpy as np

from experiments.common import (load_assets, build_specs, run, ScriptedProbes, attacker_checkpoint, load_generator,
                                reshaped_spoofing, save_pickle)


def main():
    P, O, patch = load_assets(band=0.4)
    best_it = attacker_checkpoint()
    print("attacker checkpoint", best_it, flush=True)
    gp = load_generator(best_it)
    for name, seed, reps, pol in [("redteam_train", 91, 6, None), ("redteam_probe", 92, 3, "scripted")]:
        sp = build_specs(seed, {6: reps}, patch=patch)
        sp = reshaped_spoofing(sp, gp, np.random.default_rng(seed + 1))
        out = run(sp, P, O, seed * 1000, policy=ScriptedProbes(seed + 1) if pol else None)
        out["spec"] = sp
        save_pickle(out, f"data_{name}.pkl")
        print(name, sp["N"], flush=True)


if __name__ == "__main__":
    main()
