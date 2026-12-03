"""Step 3: simulate the closed-loop benchmark (Table S4).

Four disjoint sets with independent seeds, each balanced over the four missions:
    train  12 episodes per class and mission (scarce subsets are drawn later)
    probe   6 episodes per class and mission, with random admissible probes
    val     3 episodes per class and mission
    test    6 episodes per class and mission
Every episode lasts 40 s and yields 400 frames of the 26 evidence channels.

With the argument ``ext``, two further sets with their own seeds extend the
training and probe pools to 48 and 24 episodes per class and mission for the
learning curve beyond 48 episodes per class (Fig. S6):
    train_ext  36 episodes per class and mission
    probe_ext  18 episodes per class and mission, with random admissible probes

Outputs: results/data_{train,probe,val,test}.pkl, with ``ext`` results/data_{train,probe}_ext.pkl
Runtime: about 40 min, with ``ext`` about 80 min
"""
import sys
import time

from sim import core as C
from experiments.common import load_assets, build_specs, run, ScriptedProbes, save_pickle

SETS = {   # name: (seed, episodes per class and mission, probing)
    "train": (11, 12, None),
    "probe": (22, 6, "scripted"),
    "val": (33, 3, None),
    "test": (44, 6, None),
}
SETS_EXT = {
    "train_ext": (55, 36, None),
    "probe_ext": (66, 18, "scripted"),
}


def main(sets=SETS):
    P, O, patch = load_assets(band=0.4)
    t0 = time.time()
    for name, (seed, reps, pol) in sets.items():
        sp = build_specs(seed, {c: reps for c in range(C.NCLS)}, patch=patch)
        policy = ScriptedProbes(seed + 1) if pol == "scripted" else None
        print(f"set {name}: {sp['N']} episodes", flush=True)
        out = run(sp, P, O, seed * 1000, policy=policy)
        out["spec"] = sp
        save_pickle(out, f"data_{name}.pkl")
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(SETS_EXT if sys.argv[1:] == ["ext"] else SETS)
