"""Assessor, episodes and offline reference of the software-in-the-loop test.

part assessor   GA-AIF of the code release (assets/assessor_scarce_iid+rt.pkl) with belief reasoning: the
                contextual reliabilities come from passive reference flights of every class and from red team records
                of the masquerade attacker (checkpoint 600), the passive and the full recursion run side by side, and
                the reliability cap holds the confusable pairs (ros/assessor_ros.pkl). The released assessor scores
                the probe channels frame by frame, so the masking of probe windows and the hold of the cap, which
                serve the window outcome of the paper, are not used
part episodes   test episodes: reshaped spoofing of the attacker, drift and nominal flight on the four missions
                (ros/episodes.pkl)
part offline    closed-loop runs of the episodes without ROS 2: one single-vehicle policy per vehicle in one process,
                passive and with probing (ros/offline_<mode>.pkl)

usage: python -m gaaif_ros.prepare assessor,episodes,offline
"""
import sys
import time

import numpy as np

from . import compat
from . import sil

common = compat.patch_common()
from sim import core as C                                   # noqa: E402
from method import evidential as EV                         # noqa: E402
from method import metrics as MT                            # noqa: E402

PAIR_CAP, MIN_SUPPORT = 0.9, 20                            # as experiments.s34_probe_v2
REF_SEED, TEST_SEED, RUN_SEED = 4601, 4602, 4603


def passive_flights(sp, P, O, seed):
    o = C.simulate(sp, P, O, policy=None, rng_seed=seed)
    return dict(E=o["E"], labels=o["labels"], grade=o["grade"], cls=o["cls"], mission=o["mission"], probe=o["probe"])


def part_assessor():
    from experiments.s25_belief_reasoning import trust_context
    P, O, patch = common.load_assets(band=0.4)
    A = common.load_pickle("assessor_scarce_iid+rt.pkl")
    f = A["filt"]
    t0 = time.time()
    va = passive_flights(common.build_specs(REF_SEED, {c: 2 for c in range(C.NCLS)}, patch=patch), P, O, REF_SEED)
    rt_sp = common.build_specs(REF_SEED + 1, {6: 3}, patch=patch)
    rt_sp = common.reshaped_spoofing(rt_sp, common.load_generator(600), np.random.default_rng(REF_SEED + 2), exc=0.0)
    rt = passive_flights(rt_sp, P, O, REF_SEED + 3)
    print(f"reference flights: {len(va['cls'])} scripted, {len(rt['cls'])} red team ({time.time() - t0:.0f} s)")
    ctx = trust_context(f, [(va, np.arange(len(va["cls"]))), (rt, np.arange(len(rt["cls"])))])
    ctx.min_support = MIN_SUPPORT
    fb = EV.TrustedFilter(f, ctx, feedback=False, split=True)
    fb.pair_cap = PAIR_CAP
    Q, _ = fb.run(va["E"], use_probe=True)
    gamma = MT.best_gamma(1 - Q[..., 0], va["labels"])
    import pickle
    with open(sil.ros_dir() / "assessor_ros.pkl", "wb") as fh:
        pickle.dump(dict(filt=fb, gamma=gamma), fh)
    print(f"assessor written, alarm threshold {gamma:.3f}")


def part_episodes():
    P, O, patch = common.load_assets(band=0.4)
    sp = common.build_specs(TEST_SEED, {0: 1, 4: 3, 6: 3}, patch=patch)     # per mission: nominal, drift, spoofing
    sp = common.reshaped_spoofing(sp, common.load_generator(600), np.random.default_rng(TEST_SEED + 1), exc=0.0)
    # vehicles of one batch fly different missions and mechanisms: interleave the episodes
    order = np.lexsort((sp["cls"], sp["mission"]))
    order = np.concatenate([order[j::4] for j in range(4)])
    sp = common.subset_spec(sp, order)
    import pickle
    with open(sil.ros_dir() / "episodes.pkl", "wb") as fh:
        pickle.dump(dict(spec=sp, seed=RUN_SEED), fh)
    print(f"{sp['N']} episodes: classes {np.bincount(sp['cls'])}, missions {np.bincount(sp['mission'])}")


def offline_batch(mode, first, n, P=None, O=None):
    """Offline reference of the vehicles first, ..., first + n - 1, with the noise and policy seeds of the ROS 2 run."""
    if P is None:
        P, O, _ = common.load_assets(band=0.4)
    ep = compat.load(sil.ros_dir() / "episodes.pkl")
    idx = np.arange(first, first + n); seed = ep["seed"] + first
    pols = [sil.make_policy(mode, sil.policy_seed(seed, i), sil.KAPPA) for i in range(n)]
    t0 = time.time()
    pol = sil.MultiPolicy(pols)
    o = C.simulate(sil.batch_spec(ep["spec"], idx), P, O, policy=pol, rng_seed=seed)
    res = {k: o[k] for k in ("E", "labels", "probe", "cls", "grade", "mission", "minsep")}
    res["Q"] = np.stack([np.concatenate(p.Q, 0) for p in pols], 0)
    res["QM"] = np.stack(pol.QM, 1)
    res["wall"] = time.time() - t0
    return res


def offline(mode, n=4):
    """Offline reference of all episodes in batches of n vehicles (ros/offline_<mode>_n<n>.pkl)."""
    P, O, _ = common.load_assets(band=0.4)
    ep = compat.load(sil.ros_dir() / "episodes.pkl")
    out = {}
    for first in range(0, ep["spec"]["N"], n):
        out[first] = offline_batch(mode, first, n, P, O)
        print(f"  offline {mode} vehicles {first}-{first + n - 1}: {out[first]['wall']:.1f} s", flush=True)
    import pickle
    with open(sil.ros_dir() / f"offline_{mode}_n{n}.pkl", "wb") as fh:
        pickle.dump(out, fh)


def attribution(o):
    """Attributed mechanism of every episode (-1 when the threat never acted)."""
    rows = {r["i"]: r for r in MT.event_attribution(o["Q"], o["labels"], o["cls"], o["grade"])}
    return np.array([rows[i]["c_hat"] if i in rows else -1 for i in range(len(o["cls"]))])


def main():
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["assessor", "episodes", "offline"]
    if "assessor" in parts:
        part_assessor()
    if "episodes" in parts:
        part_episodes()
    if "offline" in parts:
        for mode in ("passive", "efe"):
            offline(mode)


if __name__ == "__main__":
    main()
