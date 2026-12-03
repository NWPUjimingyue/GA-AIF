"""Agreement of the ROS 2 runs with the offline reference, and their timing (ros/sil_summary.pkl).

usage: python -m gaaif_ros.analyse [figure]
"""
import glob
import os
import pickle
import re

import numpy as np

from . import compat
from . import sil
from .prepare import offline_batch, attribution, common


def load_run(path):
    r = compat.load(path); b = compat.load(path.replace(".pkl", "_belief.pkl"))
    r["Q"], r["QM"], r["t_bel"] = b["Q"], b["QM"], b["t"]
    return r


def agreement(r, o):
    """Largest differences of evidence and beliefs, identical probe schedules and attributions."""
    K = o["Q"].shape[1]
    return dict(dE=float(np.abs(r["E"] - o["E"]).max()), dQ=float(np.nanmax(np.abs(r["Q"][:, :K] - o["Q"]))),
                dQM=float(np.nanmax(np.abs(r["QM"][:, :K] - o["QM"]))), probe_same=bool((r["probe"] == o["probe"]).all()),
                att_ros=attribution(dict(Q=r["Q"][:, :K], labels=r["labels"], cls=r["cls"], grade=r["grade"])),
                att_off=attribution(o), cls=r["cls"], n_probe=int(((r["probe"] == 1) & (np.roll(r["probe"], 1, 1) != 1)).sum()))


def timing(r):
    L = r["log"]
    lat = L["rx"] - L["pub"]                                   # evidence published -> command at the simulator
    return dict(latency=lat[np.isfinite(lat)], comp=L["comp"][np.isfinite(L["comp"])],
                to_assessor=(L["recv"] - L["pub"])[np.isfinite(L["recv"])], back=(L["rx"] - L["send"])[np.isfinite(L["rx"])],
                sim=L["sim"][np.isfinite(L["sim"])], late=L["late"][np.isfinite(L["late"])], miss=L["miss"],
                wall=r["wall"], belief_lag=(r["t_bel"][:, :L["pub"].shape[1]] - L["pub"])[np.isfinite(r["t_bel"][:, :L["pub"].shape[1]])])


def main():
    import sys
    if sys.argv[1:] == ["figure"]:                      # figure values only, from ros/sil_summary.pkl
        return dump_figure(compat.load(sil.ros_dir() / "sil_summary.pkl"))
    P, O, _ = common.load_assets(band=0.4)
    out = {}
    for path in sorted(glob.glob(str(sil.ros_dir() / "run_*_n*_f*.pkl"))):
        if path.endswith("_belief.pkl"):
            continue
        m = re.search(r"run_(\w+?)_(\w+?)_n(\d+)_f(\d+)\.pkl", os.path.basename(path))
        clock, mode, n, first = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        r = load_run(path)
        o = offline_batch(mode, first, n, P, O)
        a = agreement(r, o); t = timing(r)
        out[(clock, mode, n, first)] = dict(agree=a, time=t)
        print(f"{clock:8s} {mode:7s} n={n} f={first:2d}: dE {a['dE']:.1e} dQ {a['dQ']:.1e} dQM {a['dQM']:.1e} "
              f"probes same {a['probe_same']} att {list(a['att_ros'])} / {list(a['att_off'])} | latency median "
              f"{1e3 * np.median(t['latency']):.2f} ms, p99 {1e3 * np.percentile(t['latency'], 99):.2f} ms, "
              f"compute median {1e3 * np.median(t['comp']):.2f} ms, max {1e3 * t['comp'].max():.1f} ms, "
              f"missed {100 * t['miss'].mean():.2f}%", flush=True)
    with open(sil.ros_dir() / "sil_summary.pkl", "wb") as fh:
        pickle.dump(out, fh)
    dump_figure(out)


def dump_figure(S):
    """Values of the ROS 2 figure (figures/data/fig_ros.json): timing per number of vehicles, agreement, attribution
    and the beliefs of one reshaped spoofing episode in the ROS 2 runs and offline."""
    import json
    from method.assessor import MECH
    P, O, _ = common.load_assets(band=0.4)
    pct = lambda x: [float(np.percentile(x, q)) * 1e3 for q in (1, 25, 50, 75, 99)] + [float(np.max(x)) * 1e3]
    timing = {}
    for n in sorted({k[2] for k in S if k[1] == "efe"}):
        ks = [k for k in S if k[1] == "efe" and k[2] == n]
        lat = np.concatenate([S[k]["time"]["latency"] for k in ks]); comp = np.concatenate([S[k]["time"]["comp"] for k in ks])
        sim = np.concatenate([S[k]["time"]["sim"] for k in ks]); miss = np.concatenate([S[k]["time"]["miss"].ravel() for k in ks])
        timing[str(n)] = dict(latency=pct(lat), compute=pct(comp), sim=pct(sim), miss=float(miss.mean() * 100),
                              frames=int(miss.size), exact=bool(all(S[k]["agree"]["dQ"] == 0.0 and S[k]["agree"]["probe_same"]
                                                                    for k in ks)))
    att = {}
    for mode in ("passive", "efe"):
        ks = [k for k in S if k[1] == mode and k[2] == 4]
        cls = np.concatenate([S[k]["agree"]["cls"] for k in ks]); a = np.concatenate([S[k]["agree"]["att_ros"] for k in ks])
        att[mode] = {c: float(np.mean(a[cls == c] == (c if c else -1)) * 100) for c in (6, 4, 0)}
        att[mode]["same_as_offline"] = bool(all((S[k]["agree"]["att_ros"] == S[k]["agree"]["att_off"]).all() for k in ks))
    # the reshaped spoofing episode that the passive run attributes to drift and the active run to spoofing with the
    # longest spoofing belief above one half within the threat
    pick, best = None, -1.0
    for k in sorted(k for k in S if k[1] == "efe" and k[2] == 4):
        kp = ("realtime", "passive", 4, k[3])
        if kp not in S:
            continue
        ra = load_run(str(sil.ros_dir() / f"run_realtime_efe_n4_f{k[3]}.pkl"))
        for j, c in enumerate(S[k]["agree"]["cls"]):
            if c == 6 and S[k]["agree"]["att_ros"][j] == 6 and S[kp]["agree"]["att_ros"][j] == 4:
                on = ra["labels"][j] > 0
                frac = float(((ra["Q"][j, :len(on)] @ MECH)[on, 6] > 0.5).mean())
                if frac > best:
                    pick, best = (k, kp, j), frac
    trace = {}
    if pick:
        k, kp, j = pick
        ra = load_run(str(sil.ros_dir() / f"run_realtime_efe_n4_f{k[3]}.pkl"))
        rp = load_run(str(sil.ros_dir() / f"run_realtime_passive_n4_f{k[3]}.pkl"))
        off = offline_batch("efe", k[3], 4, P, O)
        K = ra["labels"].shape[1]
        m_ros = ra["Q"][j, :K] @ MECH; m_off = off["Q"][j] @ MECH; m_pas = rp["Q"][j, :K] @ MECH
        trace = dict(episode=int(k[3] + j), t=(np.arange(K) * 0.1).tolist(), active=(ra["labels"][j] > 0).astype(int).tolist(),
                     probe=ra["probe"][j].astype(int).tolist(), spoof_ros=m_ros[:, 6].tolist(), drift_ros=m_ros[:, 4].tolist(),
                     spoof_off=m_off[:, 6].tolist(), drift_off=m_off[:, 4].tolist(), spoof_passive=m_pas[:, 6].tolist(),
                     drift_passive=m_pas[:, 4].tolist())
    path = os.path.join(compat.ROOT, "figures", "data", "fig_ros.json")
    with open(path, "w") as fh:
        json.dump(dict(timing=timing, attribution=att, trace=trace), fh, indent=1)
    print("figure values written to", path)


if __name__ == "__main__":
    main()
