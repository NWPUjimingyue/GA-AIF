"""Step 31: in-flight recalibration of the noise levels under model mismatch (Fig. 3(c), Sections V-E and S7-J).

The first 8 s of every episode precede every threat onset. Over these 80 frames, the assessor compares the mean
magnitude of each noise-driven channel of the dynamics, actuation and navigation blocks (CH) with its
typical value in the nominal training episodes of the same mission. The mean magnitude, unlike the median, keeps
its nominal value under heavy-tailed noise of the nominal variance. When the ratio leaves [1/1.5, 1.5], the channel is
rescaled by it from frame 80 on, clipped to [1/4, 4]. The correction is causal and leaves the nominal evidence
almost untouched, while a sensor noise above its modeled level is scaled back to the nominal range.

Passive GA-AIF and GA-AIF with red team and belief reasoning (first seed) are tested with and without the
correction on the conditions of step 28 (same seeds), and the active assessor (kappa = 0.5) on the masquerade and
test sets under the nominal simulator, twice the sensor noise and turbulence of 1 N.

usage: python -m experiments.s31_recalibration passive,active
Outputs: results/stress/recal.pkl
"""
import sys

import numpy as np

from sim import core as C
from method.assessor import EFEPolicy
from experiments.common import load, load_pickle, save_pickle, load_assets, run, NAV, VIEW
from experiments.s28_stress_tests import fly, scores, SEED_TE, SEED_MS

CH = [0, 1, 2, 4, 5, 7, 8, 11, 14]   # noise-driven channels with a nonzero nominal level
K0 = 80
BAND, CLIP = 1.5, 4.0
CONDS = [("nominal", 0), ("noise", 1.5), ("noise", 2.0), ("turb", 1.0), ("tail", 3.0)]


def reference(tr):
    """Mean magnitude of every corrected channel over the first K0 frames, median per mission (nominal training set)."""
    m = np.mean(np.abs(tr["E"][:, :K0, CH]), axis=1)
    return {mis: np.median(m[tr["mission"] == mis], 0) for mis in np.unique(tr["mission"])}


def factors(E0, missions, ref):
    """Correction factors of every episode from its first K0 frames E0 (N, K0, channels)."""
    ep = np.mean(np.abs(E0[..., CH]), axis=1) + 1e-9
    c = np.stack([ref[m] for m in missions]) / ep
    c = np.where(np.abs(np.log(c)) < np.log(BAND), 1.0, np.clip(c, 1 / CLIP, CLIP))
    return c


def recal(E, missions, ref):
    """Recalibrated copy of the evidence E (N, K, channels)."""
    X = np.array(E, dtype=float); c = factors(X[:, :K0], missions, ref)
    X[:, K0:, CH] *= c[:, None, :]
    return X


class RecalPolicy(EFEPolicy):
    """EFE policy that rescales the evidence online with the factors of the first K0 frames."""

    def __init__(self, filt, ref, missions, **kw):
        super().__init__(filt, **kw)
        self.ref, self.mis_all = ref, missions

    def reset(self, N):
        super().reset(N); self.buf = []; self.c = None
        self.mis = self.mis_all[:N]; self.mis_all = self.mis_all[N:]

    def __call__(self, k, e_k, pr_k, idle):
        e = np.array(e_k, dtype=float)
        if k < K0:
            self.buf.append(e.copy())
        else:
            if self.c is None:
                self.c = factors(np.stack(self.buf, 1), self.mis, self.ref)
            e[:, CH] *= self.c
        return super().__call__(k, e, pr_k, idle)


def part_passive(assets, te, ms, ref, out):
    A0 = load_pickle("sweep/assessor_iid_s0.pkl"); Ab = load_pickle("sweep/assessor_b_iid_s0.pkl")
    F = {"Passive GA-AIF": (A0["filt"], A0["gamma"]), "GA-AIF, RT, BR": (Ab["filt_rt"], Ab["gamma_rt"])}
    for cond in CONDS:
        dte = fly(te["spec"], cond, SEED_TE, assets); dms = fly(ms["spec"], cond, SEED_MS, assets)
        for tag, d, spec in (("test", dte, te), ("masq", dms, ms)):
            Er = recal(d["E"], spec["mission"], ref)
            for name, (f, g) in F.items():
                out[(cond, name, tag, "recal")] = scores(f.run(Er, use_probe=True)[0], d, g)
        a, b = out[(cond, "GA-AIF, RT, BR", "test", "recal")], out[(cond, "GA-AIF, RT, BR", "masq", "recal")]
        print(f"{cond} recal RT-BR: test F1 {a['score']['mech_f1']:.3f} FA/h {a['fa_per_h']:.1f} | masq spoof "
              f"{b.get('rec_6', 0):.2f} drift {b.get('rec_4', 0):.2f}", flush=True)
        save_pickle(out, "stress/recal.pkl")


ACTIVE = [("nominal", 0), ("noise", 2.0), ("turb", 1.0)]


def part_active(assets, te, ms, ref, out):
    Ab = load_pickle("sweep/assessor_b_iid_s0.pkl"); f, g = Ab["filt_rt"], Ab["gamma_rt"]
    for cond in ACTIVE:
        if (cond, "test", "active_recal") in out:
            continue
        kw = {} if cond[0] == "nominal" else {cond[0]: cond[1]}
        for tag, spec, seed in (("masq", ms, SEED_MS), ("test", te, SEED_TE)):
            pol = RecalPolicy(f, ref, np.array(spec["mission"]), cost=(0.0, 0.5, 0.5), nav=dict(NAV), view=dict(VIEW),
                              seed=seed, nmc=48)
            with C.shifted(**kw):
                o = run(spec["spec"], *assets, seed, policy=pol, chunk=1000)
            o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
            out[(cond, tag, "active_recal")] = scores(o["Q"], o, g)
        a, b = out[(cond, "masq", "active_recal")], out[(cond, "test", "active_recal")]
        print(f"active recal {cond}: masq spoof {a['rec_6']:.2f} drift {a['rec_4']:.2f} probe {a['probe_frac']:.3f} | "
              f"test F1 {b['score']['mech_f1']:.3f} FA/h {b['fa_per_h']:.1f} probe {b['probe_frac']:.3f}", flush=True)
        save_pickle(out, "stress/recal.pkl")


def main(parts):
    assets = load_assets(band=0.4)[:2]
    te, ms, tr = load("test"), load("masq"), load("train")
    ref = reference(tr)
    try:
        out = load_pickle("stress/recal.pkl")
    except FileNotFoundError:
        out = {}
    for p in parts:
        dict(passive=part_passive, active=part_active)[p](assets, te, ms, ref, out)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["passive", "active"])
