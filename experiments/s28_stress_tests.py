"""Step 28: stress tests under model mismatch (Fig. 3, Figs. S12 and S13, Sections V-E and S7-J).

The assessors and comparators of the first seed (independent protocol, scarce regime of Table I) are trained on
the nominal simulator and then tested, without retraining or retuning, on the test and masquerade sets flown
under five kinds of model mismatch (sim.core.SHIFT), each at three levels:

    tail    Student-t sensor noise with the nominal variance, 10, 5 and 3 degrees of freedom
    noise   sensor noise standard deviations x1.25, x1.5 and x2, unknown to the navigation filter
    corr    correlation times of the colored GNSS errors x2, x5 and x10 at the nominal variance
    turb    background turbulence of time-varying intensity with 1-cos gusts on every episode, 0.25, 0.5 and 1 N
    gain    guidance gains x0.85, x0.7 and x0.55, i.e. a loop bandwidth unknown to the probe design

All conditions reuse the episode specifications and the noise seeds of the nominal run, so every comparison is
paired. Alarm thresholds stay at their nominal values selected on the validation set.

Parts:
    passive   passive runs of all conditions; scores of passive GA-AIF, GA-AIF with red team and belief
              reasoning, the AC-VAEGAN classifier, XGBoost, the random forest, the TCN, EDL and TMC
    active    GA-AIF with red team, belief reasoning and probing (kappa = 0.5) under the nominal simulator
              and the strongest level of every mismatch

usage: python -m experiments.s28_stress_tests passive,active
Outputs: results/stress/passive.pkl, results/stress/active.pkl          Runtime: about 2 h
"""
import sys
import time

import numpy as np

from sim import core as C
from method import baselines as BL
from method import metrics as MT
from method import evidential as EV
from method.assessor import transform, MAIN, NS
from experiments.common import (load, load_pickle, save_pickle, load_assets, run, select_seeded, prep, classifier_Q,
                                evaluate, frame_states, PROTOCOLS)
from experiments.s14_red_team_runs import active

FACTORS = {"tail": (10.0, 5.0, 3.0), "noise": (1.25, 1.5, 2.0), "corr": (2.0, 5.0, 10.0),
           "turb": (0.25, 0.5, 1.0), "gain": (0.85, 0.7, 0.55)}
CONDS = [("nominal", 0)] + [(f, v) for f, vs in FACTORS.items() for v in vs]
STRONG = [("nominal", 0)] + [(f, vs[-1]) for f, vs in FACTORS.items()]
SEED_TE, SEED_MS = 610000, 620000


def fly(spec, cond, seed, assets, policy=None):
    """Simulate a specification under condition ``cond`` = (factor, level)."""
    kw = {} if cond[0] == "nominal" else {cond[0]: cond[1]}
    with C.shifted(**kw):
        return run(spec, *assets, seed, policy=policy, chunk=400)


def alarm_stats(P, d, gamma):
    """False alarms per flight hour and detection delays of the alarm P >= gamma.

    A false alarm is a rising edge of the alarm in a frame free of threats, i.e. in a nominal episode or before
    the onset of the threat; the threat-free flight time is the number of such frames times the frame period.
    """
    a = P >= gamma; lab, cls = d["labels"], d["cls"]
    free = np.ones_like(a)
    for i in range(len(cls)):
        if cls[i] > 0:
            on = np.where(lab[i] == cls[i])[0]
            free[i, (on[0] if len(on) else a.shape[1]):] = False
    rise = a & ~np.concatenate([np.zeros((a.shape[0], 1), bool), a[:, :-1]], 1)
    hours = free.sum() * C.DTF / 3600.0
    dl, missed = MT.detection_delays(P, lab, cls, gamma)
    return dict(fa_per_h=float((rise & free).sum() / hours), hours=hours, delays=dl, missed=missed,
                fa_nominal_ep=float(a[cls == 0].any(1).mean()))


def scores(Q, d, gamma):
    """Attribution scores, recalls per mechanism and alarm statistics of beliefs Q on dataset d; ``P`` keeps the
    threat presence of every frame (float16) for the operating characteristics of Fig. S13."""
    sc, rows = evaluate(Q, d, np.arange(len(d["cls"])), gamma)
    out = dict(score=sc, **alarm_stats(1 - Q[..., 0], d, gamma), P=(1 - Q[..., 0]).astype(np.float16))
    for c in range(1, 11):
        r = [x for x in rows if x["c"] == c]
        if r:
            out[f"rec_{c}"] = float(np.mean([x["c_hat"] == c for x in r]))
    if "probe" in d:
        out["probe_frac"] = float((d["probe"] > 0).mean())
    out["minsep"] = np.asarray(d["minsep"]).copy()
    return out


class Methods:
    """Trained assessors and comparators of the first seed; ``beliefs(name, E)`` returns frame-wise beliefs."""

    def __init__(self, seed=0):
        tr, pr, va = load("train"), load("probe"), load("val")
        mis_tr, _ = PROTOCOLS["iid"]
        idx_tr = select_seeded(tr, 2, mis_tr, seed); idx_pr = select_seeded(pr, 1, mis_tr, seed)
        idx_va = np.where(np.isin(va["mission"], mis_tr))[0]
        A0 = load_pickle(f"sweep/assessor_iid_s{seed}.pkl"); Ab = load_pickle(f"sweep/assessor_b_iid_s{seed}.pkl")
        self.f = {"Passive GA-AIF": A0["filt"], "GA-AIF, RT, BR": Ab["filt_rt"]}
        self.gamma = {"Passive GA-AIF": A0["gamma"], "GA-AIF, RT, BR": Ab["gamma_rt"]}
        self.prob = {}
        gen, std = A0["filt"].em.gen, A0["filt"].std_main
        self.prob["AC-VAEGAN"] = lambda E: classifier_Q(gen, std, E)
        # window comparators (same pool, features and stride as step 13)
        Ftr = BL.window_features(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
        mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0); sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-3
        nz = lambda E: (BL.window_features(E) - mu) / sd
        Xf = ((Ftr[:, ::6] - mu) / sd).reshape(-1, Ftr.shape[-1]); yf = Str[:, ::6].ravel()
        for name in ("XGB", "RF"):
            m = (BL.XGB() if name == "XGB" else BL.RF()).fit(Xf, yf, seed=seed)
            self.prob[name] = (lambda E, m=m: (lambda F: m.proba(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2] + (NS,)))(nz(E)))
        Xs = (Ftr[..., :26] - mu[:26]) / sd[:26]
        nn_, kk = np.meshgrid(np.arange(Xs.shape[0]), np.arange(0, Xs.shape[1], 3), indexing="ij")
        m = BL.TCN().fit(BL.LazyWindows(Xs, nn_.ravel(), kk.ravel()), Str[nn_.ravel(), kk.ravel()], iters=3000, seed=seed)
        self.prob["TCN"] = lambda E, m=m: m.proba_seq(nz(E)[..., :26])
        # evidential comparators on the standardized frames of GA-AIF (hyperparameters selected in step 25)
        P = prep(tr, pr, idx_tr, idx_pr)
        for name, make in (("EDL", lambda: EV.EDL(NS)), ("TMC", lambda: EV.TMC(NS, [list(b) for b in BL_BLOCKS()]))):
            mm = make().fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1, act="softplus", lam_max=0.1)
            self.prob[name] = (lambda E, mm=mm: (lambda X: mm.opinion(X.reshape(-1, X.shape[-1]))[0].reshape(X.shape[:2] + (NS,)))(
                P["std_m"](transform(E)[..., MAIN]).astype(np.float32)))
        for name, pf in self.prob.items():
            self.gamma[name] = MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va])
        self.names = ["XGB", "RF", "TCN", "AC-VAEGAN", "EDL", "TMC", "Passive GA-AIF", "GA-AIF, RT, BR"]

    def beliefs(self, name, E):
        if name in self.f:
            return self.f[name].run(E, use_probe=True)[0]
        return self.prob[name](E)


def BL_BLOCKS():
    """Evidence blocks of the 24 passive channels (TMC views), as in step 25."""
    from experiments.s25_belief_reasoning import BLOCKS
    return BLOCKS


def part_passive(assets, te, ms):
    t0 = time.time(); M = Methods(); print(f"methods trained in {time.time()-t0:.0f}s", flush=True)
    out = dict(gamma=M.gamma, labels=dict(test=te["labels"], masq=ms["labels"]), cls=dict(test=te["cls"], masq=ms["cls"]))
    for cond in CONDS:
        dte = fly(te["spec"], cond, SEED_TE, assets); dms = fly(ms["spec"], cond, SEED_MS, assets)
        for name in M.names:
            out[(cond, name, "test")] = scores(M.beliefs(name, dte["E"]), dte, M.gamma[name])
            out[(cond, name, "masq")] = scores(M.beliefs(name, dms["E"]), dms, M.gamma[name])
        r = {n: out[(cond, n, "test")] for n in M.names}
        print(f"{cond}: " + " | ".join(f"{n} F1 {r[n]['score']['mech_f1']:.3f} FA/h {r[n]['fa_per_h']:.1f} "
                                      f"dl {np.median(r[n]['delays']):.2f} sp {out[(cond, n, 'masq')].get('rec_6', 0):.2f}"
                                      for n in M.names), flush=True)
        save_pickle(out, "stress/passive.pkl")


def part_active(assets, te, ms):
    Ab = load_pickle("sweep/assessor_b_iid_s0.pkl"); f, g = Ab["filt_rt"], Ab["gamma_rt"]
    out = {}
    for cond in STRONG:
        kw = {} if cond[0] == "nominal" else {cond[0]: cond[1]}
        with C.shifted(**kw):
            o_ms = active(ms["spec"], f, SEED_MS, 0.5, assets)
            o_te = active(te["spec"], f, SEED_TE, 0.5, assets)
        out[(cond, "masq")] = scores(o_ms["Q"], o_ms, g); out[(cond, "test")] = scores(o_te["Q"], o_te, g)
        a, b = out[(cond, "masq")], out[(cond, "test")]
        print(f"active {cond}: masq spoof {a['rec_6']:.2f} drift {a['rec_4']:.2f} probe {a['probe_frac']:.3f} | test F1 "
              f"{b['score']['mech_f1']:.3f} FA/h {b['fa_per_h']:.1f} probe {b['probe_frac']:.3f}", flush=True)
        save_pickle(out, "stress/active.pkl")


def main(parts):
    assets = load_assets(band=0.4)[:2]
    te, ms = load("test"), load("masq")
    for p in parts:
        dict(passive=part_passive, active=part_active)[p](assets, te, ms)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["passive", "active"])
