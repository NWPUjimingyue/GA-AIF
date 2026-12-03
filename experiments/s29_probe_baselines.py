"""Step 29: probing rules without expected free energy, and comparators that see the probes (Fig. 3(d), Sections V-E and S7-K).

GA-AIF with red team and belief reasoning (first seed) keeps its belief filter, its admissibility rules and its two
probes, and only the decision to probe changes:
    efe        expected free energy at kappa in {0.25, 0.5, 0.75} (Algorithm S2)
    random     a probe with probability p per idle and admissible frame, p in {0.001, 0.004, 0.01}
    periodic   a probe every M frames, M in {400, 200}
    entropy    a probe whenever the entropy of the predicted mechanism belief exceeds h in {0.5, 0.7, 0.9} nats
    alarm      a probe whenever the threat alarm is on (rho_k >= gamma)
The navigation probe is chosen whenever it is admissible and the viewpoint probe otherwise. Every rule runs on
the masquerade set and on every second episode of the test set with the noise seeds of step 26.

The second part isolates the probe evidence from the inference of GA-AIF. XGBoost and the AC-VAEGAN classifier
are retrained on the training and probe pools with the two probe channels, and attribute the masquerade episodes
flown under expected free energy (kappa = 0.5) and under random probing with a similar budget (p = 0.004).

usage: python -m experiments.s29_probe_baselines rules,seeing
Outputs: results/stress/rules.pkl, results/stress/seeing.pkl        Runtime: about 2.5 h
"""
import sys

import numpy as np

from method.assessor import EFEPolicy, entropy, MECH, NS, transform, MAIN, PROBE
from method import baselines as BL
from method import metrics as MT
from method.vaegan import ACVAEGAN
from experiments.common import (load, load_pickle, save_pickle, load_assets, run, subset_spec, select_seeded, merge,
                                frame_states, NAV, VIEW, PROTOCOLS)
from experiments.s28_stress_tests import scores

RULES = [("efe", 0.25), ("efe", 0.5), ("efe", 0.75), ("random", 0.001), ("random", 0.004), ("random", 0.01),
         ("periodic", 400), ("periodic", 200), ("entropy", 0.5), ("entropy", 0.7), ("entropy", 0.9), ("alarm", 0)]
SEED_MS, SEED_TE = 77000, 44000


class RulePolicy(EFEPolicy):
    """Same filter, admissibility and probes as GA-AIF; the decision to probe follows ``rule``."""

    def __init__(self, filt, rule, par, gamma, seed):
        super().__init__(filt, cost=(0.0, 0.5, 0.5), nav=dict(NAV), view=dict(VIEW, omega=0.0), seed=seed)
        self.rule, self.par, self.gamma = rule, par, gamma

    def reset(self, N):
        super().reset(N)
        self.phase = self.rng.integers(0, max(int(self.par), 1), N) if self.rule == "periodic" else None

    def __call__(self, k, e_k, pr_k, idle):
        N = e_k.shape[0]
        q = self.f.step(e_k, self.cur_pi(pr_k)); self.Q.append(q)
        cmd = dict(type=np.zeros(N, int), omega=np.zeros(N), amp=np.zeros(N), dur=np.zeros(N))
        rmin = np.exp(e_k[:, 22])
        adm_nav = idle & (rmin > 8.0); adm_view = idle & (rmin > 5.0) & (rmin < 14.0)
        if self.rule == "random":
            go = self.rng.uniform(size=N) < self.par
        elif self.rule == "periodic":
            go = (k + self.phase) % int(self.par) == 0
        elif self.rule == "entropy":
            go = entropy((q @ self.f.A) @ MECH) > self.par
        else:                                                   # alarm
            go = (1.0 - q[:, 0]) >= self.gamma
        nav = go & adm_nav; view = go & ~adm_nav & adm_view
        cmd["type"][nav] = 1; cmd["omega"][nav] = NAV["omega"]; cmd["amp"][nav] = NAV["amp"]; cmd["dur"][nav] = NAV["dur"]
        cmd["type"][view] = 2; cmd["amp"][view] = VIEW["amp"]; cmd["dur"][view] = VIEW["dur"]
        return cmd


def fly(spec, filt, gamma, rule, par, seed, assets):
    """Closed-loop run of one probing rule; returns the simulator outputs with the online beliefs Q."""
    if rule == "efe":
        pol = EFEPolicy(filt, cost=(0.0, par, par), nav=dict(NAV), view=dict(VIEW), seed=seed, nmc=48)
    else:
        pol = RulePolicy(filt, rule, par, gamma, seed)
    o = run(spec, *assets, seed, policy=pol, chunk=1000)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
    return o


def part_rules(assets, te, ms):
    Ab = load_pickle("sweep/assessor_b_iid_s0.pkl"); f, g = Ab["filt_rt"], Ab["gamma_rt"]
    te_sub = subset_spec(te["spec"], np.arange(0, len(te["cls"]), 2))
    out = {}
    for rule, par in RULES:
        o_ms = fly(ms["spec"], f, g, rule, par, SEED_MS, assets)
        o_te = fly(te_sub, f, g, rule, par, SEED_TE, assets)
        out[(rule, par, "masq")] = scores(o_ms["Q"], o_ms, g); out[(rule, par, "test")] = scores(o_te["Q"], o_te, g)
        if (rule, par) in (("efe", 0.5), ("random", 0.004)):
            for key in ("E", "probe", "labels", "cls", "grade"):
                out[(rule, par, "masq")][key] = o_ms[key]
        a, b = out[(rule, par, "masq")], out[(rule, par, "test")]
        print(f"{rule} {par}: masq spoof {a['rec_6']:.2f} drift {a['rec_4']:.2f} probe {a['probe_frac']:.3f} | test F1 "
              f"{b['score']['mech_f1']:.3f} probe {b['probe_frac']:.3f} FA/h {b['fa_per_h']:.1f}", flush=True)
        save_pickle(out, "stress/rules.pkl")


def part_seeing(assets, te, ms):
    """XGBoost and the AC-VAEGAN classifier trained with the probe channels on the training and probe pools."""
    rules = load_pickle("stress/rules.pkl")
    tr, pr, va = load("train"), load("probe"), load("val")
    mis_tr, _ = PROTOCOLS["iid"]
    idx_tr = select_seeded(tr, 2, mis_tr, 0); idx_pr = select_seeded(pr, 1, mis_tr, 0)
    pool = merge(tr, idx_tr, pr, idx_pr)
    idx_va = np.where(np.isin(va["mission"], mis_tr))[0]
    F = BL.window_features(pool["E"]); S = frame_states(pool)
    mu = F.reshape(-1, F.shape[-1]).mean(0); sd = F.reshape(-1, F.shape[-1]).std(0) + 1e-3
    nz = lambda E: (BL.window_features(E) - mu) / sd
    xgb = BL.XGB().fit(((F[:, ::6] - mu) / sd).reshape(-1, F.shape[-1]), S[:, ::6].ravel(), seed=0)
    p_xgb = lambda E: (lambda Z: xgb.proba(Z.reshape(-1, Z.shape[-1])).reshape(Z.shape[:2] + (NS,)))(nz(E))
    X = transform(pool["E"])[..., list(MAIN) + list(PROBE)]
    xm, xs = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-3
    std = lambda E: (transform(E)[..., list(MAIN) + list(PROBE)] - xm) / xs
    gen = ACVAEGAN(X.shape[-1], NS, seed=1).fit(std(pool["E"]).reshape(-1, X.shape[-1]).astype(np.float32), S.ravel(),
                                                iters=4000, seed=1)
    p_gen = lambda E: (lambda Z: gen.classify(Z.reshape(-1, Z.shape[-1]).astype(np.float32)).reshape(Z.shape[:2] + (NS,)))(std(E))
    out = {}
    for name, pf in (("XGB+probe", p_xgb), ("AC-VAEGAN+probe", p_gen)):
        gam = MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va])
        for key in (("efe", 0.5), ("random", 0.004)):
            r = rules[key + ("masq",)]
            d = dict(E=r["E"], labels=r["labels"], cls=r["cls"], grade=r["grade"], minsep=r["minsep"], probe=r["probe"])
            out[(name,) + key] = scores(pf(r["E"]), d, gam)
            print(f"{name} on {key}: spoof {out[(name,) + key]['rec_6']:.2f} drift {out[(name,) + key]['rec_4']:.2f}", flush=True)
        dte = load("test")
        out[(name, "test")] = scores(pf(dte["E"]), dte, gam)
        print(f"{name} test F1 {out[(name, 'test')]['score']['mech_f1']:.3f}", flush=True)
    save_pickle(out, "stress/seeing.pkl")


def main(parts):
    assets = load_assets(band=0.4)[:2]
    te, ms = load("test"), load("masq")
    for p in parts:
        dict(rules=part_rules, seeing=part_seeing)[p](assets, te, ms)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["rules", "seeing"])
