"""Step 16: parameter sensitivity and robustness of active GA-AIF (first seed; Fig. S11, Table S11).

Parts (first argument, comma separated):
    kappa   probe cost kappa in {0.1, ..., 1.5} on the masquerade and test sets   (Fig. S11(a), (b))
    level   information gain over the states instead of the mechanisms, first seed
            (cross-check of ablation M9 of Table III, which comes from step 14; not plotted)
    nmc     Monte Carlo size of the information gain in {8, 16, 48, 128}         (Fig. S11(d))
    temp    evidence temperature T in {1, ..., 16} of the passive filter        (Fig. S11(c))
    ckpt    reshaped spoofing from attacker checkpoints 150 to 1500              (Table S11, top)
    delay   scripted and reshaped spoofers with delays outside [0.1, 0.5] s      (Table S11, bottom)

usage: python -m experiments.s16_sensitivity_robustness kappa,level,nmc,temp,ckpt,delay

Outputs: results/further/<part>.pkl        Runtime: about 6 h for all parts
"""
import sys
import time

import numpy as np

from method.assessor import EFEPolicy, Filter
from experiments.common import (load, load_pickle, save_pickle, evaluate, load_assets, run, build_specs, load_generator,
                                reshaped_spoofing, NAV, VIEW)


class Context:
    """Assets and the two assessors of the first seed (with and without the red team)."""

    def __init__(self):
        self.P, self.O, self.patch = load_assets(band=0.4)
        self.A_RT = load_pickle("assessor_scarce_iid+rt.pkl")
        self.A_0 = load_pickle("assessor_scarce_iid.pkl")


def active(cx, spec, filt, seed, kap, level="mechanism", nmc=48):
    """Closed-loop run with expected free energy probing."""
    pol = EFEPolicy(filt, cost=(0.0, kap, kap), nav=dict(NAV), view=dict(VIEW), seed=seed, nmc=nmc, level=level)
    t0 = time.time()
    o = run(spec, cx.P, cx.O, seed, policy=pol, chunk=1000)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32); o["wall"] = time.time() - t0
    return o


def summ(o, gamma, Q=None):
    """Scores, probing time and per-mechanism recall (rec_<c>) of a run."""
    Q = o["Q"] if Q is None else Q
    sc, rows = evaluate(Q, o, np.arange(len(o["cls"])), gamma)
    out = dict(score=sc, rows=rows)
    if "probe" in o:
        out.update(probe_frac=float((o["probe"] > 0).mean()), ep_probed=float((o["probe"] > 0).any(1).mean()),
                   minsep=np.asarray(o["minsep"]).copy())
    for c in (4, 6, 9, 10, 5):
        r = [x for x in rows if x["c"] == c]
        if r:
            out[f"rec_{c}"] = float(np.mean([x["c_hat"] == c for x in r]))
    return out


def spoof_spec(cx, seed, ckpt, reps=12, tau=None, scripted=False):
    """Spoofing episodes from attacker checkpoint ``ckpt`` (or scripted), optionally with delays in ``tau``."""
    sp = build_specs(seed, {6: reps}, patch=cx.patch)
    rng = np.random.default_rng(seed + 1)
    if tau is not None:
        sp["tau"] = rng.uniform(tau[0], tau[1], sp["N"])
    if not scripted:
        sp = reshaped_spoofing(sp, load_generator(ckpt), rng, exc=0.0)
    return sp


def part_kappa(cx, ms, te):
    """Probe cost sweep."""
    f_rt, g_rt = cx.A_RT["filt"], cx.A_RT["gamma"]
    out = {}
    for kap in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5):
        out[("masq", kap)] = summ(active(cx, ms["spec"], f_rt, 77000, kap), g_rt)
        out[("test", kap)] = summ(active(cx, te["spec"], f_rt, 44000, kap), g_rt)
        print(f"kappa {kap}: masq spoof {out[('masq', kap)]['rec_6']:.2f} drift {out[('masq', kap)]['rec_4']:.2f} probe {out[('masq', kap)]['probe_frac']:.3f} | test mechF1 {out[('test', kap)]['score']['mech_f1']:.3f} probe {out[('test', kap)]['probe_frac']:.3f}", flush=True)
        save_pickle(out, "further/kappa.pkl")


def part_level(cx, ms, te):
    """Information gain over states versus mechanisms."""
    f_rt, g_rt = cx.A_RT["filt"], cx.A_RT["gamma"]
    out = {}
    for lev in ("state", "mechanism"):
        out[("masq", lev)] = summ(active(cx, ms["spec"], f_rt, 77000, 0.5, level=lev), g_rt)
        out[("test", lev)] = summ(active(cx, te["spec"], f_rt, 44000, 0.5, level=lev), g_rt)
        print(f"level {lev}: masq spoof {out[('masq', lev)]['rec_6']:.2f} probe {out[('masq', lev)]['probe_frac']:.3f} | test mechF1 {out[('test', lev)]['score']['mech_f1']:.3f} probe {out[('test', lev)]['probe_frac']:.3f}", flush=True)
    save_pickle(out, "further/level.pkl")


def part_nmc(cx, ms, te):
    """Monte Carlo size of the information gain."""
    f_rt, g_rt = cx.A_RT["filt"], cx.A_RT["gamma"]
    out = {}
    for nmc in (8, 16, 48, 128):
        o = active(cx, ms["spec"], f_rt, 77000, 0.5, nmc=nmc)
        out[nmc] = summ(o, g_rt); out[nmc]["wall"] = o["wall"]
        print(f"nmc {nmc}: masq spoof {out[nmc]['rec_6']:.2f} probe {out[nmc]['probe_frac']:.3f} wall {o['wall']:.0f}s", flush=True)
    save_pickle(out, "further/nmc.pkl")


def part_temp(cx, ms, te):
    """Evidence temperature of the passive filter."""
    out = {}
    for key, A in (("rt", cx.A_RT), ("base", cx.A_0)):
        f = A["filt"]
        for T in (1.0, 2.0, 4.0, 8.0, 16.0):
            ff = Filter(f.em, f.A, f.std_main, f.std_probe, Te=T)
            out[(key, "test", T)] = summ(te, A["gamma"], Q=ff.run(te["E"])[0])
            out[(key, "masq", T)] = summ(ms, A["gamma"], Q=ff.run(ms["E"])[0])
            print(f"temp {key} T={T}: test mechF1 {out[(key, 'test', T)]['score']['mech_f1']:.3f} presF1 {out[(key, 'test', T)]['score']['pres_f1']:.3f} masq spoof {out[(key, 'masq', T)]['rec_6']:.2f}", flush=True)
    save_pickle(out, "further/temp.pkl")


def part_ckpt(cx, ms, te):
    """Reshaped spoofing from attacker checkpoints not used by the red team."""
    f_rt, g_rt, A_0 = cx.A_RT["filt"], cx.A_RT["gamma"], cx.A_0
    out = {}
    for ck in (150, 300, 600, 1000, 1500):
        sp = spoof_spec(cx, 500 + ck, ck)
        d = run(sp, cx.P, cx.O, 500000 + ck)
        out[(ck, "passive")] = summ(d, g_rt, Q=f_rt.run(d["E"])[0])
        out[(ck, "passive_base")] = summ(d, A_0["gamma"], Q=A_0["filt"].run(d["E"])[0])
        out[(ck, "active")] = summ(active(cx, sp, f_rt, 500000 + ck, 0.5), g_rt)
        out[(ck, "active_base")] = summ(active(cx, sp, A_0["filt"], 500000 + ck, 0.5), A_0["gamma"])
        print(f"ckpt {ck}: passive {out[(ck, 'passive')]['rec_6']:.2f} active {out[(ck, 'active')]['rec_6']:.2f} probe {out[(ck, 'active')]['probe_frac']:.3f} | no RT passive {out[(ck, 'passive_base')]['rec_6']:.2f} active {out[(ck, 'active_base')]['rec_6']:.2f}", flush=True)
        save_pickle(out, "further/ckpt.pkl")


def part_delay(cx, ms, te):
    """Spoofers with delays outside the training range."""
    f_rt, g_rt = cx.A_RT["filt"], cx.A_RT["gamma"]
    out = {}
    for rng_ in ((0.1, 0.5), (0.5, 0.8), (0.8, 1.2)):
        for kind in ("gan", "scripted"):
            sp = spoof_spec(cx, 900 + int(10 * rng_[1]), 600, tau=rng_, scripted=(kind == "scripted"))
            seed = 900000 + int(100 * rng_[1]) + (kind == "scripted")
            d = run(sp, cx.P, cx.O, seed)
            out[(rng_, kind, "passive")] = summ(d, g_rt, Q=f_rt.run(d["E"])[0])
            out[(rng_, kind, "active")] = summ(active(cx, sp, f_rt, seed, 0.5), g_rt)
            print(f"delay {rng_} {kind}: passive {out[(rng_, kind, 'passive')]['rec_6']:.2f} active {out[(rng_, kind, 'active')]['rec_6']:.2f} probe {out[(rng_, kind, 'active')]['probe_frac']:.3f}", flush=True)
            save_pickle(out, "further/delay.pkl")


PARTS = dict(kappa=part_kappa, level=part_level, nmc=part_nmc, temp=part_temp, ckpt=part_ckpt, delay=part_delay)


def main(parts):
    """Run the selected parts."""
    cx = Context()
    ms, te = load("masq"), load("test")
    for p in parts:
        PARTS[p](cx, ms, te)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else list(PARTS))
