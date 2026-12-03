"""Step 34: random probes against anticipating spoofers (stage 2; Figs. 3 and 4, Table II).

The simulator runs in the attack mode of :class:`sim.core.attacking`: the spoofer tracks the vehicle with the delay
tau of its specification and either extrapolates the delayed state (``extrap``) or also predicts the closed-loop
response to the probe commands it has observed (``predict``); the navigation probe statistic also correlates the
innovations with the response templates of the probe commands at the candidate delays.

part data     probe pools with random admissible probes, sine (``s``) or random (``r``) waveform, spoofer mode drawn
              per episode:  data_probe_v2{s,r}.pkl, data_redteam_probe_v2{s,r}.pkl
part fit      per seed: the passive part of the red team assessor of step 14 with the probe factor refitted on the
              pool of the waveform, probe weight 1/W and probe mean shift:  rev/assessor_v2{s,r}_s<seed>.pkl
part active   per seed: closed-loop expected free energy probing on the masquerade sets of A0, A1, A2 with both
              spoofer modes, on the test set, and over the delay sweep:  rev/v2_s<seed>.pkl

usage: python -m experiments.s34_probe_v2 data
       python -m experiments.s34_probe_v2 fit 0,1,2,3,4
       python -m experiments.s34_probe_v2 active 0,1,2,3,4
"""
import os
import sys
import time

import numpy as np

import config
from sim import core as C
from method.assessor import (HybridEmission, Filter, MAIN, PROBE, NS, transform, probe_state, EFEPolicy, STATE_CLS,
                             ProbeOutcome)
from method import metrics as MT
from method import evidential as EV
from experiments.common import (load_assets, build_specs, run, ScriptedProbes, attacker_checkpoint, load_generator,
                                reshaped_spoofing, save_pickle, load_pickle, load, merge, select_seeded, prep,
                                frame_states, evaluate, subset_spec, NAV, NAV_R, VIEW, PROTOCOLS)

WAVES = {"s": NAV, "r": NAV_R}
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
COOL = 2.9                       # pause after a probe (s): the window of its statistic closes before the next probe
PRUNE = 0.0                      # predicted state mass below which a state leaves the outcome model of the information gain
PAIR_CAP = 0.9                   # reliability cap of the confusable pairs (Section III-E)
MIN_SUPPORT = 20                 # reference frames of a state needed for its reliability (10% of the 200 neighbours)


def mixed_modes(sp, seed):
    """Spoofer mode per episode: extrapolating or predicting with equal probability."""
    sp["spoof_mode"] = np.random.default_rng(seed).integers(0, 2, sp["N"])
    return sp


def part_data():
    P, O, patch = load_assets(band=0.4)
    gp = load_generator(attacker_checkpoint())
    for w, nav in WAVES.items():
        sp = mixed_modes(build_specs(22, {c: 6 for c in range(C.NCLS)}, patch=patch), 2201)
        with C.attacking(mode="extrap"):
            out = run(sp, P, O, 22 * 1000, policy=ScriptedProbes(23, nav=nav))
        out["spec"] = sp; save_pickle(out, f"data_probe_v2{w}.pkl"); print("probe", w, sp["N"], flush=True)
        sp = build_specs(92, {6: 3}, patch=patch)
        sp = mixed_modes(reshaped_spoofing(sp, gp, np.random.default_rng(93)), 9201)
        with C.attacking(mode="extrap"):
            out = run(sp, P, O, 92 * 1000, policy=ScriptedProbes(93, nav=nav))
        out["spec"] = sp; save_pickle(out, f"data_redteam_probe_v2{w}.pkl"); print("redteam probe", w, sp["N"], flush=True)


def probe_shift(prm, std_m):
    """Mean shift (3, n_main) of the standardized passive channels of nominal frames under each probe state."""
    X = std_m(transform(prm["E"])[..., MAIN]); S = frame_states(prm); PI = probe_state(prm["probe"])
    base = X[(S == 0) & (PI == 0)].mean(0); sh = np.zeros((3, len(MAIN)))
    for p in (1, 2):
        m = (S == 0) & (PI == p)
        if m.sum() > 50:
            sh[p] = X[m].mean(0) - base
    return sh


def tie_probe(em):
    """Structural independence of the probe factor: the navigation statistic (without and under a navigation probe)
    does not depend on the mechanisms that act only on the camera, and the viewpoint statistic depends only on them,
    so these factors equal the nominal ones."""
    vis = np.isin(STATE_CLS, C.VISION_CLASSES)
    for s in range(1, NS):
        for p in ((0, 1) if vis[s] else (2,)):
            em.probe[(p, s)] = em.probe[(p, 0)]
    em.__dict__.pop("_pa", None)


def fit_v2(seed, w, data):
    """Red team assessor of step 14 with the probe factor of waveform w."""
    tr, va, rtt, pr2, rtp2 = data
    mis, _ = PROTOCOLS["iid"]
    idx_va = np.where(np.isin(va["mission"], mis))[0]
    # red team: 2 passive records per mission as in step 14; all 3 probe records per mission enter the probe factor
    j_t, j_p = select_seeded(rtt, 2, mis, seed), np.where(np.isin(rtp2["mission"], mis))[0]
    trm = merge(tr, select_seeded(tr, 2, mis, seed), rtt, j_t)
    prm = merge(pr2, select_seeded(pr2, 1, mis, seed), rtp2, j_p)
    P = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    tie_probe(P["em"])
    base = load_pickle(f"sweep/assessor_rt_iid_s{seed}.pkl")["filt"]
    em = HybridEmission(base.em.gen, np.exp(base.em.lprior), P["em"])
    sh = probe_shift(prm, base.std_main)
    Xp = P["std_p"](transform(prm["E"])[..., PROBE]); out = ProbeOutcome(min_win=3, var_floor=0.25).fit(Xp, frame_states(prm), probe_state(prm["probe"]))
    best = None
    for T in (1.0, 2.0, 4.0):
        f = Filter(em, base.A, base.std_main, P["std_p"], Te=T); f.probe_shift = sh; f.outcome = out
        Q, _ = f.run(va["E"][idx_va], use_probe=True)
        sc = MT.summarize_events(MT.event_attribution(Q, va["labels"][idx_va], va["cls"][idx_va], va["grade"][idx_va]))
        g = MT.best_gamma(1 - Q[..., 0], va["labels"][idx_va])
        s = sc["mech_f1"] + 0.5 * MT.presence(1 - Q[..., 0], va["labels"][idx_va], g)[2]
        if best is None or s > best[0]:
            best = (s, f, g)
    f = best[1]
    # belief reasoning: reliabilities from the validation frames and the red team records not used for training
    from experiments.s25_belief_reasoning import trust_context
    hold_t = np.setdiff1d(np.where(np.isin(rtt["mission"], mis))[0], j_t)
    ctx = trust_context(f, [(va, idx_va), (rtt, hold_t)]); ctx.min_support = MIN_SUPPORT
    fb = EV.TrustedFilter(f, ctx, feedback=False, split=True); fb.pair_cap = PAIR_CAP
    Qv, _ = fb.run(va["E"][idx_va], use_probe=True)
    gb = MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va])
    return dict(filt=f, gamma=best[2], filt_b=fb, gamma_b=gb)


def part_fit(seeds):
    tr, va, rtt = load("train"), load("val"), load("redteam_train")
    for w in WAVES:
        pr2, rtp2 = load(f"probe_v2{w}"), load(f"redteam_probe_v2{w}")
        for seed in seeds:
            name = f"rev/assessor_v2{w}_s{seed}.pkl"
            if os.path.exists(os.path.join(config.RESULTS, name)):
                continue
            a = fit_v2(seed, w, (tr, va, rtt, pr2, rtp2)); save_pickle(a, name)
            print(f"fit wave {w} seed {seed}: Te {a['filt'].Te} gamma {a['gamma']:.3f}", flush=True)


STRESS = (("tail", 3.0), ("noise", 2.0), ("corr", 10.0), ("turb", 1.0), ("gain", 0.55))   # strongest mismatches of step 28


def active(spec, filt, seed, kap, assets, nav, mode, tau=None, idx=None, nmc=48, prune=PRUNE, shift=None):
    """Closed-loop run with expected free energy probing at cost kap against spoofer ``mode``."""
    P_, O_ = assets
    sub = subset_spec(spec, idx) if idx is not None else dict(spec)
    pol = EFEPolicy(filt, cost=(0.0, kap, kap), nav=dict(nav), view=dict(VIEW), seed=seed, nmc=nmc, outcomes="window", prune=prune,
                    cool=COOL)
    kw = dict(mode=mode) if tau is None else dict(mode=mode, tau=tau)
    with C.attacking(**kw), C.shifted(**(dict([shift]) if shift else {})):
        o = C_run(sub, P_, O_, seed, pol)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
    return o


def C_run(sub, P_, O_, seed, pol):
    sub = {k: v for k, v in sub.items() if k != "spoof_mode"}
    return run(sub, P_, O_, seed, policy=pol, chunk=1000)


def score(o, d, gamma):
    """Episode rows, attribution of the reshaped spoofing and drift, probing cost of a closed-loop run."""
    sc, rows = evaluate(o["Q"], d, np.arange(len(d["cls"])), gamma)
    sp = [r["c_hat"] == 6 for r in rows if r["c"] == 6]; dr = [r["c_hat"] == 4 for r in rows if r["c"] == 4]
    pr = o["probe"]
    return dict(score=sc, rows=rows, spoof=float(np.mean(sp)) if sp else np.nan, drift=float(np.mean(dr)) if dr else np.nan,
                probe_frac=float((pr > 0).mean()), ep_probed=float((pr > 0).any(1).mean()), minsep=o["minsep"].copy(),
                cost={k: o[k].copy() for k in ("probe_energy", "probe_dev", "base_dev", "probe_sep") if k in o})


KAPPA = 0.25                     # default probe cost (nats of mechanism information)


def jobs_of(which):
    """Closed-loop runs: (assessor B = belief reasoning or - = Bayesian, set, waveform, spoofer mode, tau, kappa)."""
    jobs = []
    for w in ("s", "r"):
        if "main" in which:
            for k in ("masq", "masq_s1", "masq_adapt"):
                for mode in ("extrap", "predict"):
                    jobs.append(("B", k, w, mode, None, KAPPA))
            jobs += [("B", "masq", w, "extrap", None, 0.1), ("B", "masq", w, "extrap", None, 0.4),
                     ("-", "masq", w, "extrap", None, KAPPA), ("B", "test", w, "extrap", None, KAPPA),
                     ("B0", "masq_s1", w, "extrap", None, KAPPA)]
        if "tau" in which:
            for tau in TAUS:
                for mode in ("extrap", "predict"):
                    jobs.append(("B", "masq", w, mode, tau, KAPPA))
        if "stress" in which:
            for sh in STRESS:
                jobs.append(("B", "masq", w, "extrap", None, KAPPA, sh))
    return jobs


def part_active(seeds, which=("main",)):
    assets = load_assets(band=0.4)[:2]
    ms = {k: load(k) for k in ("masq", "masq_s1", "masq_adapt")}
    te = load("test")
    tr, va, rtt = load("train"), load("val"), load("redteam_train")
    for seed in seeds:
        name = f"rev/v2{which[0] if which[0] in ('tau', 'stress') else ''}_s{seed}.pkl"
        path = os.path.join(config.RESULTS, name)
        res = load_pickle(name) if os.path.exists(path) else {}
        A = {}
        for w in WAVES:
            an = f"rev/assessor_v2{w}_s{seed}.pkl"
            if not os.path.exists(os.path.join(config.RESULTS, an)):
                a = fit_v2(seed, w, (tr, va, rtt, load(f"probe_v2{w}"), load(f"redteam_probe_v2{w}"))); save_pickle(a, an)
            A[w] = load_pickle(an); A[w]["filt_b"].pair_cap = PAIR_CAP; A[w]["filt_b"].ctx.min_support = MIN_SUPPORT
        for job in jobs_of(which):
            if job in res:
                continue
            b, k, w, mode, tau, kap = job[:6]; sh = job[6] if len(job) > 6 else None; t0 = time.time()
            d = te if k == "test" else ms[k]
            f, g = (A[w]["filt_b"], A[w]["gamma_b"]) if b.startswith("B") else (A[w]["filt"], A[w]["gamma"])
            f.pair_cap = None if b == "B0" else PAIR_CAP
            o = active(d["spec"], f, 77000 if k != "test" else 44000, kap, assets, WAVES[w], mode, tau, shift=sh)
            res[job] = score(o, o, g); res[job]["Q"] = o["Q"].astype(np.float16)
            save_pickle(res, name)
            r = res[job]
            print(f"seed {seed} {job}: spoof {r['spoof']:.2f} drift {r['drift']:.2f} probe {r['probe_frac']:.3f} "
                  f"mechF1 {r['score']['mech_f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    {"data": lambda: part_data(), "fit": lambda: part_fit(seeds), "active": lambda: part_active(seeds, ("main",)),
     "tau": lambda: part_active(seeds, ("tau",)), "stress": lambda: part_active(seeds, ("stress",))}[part]()
