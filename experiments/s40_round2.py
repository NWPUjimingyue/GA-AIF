"""Step 40: experiments of stage 3 (matched probe statistic, exact anticipating spoofer, baselines).

The navigation probe outcome is the matched statistic of method.matched (log Bayes factor of Eq. (20)); the frames of
a probe window enter only this outcome (disjoint passive and probe observations); the anticipating spoofer has an
exact model of the vehicle (eps = 0) unless stated, so that it leaves only the response to the probe values drawn
within its delay. GA-AIF and the passive comparators use the same red team records: 8 passive records and 4 records
flown with probes (one per mission).

part data     probe pools of both waveforms with the matched statistic, spoofer mode drawn per episode, a navigation
              probe at 30% of the idle admissible frames (two to three probes per threat interval):
              data_probe_v3{s,r}.pkl, data_redteam_probe_v3{s,r}.pkl
part fit      per seed and waveform: the assessor of step 34 with the outcome model of the matched statistic:
              rev/assessor_v3{s,r}_s<seed>.pkl, and the ablations of the outcome model (scripted spoofing only) and of
              the likelihood (Gaussian mixture instead of AC-VAEGAN)
part pdata    passive masquerade sets of A0, A1, A2 flown with the exact anticipating spoofer: data_<set>_x.pkl
part main     closed loop on the masquerade sets of A0, A1, A2 with both spoofers, cost, ablations, test set
part test     test set with the detection (presence, delay, false alarms) of the passive recursion over all frames,
              and the probe costs 0.1 and 0.4 nats (Table I)
part nort     without red team records;  part eps  model error of the anticipating spoofer;  part stress  mismatch;
part trig     trigger rules instead of the expected free energy;  part sens  reliability settings
Outputs: rev/r2{part}_s<seed>.pkl  (main, test, stress with five seeds; nort, trig, eps, sens with three)

usage: python -m experiments.s40_round2 data
       python -m experiments.s40_round2 fit 0,1,2,3,4
       python -m experiments.s40_round2 main 0,1,2,3,4      (likewise test, stress; nort, trig, eps, sens with 0,1,2)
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
from experiments.s34_probe_v2 import mixed_modes, COOL, PAIR_CAP, MIN_SUPPORT, KAPPA, STRESS

WAVES = {"s": NAV, "r": NAV_R}
TAUS = (0.05, 0.1, 0.2, 0.3, 0.5)
EPS = (0.0, 0.25, 0.5, 1.0)
EPS_MAIN = 0.0                   # anticipating spoofer with an exact model of the vehicle
TRIGGERS = (("random", 1.0 / 88), ("periodic", 167), ("entropy", KAPPA), ("alarm", 0.5), ("drift", None))


def part_data():
    P, O, patch = load_assets(band=0.4)
    gp = load_generator(attacker_checkpoint())
    for w, nav in WAVES.items():
        sp = mixed_modes(build_specs(22, {c: 6 for c in range(C.NCLS)}, patch=patch), 2201)
        with C.attacking(mode="extrap", eps=EPS_MAIN):
            out = run(sp, P, O, 22 * 1000, policy=ScriptedProbes(23, p_nav=0.3, nav=nav, cool=COOL))
        out["spec"] = sp; save_pickle(out, f"data_probe_v3{w}.pkl"); print("probe", w, sp["N"], flush=True)
        sp = build_specs(92, {6: 3}, patch=patch)
        sp = mixed_modes(reshaped_spoofing(sp, gp, np.random.default_rng(93)), 9201)
        with C.attacking(mode="extrap", eps=EPS_MAIN):
            out = run(sp, P, O, 92 * 1000, policy=ScriptedProbes(93, p_nav=0.3, nav=nav, cool=COOL))
        out["spec"] = sp; save_pickle(out, f"data_redteam_probe_v3{w}.pkl"); print("redteam probe", w, sp["N"], flush=True)


def outcome_model(pr, i_pr, rtp, i_rt, std_p):
    """Outcome model of the matched statistic fitted on probe records i_pr of pool pr and i_rt of red team pool rtp."""
    prm = merge(pr, i_pr, rtp, i_rt)
    Z = np.concatenate([pr["zmf"][i_pr], rtp["zmf"][i_rt]], 0)
    Xp = std_p(transform(prm["E"])[..., PROBE])
    return ProbeOutcome(min_win=3, var_floor=0.1, aux=True, last=True, slog=True).fit(
        Xp, frame_states(prm), probe_state(prm["probe"]), Z=Z)


def fit_v3(seed, w, data):
    """GA-AIF of stage 3 for seed and waveform w, with its likelihood ablation.

    Red team records: the 8 passive records of the AC-VAEGAN of step 14 and one record per mission flown with probes
    (12 records, as the passive comparators of step 33 at their second level). The reliabilities of belief reasoning
    come from the validation frames only. The likelihood ablation replaces AC-VAEGAN by the Gaussian mixture of the
    same pools; the outcome ablation fits the outcome model without the red team records flown with probes."""
    tr, va, rtt, pr3, rtp3 = data
    mis, _ = PROTOCOLS["iid"]
    idx_va = np.where(np.isin(va["mission"], mis))[0]
    from experiments.s34_probe_v2 import tie_probe, probe_shift
    from experiments.s25_belief_reasoning import trust_context
    pr2, rtp2 = load(f"probe_v2{w}"), load(f"redteam_probe_v2{w}")
    trm = merge(tr, select_seeded(tr, 2, mis, seed), rtt, select_seeded(rtt, 2, mis, seed))
    prm = merge(pr2, select_seeded(pr2, 1, mis, seed), rtp2, select_seeded(rtp2, 1, mis, seed))
    P = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    tie_probe(P["em"])
    base = load_pickle(f"sweep/assessor_rt_iid_s{seed}.pkl")["filt"]
    i_pr = select_seeded(pr3, 1, mis, seed)
    out = outcome_model(pr3, i_pr, rtp3, select_seeded(rtp3, 1, mis, seed), P["std_p"])
    out_scr = outcome_model(pr3, i_pr, rtp3, np.array([], int), P["std_p"])
    res = dict(outcome_scripted=out_scr)
    for tag, em, std_m in (("", HybridEmission(base.em.gen, np.exp(base.em.lprior), P["em"]), base.std_main),
                           ("gmm_", P["em"], P["std_m"])):
        f = Filter(em, base.A, std_m, P["std_p"], Te=2.0); f.probe_shift = probe_shift(prm, std_m); f.outcome = out
        Q, _ = f.run(va["E"][idx_va], use_probe=True)
        g = MT.best_gamma(1 - Q[..., 0], va["labels"][idx_va])
        ctx = trust_context(f, [(va, idx_va)]); ctx.min_support = MIN_SUPPORT
        fb = EV.TrustedFilter(f, ctx, feedback=False, split=True); fb.pair_cap = PAIR_CAP; fb.mask = True
        Qv, _ = fb.run(va["E"][idx_va], use_probe=True)
        gb = MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va])
        res.update({tag + "filt": f, tag + "gamma": g, tag + "filt_b": fb, tag + "gamma_b": gb})
    return res


def fit_nort(seed, w, data):
    """Ablation of the red team: GA-AIF without any red team record (AC-VAEGAN of the default regime of step 14,
    outcome law of spoofing from the scripted spoofer of the probe records, reliabilities from the validation set)."""
    tr, va, rtt, pr3, rtp3 = data
    mis, _ = PROTOCOLS["iid"]
    idx_va = np.where(np.isin(va["mission"], mis))[0]
    from experiments.s34_probe_v2 import tie_probe, probe_shift
    from experiments.s25_belief_reasoning import trust_context
    pr2 = load(f"probe_v2{w}")
    trm = merge(tr, select_seeded(tr, 2, mis, seed), tr, np.array([], int))
    prm = merge(pr2, select_seeded(pr2, 1, mis, seed), pr2, np.array([], int))
    P = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    tie_probe(P["em"])
    base = load_pickle(f"sweep/assessor_iid_s{seed}.pkl")["filt"]
    out = outcome_model(pr3, select_seeded(pr3, 1, mis, seed), rtp3, np.array([], int), P["std_p"])
    em = HybridEmission(base.em.gen, np.exp(base.em.lprior), P["em"])
    f = Filter(em, base.A, base.std_main, P["std_p"], Te=2.0); f.probe_shift = probe_shift(prm, base.std_main)
    f.outcome = out
    ctx = trust_context(f, [(va, idx_va)]); ctx.min_support = MIN_SUPPORT
    fb = EV.TrustedFilter(f, ctx, feedback=False, split=True); fb.pair_cap = PAIR_CAP; fb.mask = True
    Qv, _ = fb.run(va["E"][idx_va], use_probe=True)
    return dict(filt_b=fb, gamma_b=MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va]))


def assessors(seed, need_gmm=False):
    A = {}
    for w in WAVES:
        name = f"rev/assessor_v3{w}_s{seed}.pkl"
        if not os.path.exists(os.path.join(config.RESULTS, name)):
            data = (load("train"), load("val"), load("redteam_train"), load(f"probe_v3{w}"), load(f"redteam_probe_v3{w}"))
            save_pickle(fit_v3(seed, w, data), name)
        A[w] = load_pickle(name)
        nn = f"rev/assessor_v3nort{w}_s{seed}.pkl"
        if need_gmm and w == "r":
            if not os.path.exists(os.path.join(config.RESULTS, nn)):
                data = (load("train"), load("val"), load("redteam_train"), load(f"probe_v3{w}"), load(f"redteam_probe_v3{w}"))
                save_pickle(fit_nort(seed, w, data), nn)
            A[w]["nort"] = load_pickle(nn)
    return A


def active(spec, filt, seed, kap, assets, nav, mode, tau=None, eps=EPS_MAIN, shift=None, trigger=None):
    """Closed-loop run with expected free energy probing (or a trigger rule) against spoofer ``mode``."""
    P_, O_ = assets
    pol = EFEPolicy(filt, cost=(0.0, kap, kap), nav=dict(nav), view=dict(VIEW), seed=seed, nmc=48, outcomes="window",
                    cool=COOL, trigger=trigger)
    kw = dict(mode=mode, eps=eps) if tau is None else dict(mode=mode, tau=tau, eps=eps)
    sub = {k: v for k, v in spec.items() if k != "spoof_mode"}
    with C.attacking(**kw), C.shifted(**(dict([shift]) if shift else {})):
        o = run(sub, P_, O_, seed, policy=pol, chunk=1000)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
    o["QM"] = np.stack(pol.QM, 1) if pol.QM else None
    o["QD"] = np.stack(pol.QD, 1) if getattr(pol, "QD", None) else None
    return o


def outcomes(o, close=60):
    """(episode, start frame, matched statistic at the closing frame) of every navigation probe."""
    pr = o["probe"]; z = o.get("zmf"); out = []
    if z is None:
        return np.zeros((0, 3))
    for i in range(pr.shape[0]):
        st = np.where((pr[i] == 1) & (np.r_[0, pr[i, :-1]] != 1))[0]
        for k in st:
            if k + close - 1 < pr.shape[1]:
                out.append((i, k, z[i, k + close - 1]))
    return np.array(out, float).reshape(-1, 3)


def score(o, d, gamma):
    sc, rows = evaluate(o["Q"], d, np.arange(len(d["cls"])), gamma)
    sp = [r["c_hat"] == 6 for r in rows if r["c"] == 6]; dr = [r["c_hat"] == 4 for r in rows if r["c"] == 4]
    pr = o["probe"]; nom = d["labels"] == 0
    return dict(score=sc, rows=rows, spoof=float(np.mean(sp)) if sp else np.nan, drift=float(np.mean(dr)) if dr else np.nan,
                probe_frac=float((pr > 0).mean()), probe_nom=float((pr[nom] > 0).mean()),
                ep_probed=float((pr > 0).any(1).mean()), minsep=o["minsep"].copy(), outcomes=outcomes(o),
                cost={k: o[k].copy() for k in ("probe_energy", "probe_dev", "base_dev", "probe_sep") if k in o})


def jobs_of(part):
    """(assessor, set, waveform, spoofer, tau, kappa, extra) of the closed-loop runs of a part."""
    J = []
    if part == "main":
        for w in ("s", "r"):
            for k in ("masq", "masq_s1", "masq_adapt"):
                for mode in ("extrap", "predict"):
                    J.append(("B", k, w, mode, None, KAPPA, None))
        J += [("B", "test", w, "extrap", None, KAPPA, None) for w in ("s", "r")]
        for mode in ("extrap", "predict"):
            for b in ("Bpo", "Bpc", "-", "Bscr", "Bgmm"):     # probe outcome only for the pair, passive channels
                J.append((b, "masq", "r", mode, None, KAPPA, None))   # only, no belief reasoning, outcome model
        J += [("B0", "masq_s1", w, "extrap", None, KAPPA, None) for w in ("s", "r")]   # without red team probe
        for w, modes in (("s", ("extrap",)), ("r", ("extrap", "predict"))):          # records, Gaussian mixture,
            for mode in modes:                                                         # no reliability cap
                J += [("B", "masq", w, mode, None, 0.1, None), ("B", "masq", w, mode, None, 0.4, None)]
    elif part == "tau":
        for w in ("s", "r"):
            for tau in TAUS:
                for mode in ("extrap", "predict"):
                    J.append(("B", "masq", w, mode, tau, KAPPA, None))
    elif part == "eps":
        for w in ("s", "r"):
            for e in EPS:
                if e != EPS_MAIN:
                    J.append(("B", "masq", w, "predict", None, KAPPA, ("eps", e)))
    elif part == "stress":
        for w in ("s", "r"):
            for sh in STRESS:
                J.append(("B", "masq", w, "extrap", None, KAPPA, ("shift",) + sh))
    elif part == "trig":
        for tr in TRIGGERS:
            for mode in ("extrap", "predict"):
                J.append(("B", "masq", "r", mode, None, KAPPA, ("trig",) + tr))
            J.append(("B", "test", "r", "extrap", None, KAPPA, ("trig",) + tr))
    elif part == "test":                 # detection reported by the passive belief over all frames (QD)
        J += [("B", "test", w, "extrap", None, KAPPA, None) for w in ("s", "r")]
        J += [("B", "test", "r", "extrap", None, kap, None) for kap in (0.1, 0.4)]
    elif part == "nort":
        for k in ("masq", "masq_s1", "masq_adapt"):
            J.append(("Bnort", k, "r", "extrap", None, KAPPA, None))
        J.append(("Bnort", "masq", "r", "predict", None, KAPPA, None))
        J.append(("Bnort", "test", "r", "extrap", None, KAPPA, None))
    elif part == "sens":
        for cfg in (("ns", 10), ("ns", 40), ("cap", 0.8), ("cap", 0.95), ("cap", None), ("ref", "rt")):
            for k in ("masq", "masq_s1"):
                J.append(("B", k, "r", "extrap", None, KAPPA, ("sens",) + cfg))
    return J


def configure(A, w, b, extra, seed):
    """Filter and threshold of a job."""
    a = A[w]
    if b == "-":
        return a["filt"], a["gamma"]
    if b == "Bgmm":
        return a["gmm_filt_b"], a["gmm_gamma_b"]
    if b == "Bnort":
        return a["nort"]["filt_b"], a["nort"]["gamma_b"]
    fb = a["filt_b"]
    fb.pair_cap = None if b == "B0" else (0.0 if b == "Bpo" else PAIR_CAP)
    fb.no_outcome = b == "Bpc"; fb.mask = b != "Bpc"
    fb.outcome = a["outcome_scripted"] if b == "Bscr" else a["filt"].outcome
    fb.ctx.min_support = MIN_SUPPORT
    if extra is not None and extra[0] == "sens":
        key, val = extra[1], extra[2]
        if key == "ns":
            fb.ctx.min_support = val
        elif key == "cap":
            fb.pair_cap = val
        elif key == "ref":
            fb = sens_ref(fb, seed)          # reference frames with the held-out red team records
    return fb, a["gamma_b"]


_REF = {}


def sens_ref(fb, seed):
    """Belief reasoning whose reference frames add the 16 red team records not used in training (step 34)."""
    if seed not in _REF:
        from experiments.s25_belief_reasoning import trust_context
        va, rtt = load("val"), load("redteam_train"); mis, _ = PROTOCOLS["iid"]
        idx_va = np.where(np.isin(va["mission"], mis))[0]
        hold_t = np.setdiff1d(np.where(np.isin(rtt["mission"], mis))[0], select_seeded(rtt, 2, mis, seed))
        _REF[seed] = trust_context(fb.f, [(va, idx_va), (rtt, hold_t)])
    import copy
    g = copy.copy(fb); g.ctx = _REF[seed]; g.ctx.min_support = MIN_SUPPORT
    return g


def part_runs(seeds, part):
    assets = load_assets(band=0.4)[:2]
    ms = {k: load(k) for k in ("masq", "masq_s1", "masq_adapt")}
    te = load("test")
    for seed in seeds:
        name = f"rev/r2{part}_s{seed}.pkl"
        res = load_pickle(name) if os.path.exists(os.path.join(config.RESULTS, name)) else {}
        A = assessors(seed, need_gmm=(part == "nort"))
        for job in jobs_of(part):
            if job in res:
                continue
            b, k, w, mode, tau, kap, extra = job; t0 = time.time()
            d = te if k == "test" else ms[k]
            f, g = configure(A, w, b, extra, seed)
            eps = extra[1] if (extra is not None and extra[0] == "eps") else EPS_MAIN
            shift = extra[1:] if (extra is not None and extra[0] == "shift") else None
            trig = extra[1:] if (extra is not None and extra[0] == "trig") else None
            o = active(d["spec"], f, 77000 if k != "test" else 44000, kap, assets, WAVES[w], mode, tau, eps, shift, trig)
            r = score(o, o, g); r["Q"] = o["Q"].astype(np.float16)
            if part == "test" and o.get("QD") is not None:      # presence, delay and false alarms from QD
                sc, _ = evaluate(o["QD"].astype(np.float32), o, np.arange(len(o["cls"])), A[w]["gamma"])
                for key in ("pres_prec", "pres_rec", "pres_f1", "delay", "missed", "fa_frame", "fa_episode"):
                    r["score"]["trusted_" + key] = r["score"][key]; r["score"][key] = sc[key]
            if trig is not None and trig[0] == "drift" and o["QM"] is not None:
                r["QM"] = o["QM"]
            res[job] = r
            save_pickle(res, name)
            print(f"seed {seed} {job}: spoof {r['spoof']:.2f} drift {r['drift']:.2f} probe {r['probe_frac']:.3f} "
                  f"nom {r['probe_nom']:.3f} mechF1 {r['score']['mech_f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)





def part_pdata():
    """Passive masquerade sets of A0, A1 and A2 flown with the exact anticipating spoofer (no probes), on which the
    passive comparators meet the same spoofer as GA-AIF: data_<set>_x.pkl."""
    P, O, _ = load_assets(band=0.4)
    for k in ("masq", "masq_s1", "masq_adapt"):
        sp = {a: b for a, b in load(k)["spec"].items() if a != "spoof_mode"}
        with C.attacking(mode="predict", eps=EPS_MAIN):
            out = run(sp, P, O, 77000)
        out["spec"] = sp; save_pickle(out, f"data_{k}_x.pkl"); print("passive set, exact anticipating spoofer", k, flush=True)

if __name__ == "__main__":
    part = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    if part == "data":
        part_data()
    elif part == "pdata":
        part_pdata()
    elif part == "fit":
        for s in seeds:
            assessors(s)
            print("fitted seed", s, flush=True)
    else:
        part_runs(seeds, part)

