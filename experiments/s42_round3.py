"""Step 42: stage 4. Turbulent world, generalized likelihood ratio, delays from 0.02 s, spoofers outside the
candidate set, two confusable pairs, validation operating points and further ablations.

Every flight of this step carries background turbulence. Training, validation, red team and probe records draw the
intensity of every episode uniformly from [0, 1] N (gusts up to three times the intensity), so the passive likelihood
and the outcome law cover gusts; the masquerade sets are flown calm (0 N) and turbulent (1 N, gusts up to 3 N). The
spoofer delays of the masquerade sets are drawn uniformly from [0.02, 0.5] s. The probe outcome is the generalized
likelihood ratio max_theta l_theta over candidate delays from 0.02 s to 0.5 s of the compensating and the anticipating
spoofer (method.matched), whitened by an autoregression fitted on turbulent nominal flights. The anticipating spoofer
knows the vehicle and its commands exactly but neither the probe nor the disturbances within its delay.

part calib     whitening autoregression (rev/mf_var3.pkl) and whitened innovations within and outside probe windows
part data      turbulent training, validation and red team flights, scripted red team, set specifications
part pools     probe pools with gusts (after part calib)
part pdata     passive flights of the masquerade sets (both conditions, all spoofers) for the passive comparators
part passive   passive comparators with 12 and 52 red team records (rev/r3_passive_s<seed>.pkl) and the AC-VAEGAN, MLP,
               no red team and scripted red team likelihoods of GA-AIF (r3/gens_s<seed>.pkl)
part fit       GA-AIF and its variants (r3/assessor_<w>_s<seed>.pkl)
part main|val|other|abl|trig|mp|kappa|eps|stress|sens   closed-loop runs (rev/r3<part>_s<seed>.pkl)

usage: python -m experiments.s42_round3 calib | data | pdata
       python -m experiments.s42_round3 passive 0,1,2,3,4
       python -m experiments.s42_round3 fit 0,1,2,3,4
       python -m experiments.s42_round3 main 0,1,2,3,4      (likewise val, other, abl, trig, mp, kappa, eps, stress, sens)
"""
import copy
import os
import sys
import time

import numpy as np

import config
from sim import core as C
from method import matched as MM
from method.assessor import HybridEmission, Filter, EFEPolicy, MAIN, NS, transform
from method.vaegan import ACVAEGAN
from method import metrics as MT
from method import evidential as EV
from experiments.common import (load, load_pickle, save_pickle, select_seeded, merge, prep, pick_filter, classifier_Q,
                                evaluate, window_comparators, PROTOCOLS, load_assets, build_specs, run, ScriptedProbes,
                                reshaped_spoofing, attacker_checkpoint, load_generator, NAV, NAV_R, VIEW)
from experiments.s34_probe_v2 import mixed_modes, COOL, PAIR_CAP, MIN_SUPPORT, KAPPA, STRESS, tie_probe, probe_shift
from experiments.s40_round2 import score
from method.assessor import ProbeOutcome, probe_state, PROBE
from experiments.common import frame_states
from experiments.s33_redteam_curve import pick_rt, masq_scores

TURB = 1.0                                       # turbulent condition: 1 N background, gusts up to 3 N
HOLD = 2.0                                       # nats of probe support that hold the reliability cap of a pair
TAU_RANGE = (0.02, 0.5)                          # spoofer delays of the masquerade sets (s)
ATK3 = dict(stat="glr", comp_steps=MM.COMP_STEPS3, ant_steps=MM.ANT_STEPS3, var="rev/mf_var3.pkl", eps=0.0)
WAVES = {"s": NAV, "r": NAV_R}
KAPPA3 = 0.15                                    # probe cost (nats); capacities 0.19 (sine) and 0.29 (random), Sec. V
KAPW = {"s": KAPPA3, "r": KAPPA3}
COND = {"calm": 0.0, "turb": TURB}
ATTACKERS = {"A0": ("masq", "a0"), "A1": ("masq_s1", "s1"), "A2": ("masq_adapt", "adapt")}
SPOOFERS = ("extrap", "predict")                 # compensating, exact anticipating
OTHER = ("cv", "kf", "mask")                     # outside the candidate set: constant velocity, Kalman tracker, masking
TRIG3 = (("random", 1.0 / 88), ("periodic", 167), ("entropy", 0.15), ("alarm", 0.5), ("drift", None))
MP_RULES = (("drift", None, "both"), ("pairs", None, "both"), ("entropy", 0.15, "both"), ("alarm", 0.5, "both"),
            ("random", 1.0 / 88, "both"), ("periodic", 167, "both"))
MISSIONS = PROTOCOLS["iid"][0]



def atk(mode, **kw):
    d = dict(ATK3, mode=mode); d.update(kw)
    return d


def turbulent(sp, level, seed=None):
    """Specification with background turbulence: level "u" draws every episode uniformly from [0, TURB]."""
    sp = dict(sp)
    sp["turb"] = (np.random.default_rng(seed).uniform(0.0, TURB, sp["N"]) if level == "u"
                  else np.full(sp["N"], float(level)))
    return sp


def retau(sp, seed):
    sp = dict(sp); sp["tau"] = np.random.default_rng(seed).uniform(*TAU_RANGE, sp["N"])
    return sp


def L3(name):
    return load_pickle(f"r3/{name}.pkl")


def S3(obj, name):
    save_pickle(obj, f"r3/{name}.pkl")


def gen_of(tag):
    from experiments.s32_attackers import gen_of as g
    return g(tag)


# ----------------------------------------------------------------------------- calibration and data
def part_calib():
    P, O, patch = load_assets(band=0.4)
    if not os.path.exists(config.results("rev/mf_var3.pkl")):
        sp = turbulent(build_specs(4201, {0: 40}, patch=patch), "u", 4202)
        with C.attacking(**atk("extrap", log_innov=True, mf=False)):
            o = run(sp, P, O, 4201 * 1000)
        Y = o["innov"][:, 30:]
        A, S = MM.fit_var([Y[n, :, a] for n in range(Y.shape[0]) for a in range(2)])
        save_pickle(dict(A=A, S=S), "rev/mf_var3.pkl")
        print("residual covariance", np.round(S, 3), flush=True)
    A = load_pickle("rev/mf_var3.pkl")["A"]
    chk = {}
    for w, nav in WAVES.items():                  # whitened innovations within and outside probe windows
        for cond, lev in COND.items():
            sp = turbulent(build_specs(4203, {0: 6}, patch=patch), lev)
            with C.attacking(**atk("extrap", log_innov=True, mf=False)):
                o = run(sp, P, O, 4203 * 1000, policy=ScriptedProbes(4204, p_nav=0.04, p_view=0.0, nav=nav, cool=COOL))
            Yw = whiten(o["innov"], A)
            pr = o["probe"]; inw = np.zeros(pr.shape, bool)
            for i, k in zip(*np.where((pr == 1) & (np.c_[np.zeros((pr.shape[0], 1)), pr[:, :-1]] != 1))):
                inw[i, k:k + 60] = True
            out_ = ~inw
            inw[:, :60] = False; out_[:, :60] = False
            chk[(w, cond)] = dict(cov_in=np.cov(Yw[inw].reshape(-1, 4).T), cov_out=np.cov(Yw[out_].reshape(-1, 4).T),
                                  n_in=int(inw.sum()), n_out=int(out_.sum()))
            print(w, cond, "within probe windows", np.round(np.diag(chk[(w, cond)]["cov_in"]), 3),
                  "outside", np.round(np.diag(chk[(w, cond)]["cov_out"]), 3), flush=True)
    save_pickle(chk, "rev/mf_check3.pkl")


def whiten(Y, A):
    """Causal whitening of innovations Y (N, K, 2 axes, 2) by the autoregression A (p, 2, 2), per axis."""
    p = len(A); Z = np.zeros_like(Y)
    for k in range(Y.shape[1]):
        acc = Y[:, k].copy()
        for j in range(1, p + 1):
            if k - j >= 0:
                acc = acc - np.einsum("ab,nxb->nxa", A[j - 1], Y[:, k - j])
        Z[:, k] = acc
    return Z


def part_data():
    P, O, patch = load_assets(band=0.4)
    gp = load_generator(attacker_checkpoint())
    for name, seed in (("train", 11), ("val", 33), ("redteam_big", 93)):         # turbulent passive records
        sp = {k: v for k, v in load(name)["spec"].items() if k != "spoof_mode"}
        sp = turbulent(retau(sp, seed + 5151), "u", seed + 5150)
        with C.attacking(**atk("extrap", mf=False)):
            out = run(sp, P, O, seed * 1000)
        out["spec"] = sp; S3(out, name); print(name, sp["N"], flush=True)
    sp = turbulent(retau(build_specs(4500, {6: 2}, patch=patch), 4501), "u", 4502)   # scripted slow pull-off red team
    with C.attacking(**atk("extrap", mf=False)):
        out = run(sp, P, O, 4500 * 1000)
    out["spec"] = sp; S3(out, "srt"); print("scripted red team", sp["N"], flush=True)
    for A, (k, tag) in ATTACKERS.items():                                          # masquerade sets: test and validation
        sp = retau({a: b for a, b in load(k)["spec"].items() if a != "spoof_mode"}, 4242)
        S3(dict(spec=sp), f"spec_{A}")
        sv = build_specs(4300, {0: 1, 4: 8, 6: 8}, patch=patch)
        sv = retau(reshaped_spoofing(sv, gen_of(tag), np.random.default_rng(4301)), 4302)
        S3(dict(spec=sv), f"spec_{A}v")
    for name, seed, reps in (("mp", 4400, {0: 1, 4: 6, 6: 6, 5: 6, 9: 3, 10: 3}),
                             ("mpv", 4410, {0: 1, 4: 4, 6: 4, 5: 4, 9: 2, 10: 2})):       # two confusable pairs
        sp = retau(reshaped_spoofing(build_specs(seed, reps, patch=patch), gp, np.random.default_rng(seed + 1)), seed + 2)
        S3(dict(spec=sp), f"spec_{name}")
    print("specifications written", flush=True)


def part_pools():
    """Probe pools with gusts (needs the whitening of part calib)."""
    P, O, patch = load_assets(band=0.4)
    gp = load_generator(attacker_checkpoint())
    base = {"probe": (22, build_specs(22, {c: 6 for c in range(C.NCLS)}, patch=patch)),
            "redteam_probe": (92, reshaped_spoofing(build_specs(92, {6: 3}, patch=patch), gp, np.random.default_rng(9201))),
            "srt_probe": (4510, build_specs(4510, {6: 1}, patch=patch))}
    for w, nav in WAVES.items():                                                    # probe pools with gusts
        for name, (seed, sp0) in base.items():
            sp = turbulent(mixed_modes(retau(sp0, seed + 3), seed + 4), "u", seed + 5)
            with C.attacking(**atk("extrap")):            # spoofer mode per episode from the specification
                out = run(sp, P, O, seed * 1000, policy=ScriptedProbes(seed + 1, p_nav=0.3, nav=nav, cool=COOL))
            out["spec"] = sp; S3(out, f"{name}_v4{w}"); print(name, w, sp["N"], flush=True)


def passive_sets():
    """Names of the passive masquerade flights: <A><t|v>_<cond>_<spoofer>."""
    names = [f"{A}{s}_{c}_{m}" for A in ATTACKERS for s in ("", "v") for c in COND for m in SPOOFERS]
    names += [f"A0{s}_{c}_{m}" for s in ("", "v") for c in COND for m in OTHER]
    return names


def part_pdata():
    P, O, _ = load_assets(band=0.4)
    for nm in passive_sets():
        if os.path.exists(config.results(f"r3/data_{nm}.pkl")):
            continue
        set_, cond, mode = nm.split("_")
        sp = turbulent(L3(f"spec_{set_}")["spec"], COND[cond])
        with C.attacking(**atk(mode, mf=False)):
            out = run(sp, P, O, 77000 if not set_.endswith("v") else 43000)
        out["spec"] = sp; S3(out, f"data_{nm}"); print("passive set", nm, flush=True)


# ----------------------------------------------------------------------------- passive comparators
def run_one3(seed, n, data, sets):
    """Passive comparators of step 33 with n red team records per mission on the turbulent records (n = 2: 12 records,
    n = 12: 52 records, counting the 4 red team records of the probe pool)."""
    tr, pr, va, rtb, rtp = data
    idx_va = np.where(np.isin(va["mission"], MISSIONS))[0]
    idx_tr = select_seeded(tr, 2, MISSIONS, seed); idx_pr = select_seeded(pr, 1, MISSIONS, seed)
    trm = merge(tr, idx_tr, rtb, pick_rt(rtb, n, MISSIONS, seed))
    prm = merge(pr, idx_pr, rtp, select_seeded(rtp, 1, MISSIONS, seed))
    allt, allp = np.arange(len(trm["cls"])), np.arange(len(prm["cls"]))
    P = prep(trm, prm, allt, allp)
    gen = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1)
    mlp = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1,
                                                     d_adv=0.0, lam_adv=0.0, lam_fm=0.0)
    f, g = pick_filter(HybridEmission(gen, np.full(NS, 1.0 / NS), P["em"]), P, va, idx_va, (1.0, 2.0, 4.0))
    probs = {"AIF": (lambda E: f.run(E, use_probe=True)[0], g)}
    for name, model in (("ACVAEGAN", gen), ("MLP", mlp)):
        pf = (lambda E, model=model: classifier_Q(model, P["std_m"], E))
        probs[name] = (pf, MT.best_gamma(1 - pf(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    ek = EV.EKNN(NS).fit(P["Xm"], P["sm"], seed=seed)
    op = lambda mm: (lambda E: (lambda X: mm.opinion(X.reshape(-1, X.shape[-1]))[0].reshape(X.shape[:2] + (NS,)))(
        P["std_m"](transform(E)[..., MAIN]).astype(np.float32)))
    probs["EKNN"] = (op(ek), MT.best_gamma(1 - op(ek)(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    from experiments.s28_stress_tests import BL_BLOCKS
    for name, make in (("EDL", lambda: EV.EDL(NS)), ("TMC", lambda: EV.TMC(NS, [list(b) for b in BL_BLOCKS()]))):
        mm = make().fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1, act="softplus", lam_max=0.1)
        probs[name] = (op(mm), MT.best_gamma(1 - op(mm)(va["E"][idx_va])[..., 0], va["labels"][idx_va]))
    res = {}
    for name, (pf, gm) in probs.items():
        res[name] = {k: masq_scores(pf(d["E"]), d, gm) for k, d in sets.items()}
    wc = window_comparators(trm, va, va, allt, idx_va, idx_va, ["XGB", "RF", "TCN"], seed, 6, sets)
    for name, r in wc.items():
        res[name] = {}
        for k in sets:
            rows = r[k]["rows"]
            sp = np.mean([x["c_hat"] == 6 for x in rows if x["c"] == 6]); dr = np.mean([x["c_hat"] == 4 for x in rows if x["c"] == 4])
            res[name][k] = dict(spoof=float(sp), drift=float(dr), pair=float(0.5 * (sp + dr)), rows=rows)
    return res, dict(gen=gen, mlp=mlp)


def gen_only(seed, tr, pr, rt, i_rt, rp, i_rp):
    """AC-VAEGAN of GA-AIF on the scarce split of the seed with red team records i_rt of rt (probe pool: i_rp of rp)."""
    trm = merge(tr, select_seeded(tr, 2, MISSIONS, seed), rt, i_rt)
    prm = merge(pr, select_seeded(pr, 1, MISSIONS, seed), rp, i_rp)
    P = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    return ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1)


def part_passive(seeds):
    tr, va, rtb, srt = L3("train"), L3("val"), L3("redteam_big"), L3("srt")
    pr, rtp, srtp = L3("probe_v4r"), L3("redteam_probe_v4r"), L3("srt_probe_v4r")
    sets = {nm: L3(f"data_{nm}") for nm in passive_sets()}
    for seed in seeds:
        pname = f"rev/r3_passive_s{seed}.pkl"
        out = load_pickle(pname) if os.path.exists(config.results(pname)) else {}
        gname = f"r3/gens_s{seed}.pkl"
        G = load_pickle(gname) if os.path.exists(config.results(gname)) else {}
        for n in (2, 12):
            if (seed, n) in out and (n != 2 or "gen" in G):
                continue
            t0 = time.time()
            res, gm = run_one3(seed, n, (tr, pr, va, rtb, rtp), sets)
            out[(seed, n)] = res; save_pickle(out, pname)
            if n == 2:
                G.update(gm); save_pickle(G, gname)
            print(f"seed {seed} n {n}: " + " | ".join(f"{m} {res[m]['A0_turb_extrap']['spoof']:.2f}/"
                                                       f"{res[m]['A0_turb_extrap']['drift']:.2f}" for m in res)
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        if "gen0" not in G:                       # no red team record
            G["gen0"] = gen_only(seed, tr, pr, tr, np.array([], int), pr, np.array([], int)); save_pickle(G, gname)
        if "gen_srt" not in G:                    # scripted slow pull-off records instead of the GAN red team
            G["gen_srt"] = gen_only(seed, tr, pr, srt, np.arange(len(srt["cls"])), srtp, np.arange(len(srtp["cls"])))
            save_pickle(G, gname)
        print(f"seed {seed}: likelihoods of GA-AIF written", flush=True)


# ----------------------------------------------------------------------------- GA-AIF and its variants
def build(seed, gen, trm, prm, va, idx_va, out, gmm=False):
    """Filter (without belief reasoning) and trusted filter of GA-AIF with likelihood gen and outcome law out."""
    from experiments.s25_belief_reasoning import trust_context
    P = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))
    tie_probe(P["em"])
    em = P["em"] if gmm else HybridEmission(gen, np.full(NS, 1.0 / NS), P["em"])
    f = Filter(em, P["A"], P["std_m"], P["std_p"], Te=2.0); f.probe_shift = probe_shift(prm, P["std_m"]); f.outcome = out
    Q, _ = f.run(va["E"][idx_va], use_probe=True)
    g = MT.best_gamma(1 - Q[..., 0], va["labels"][idx_va])
    ctx = trust_context(f, [(va, idx_va)]); ctx.min_support = MIN_SUPPORT
    fb = EV.TrustedFilter(f, ctx, feedback=False, split=True); fb.pair_cap = PAIR_CAP; fb.mask = True; fb.hold = HOLD
    Qv, _ = fb.run(va["E"][idx_va], use_probe=True)
    return dict(filt=f, gamma=g, filt_b=fb, gamma_b=MT.best_gamma(1 - Qv[..., 0], va["labels"][idx_va]), std_p=P["std_p"])


def fit3(seed, w):
    tr, va, rtb, srt = L3("train"), L3("val"), L3("redteam_big"), L3("srt")
    pr, rtp, srtp = L3(f"probe_v4{w}"), L3(f"redteam_probe_v4{w}"), L3(f"srt_probe_v4{w}")
    G = load_pickle(f"r3/gens_s{seed}.pkl")
    idx_va = np.where(np.isin(va["mission"], MISSIONS))[0]
    i_tr = select_seeded(tr, 2, MISSIONS, seed); i_pr = select_seeded(pr, 1, MISSIONS, seed)
    i_rt = pick_rt(rtb, 2, MISSIONS, seed); i_rp = select_seeded(rtp, 1, MISSIONS, seed)
    none = np.array([], int)
    trm = merge(tr, i_tr, rtb, i_rt); prm = merge(pr, i_pr, rtp, i_rp)
    std_p = prep(trm, prm, np.arange(len(trm["cls"])), np.arange(len(prm["cls"])))["std_p"]
    out_rec = outcome_model(pr, i_pr, rtp, i_rp, std_p)          # outcome laws of the probe records
    out = law_of(out_rec, w)                                        # spoofing: law over the candidate set
    res = {"B": build(seed, G["gen"], trm, prm, va, idx_va, out)}
    res["B"]["outcome_records"] = out_rec
    res["mlp"] = build(seed, G["mlp"], trm, prm, va, idx_va, out)
    res["gmm"] = build(seed, None, trm, prm, va, idx_va, out, gmm=True)
    trm0, prm0 = merge(tr, i_tr, tr, none), merge(pr, i_pr, pr, none)
    res["nort"] = build(seed, G["gen0"], trm0, prm0, va, idx_va, law_of(outcome_model(pr, i_pr, rtp, none, std_p), w))
    trs, prs = merge(tr, i_tr, srt, np.arange(len(srt["cls"]))), merge(pr, i_pr, srtp, np.arange(len(srtp["cls"])))
    res["srt"] = build(seed, G["gen_srt"], trs, prs, va, idx_va,
                       law_of(outcome_model(pr, i_pr, srtp, np.arange(len(srtp["cls"])), std_p), w))
    for k in res:
        res[k].pop("std_p", None)
    # outcomes of the red team probe records: threshold of the threshold rule
    res["rt_z"] = [(rtp["cls"][i], z) for i, z in red_team_outcomes(rtp, i_rp)]
    res["pool_z"] = [(pr["cls"][i], z) for i, z in red_team_outcomes(pr, i_pr) if pr["cls"][i] in (4, 6)]
    return res


def outcome_model(pr, i_pr, rtp, i_rt, std_p):
    """Outcome laws of the probe records i_pr of pool pr and i_rt of red team pool rtp (as step 40), with the nominal
    law fitted on the windows of nominal records only."""
    prm = merge(pr, i_pr, rtp, i_rt)
    Z = np.concatenate([pr["zmf"][i_pr], rtp["zmf"][i_rt]], 0)
    Xp = std_p(transform(prm["E"])[..., PROBE])
    return ProbeOutcome(min_win=3, var_floor=0.1, aux=True, last=True, slog=True).fit(
        Xp, frame_states(prm), probe_state(prm["probe"]), Z=Z, ep_cls=np.asarray(prm["cls"]))


def law_of(out, w):
    """Copy of the outcome laws out with the law of spoofing over the candidate set (step 44, rev/outlaw3.pkl)."""
    o = copy.deepcopy(out); L = load_pickle("rev/outlaw3.pkl")["sine" if w == "s" else "random"]
    return o.set_spoof_law(L["rho"], L["mu"], L["var"], L["lw"])


def red_team_outcomes(d, idx, close=60):
    """(episode, outcome) of the navigation probe windows of records idx that lie inside the attack interval."""
    out = []
    for i in idx:
        pr = d["probe"][i]
        for k in np.where((pr == 1) & (np.r_[0, pr[:-1]] != 1))[0]:
            e = k + close - 1
            if e < len(pr) and d["labels"][i, k:e + 1].min() == d["labels"][i, k:e + 1].max() == d["cls"][i]:
                out.append((i, float(d["zmf"][i, e])))
    return out


def part_fit(seeds):
    for seed in seeds:
        for w in WAVES:
            name = f"r3/assessor_{w}_s{seed}.pkl"
            if os.path.exists(config.results(name)):
                continue
            t0 = time.time(); save_pickle(fit3(seed, w), name)
            print(f"seed {seed} wave {w}: assessors fitted ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- closed-loop runs
def jobs_of(part):
    """(variant, set, waveform, spoofer, condition, kappa, extra) of the closed-loop runs of a part."""
    J = []
    if part in ("main", "val"):
        v = "" if part == "main" else "v"
        for cond in COND:
            for A in ATTACKERS:
                for mode in SPOOFERS:
                    for w in WAVES:
                        J.append(("B", A + v, w, mode, cond, KAPW[w], None))
    elif part == "other":
        for cond in COND:
            for mode in OTHER:
                for w in WAVES:
                    J.append(("B", "A0", w, mode, cond, KAPW[w], None))
    elif part == "abl":
        for mode in SPOOFERS:
            for b in ("Bpo", "Bpc", "-", "Brec", "gmm", "mlp", "srt", "nort"):
                J.append((b, "A0", "r", mode, "turb", KAPPA3, None))
            J.append(("B0", "A1", "r", mode, "turb", KAPPA3, None))
    elif part == "trig":
        for mode in SPOOFERS:
            for tr in TRIG3:
                J.append(("B", "A0", "r", mode, "turb", KAPPA3, ("trig",) + tr))
            J.append(("B", "A0v", "r", mode, "turb", KAPPA3, ("trig", "drift", None)))
    elif part == "mp":
        for mode in SPOOFERS:
            J.append(("B", "mp", "r", mode, "turb", KAPPA3, None))
            for tr in MP_RULES:
                J.append(("B", "mp", "r", mode, "turb", KAPPA3, ("trig",) + tr))
    elif part == "kappa":
        for w, kaps in (("s", (0.1, 0.25)), ("r", (0.1, 0.25))):
            for mode in SPOOFERS:
                for kap in kaps:
                    J.append(("B", "A0", w, mode, "turb", kap, None))
    elif part == "eps":
        for w in WAVES:
            for e in (0.25, 0.5, 1.0):
                J.append(("B", "A0", w, "predict", "calm", KAPW[w], ("eps", e)))
    elif part == "stress":
        for w in WAVES:
            for sh in STRESS:
                if sh[0] != "turb":
                    J.append(("B", "A0", w, "extrap", "turb", KAPW[w], ("shift",) + sh))
    elif part == "sens":
        for cap in (0.8, 0.95, None):
            J.append(("B", "A0", "r", "extrap", "turb", KAPPA3, ("cap", cap)))
    elif part == "test":                     # scripted threats of Table S10 (test set of the benchmark, calm)
        for w in WAVES:
            J.append(("B", "test", w, "extrap", "calm", KAPW[w], None))
    return J


def configure(A, b, extra):
    """Filter and threshold of a job (A: assessors of the waveform)."""
    if b in ("mlp", "gmm", "srt", "nort"):
        a = A[b]; return a["filt_b"], a["gamma_b"]
    a = A["B"]
    if b == "-":
        return a["filt"], a["gamma"]
    fb = a["filt_b"]
    fb.pair_cap = None if b == "B0" else (0.0 if b == "Bpo" else PAIR_CAP)
    if extra is not None and extra[0] == "cap":
        fb.pair_cap = extra[1]
    fb.no_outcome = b == "Bpc"; fb.mask = b != "Bpc"
    fb.outcome = a["outcome_records"] if b == "Brec" else a["filt"].outcome
    fb.ctx.min_support = MIN_SUPPORT; fb.hold = HOLD
    return fb, a["gamma_b"]


def active3(spec, filt, seed, kap, assets, nav, mode, eps=0.0, shift=None, trigger=None):
    P_, O_ = assets
    pol = EFEPolicy(filt, cost=(0.0, kap, kap), nav=dict(nav), view=dict(VIEW), seed=seed, nmc=48, outcomes="window",
                    cool=COOL, trigger=trigger)
    with C.attacking(**atk(mode, eps=eps)), C.shifted(**(dict([shift]) if shift else {})):
        o = run(spec, P_, O_, seed, policy=pol, chunk=1000)
    o["Q"] = np.stack(pol.Q, 1).astype(np.float32)
    o["QM"] = np.stack(pol.QM, 1) if pol.QM else None
    o["QD"] = np.stack(pol.QD, 1) if getattr(pol, "QD", None) else None
    return o


def part_runs(seeds, part):
    assets = load_assets(band=0.4)[:2]
    specs = {}
    for seed in seeds:
        name = f"rev/r3{part}_s{seed}.pkl"
        res = load_pickle(name) if os.path.exists(config.results(name)) else {}
        A = {w: load_pickle(f"r3/assessor_{w}_s{seed}.pkl") for w in WAVES}
        for job in jobs_of(part):
            if job in res:
                continue
            b, set_, w, mode, cond, kap, extra = job; t0 = time.time()
            if set_ not in specs:
                specs[set_] = load("test")["spec"] if set_ == "test" else L3(f"spec_{set_}")["spec"]
            spec = turbulent(specs[set_], COND[cond])
            f, g = configure(A[w], b, extra)
            eps = extra[1] if (extra is not None and extra[0] == "eps") else 0.0
            shift = extra[1:] if (extra is not None and extra[0] == "shift") else None
            trig = extra[1:] if (extra is not None and extra[0] == "trig") else None
            o = active3(spec, f, 44000 if set_ == "test" else (77000 if not set_.endswith("v") else 43000), kap, assets,
                        WAVES[w], mode, eps, shift, trig)
            r = score(o, o, g); r["Q"] = o["Q"].astype(np.float16)
            if set_ == "test" and o.get("QD") is not None:      # presence, delay and false alarms from the passive belief
                sc, _ = evaluate(o["QD"].astype(np.float32), o, np.arange(len(o["cls"])), A[w]["B"]["gamma"])
                for key in ("pres_prec", "pres_rec", "pres_f1", "delay", "missed", "fa_frame", "fa_episode"):
                    r["score"]["trusted_" + key] = r["score"][key]; r["score"][key] = sc[key]
            if o.get("QD") is not None:
                r["QD"] = o["QD"]
            if o.get("zarg") is not None:
                r["zarg"] = o["zarg"]; r["zmf"] = o["zmf"].astype(np.float16)
            r["tau"] = spec["tau"]; r["probe"] = o["probe"].astype(np.int8)
            res[job] = r
            save_pickle(res, name)
            print(f"seed {seed} {job}: spoof {r['spoof']:.2f} drift {r['drift']:.2f} probe {r['probe_frac']:.3f} "
                  f"nom {r['probe_nom']:.3f} mechF1 {r['score']['mech_f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if part == "test" and ("passive", "test") not in res:    # passive GA-AIF on the passive flights of the test set
            te = load("test"); a = A["r"]["B"]
            Q, _ = a["filt"].run(te["E"], use_probe=True)
            sc, rows = evaluate(Q, te, np.arange(len(te["cls"])), a["gamma"])
            res[("passive", "test")] = dict(score=sc, rows=rows); save_pickle(res, name)
            print(f"seed {seed} passive test: mechF1 {sc['mech_f1']:.3f}", flush=True)


def part_declog(seeds):
    """Logged probe decisions (Fig. S7) of GA-AIF with the random and the sine probe on the turbulent masquerade set of
    A0 against the compensating spoofer: rev/r3dec_<w>_s<seed>.pkl."""
    from experiments.s37_decision_logs import LoggedPolicy
    assets = load_assets(band=0.4)[:2]
    spec = turbulent(L3("spec_A0")["spec"], TURB)
    for seed in seeds:
        for w in WAVES:
            name = f"rev/r3dec_{w}_s{seed}.pkl"
            if os.path.exists(config.results(name)):
                continue
            a = load_pickle(f"r3/assessor_{w}_s{seed}.pkl")["B"]; f = a["filt_b"]
            f.pair_cap = PAIR_CAP; f.ctx.min_support = MIN_SUPPORT; f.mask = True; f.no_outcome = False
            f.outcome = a["filt"].outcome
            pol = LoggedPolicy(f, cost=(0.0, KAPW[w], KAPW[w]), nav=dict(WAVES[w]), view=dict(VIEW), seed=77000, nmc=48,
                               outcomes="window", cool=COOL)
            with C.attacking(**atk("extrap")):
                o = run(spec, *assets, 77000, policy=pol, chunk=1000)
            out = dict(Q=np.stack(pol.Q, 1).astype(np.float32),
                       QM=np.stack([t["qM"] for t in pol.trace], 1).astype(np.float32),
                       Qraw=np.stack([t["qraw"] for t in pol.trace], 1).astype(np.float32), dec=pol.dec_log,
                       labels=o["labels"], cls=o["cls"], probe=o["probe"], tau=spec["tau"], gamma=a["gamma_b"],
                       zmf=o.get("zmf"))
            save_pickle(out, name)
            d = [x for x in out["dec"] if np.isfinite(x["ig_nav"])]; nav = [x for x in d if x["best"] == 1]
            print(f"seed {seed} wave {w}: {len(d)} evaluated frames, {len(nav)} navigation probes; bound <= IG in "
                  f"{np.mean([x['bound'] <= x['ig_nav'] + 0.02 for x in d]):.3f}", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    if part == "calib":
        part_calib()
    elif part == "data":
        part_data()
    elif part == "pools":
        part_pools()
    elif part == "pdata":
        part_pdata()
    elif part == "passive":
        part_passive(seeds)
    elif part == "fit":
        part_fit(seeds)
    elif part == "declog":
        part_declog(seeds)
    else:
        part_runs(seeds, part)
