"""Shared helpers of the experiment scripts.

Assets and data      :func:`load_assets`, :func:`load`, specifications and closed-loop runs
Scarce splits        :func:`select`, :func:`select_seeded`, :func:`merge` (regimes S1 to S5, protocols)
Fitting GA-AIF       :func:`prep`, :func:`pick_filter`, :func:`fit_assessor`
Evaluation           :func:`evaluate`, :func:`classifier_Q`, :func:`window_comparators`

All results are read from and written to ``config.RESULTS``. Small pretrained
assets (detector, patches, attacker, a fitted assessor) are also looked up in
``config.ASSETS``, so the demo and partial reruns work without the full pipeline.
"""
import os
import pickle
import time

import numpy as np

import config
from sim import core as C
from method.assessor import (Emission, HybridEmission, Filter, Standardizer, fit_transition, transform, state_of,
                             probe_state, MAIN, PROBE, NS)
from method.vaegan import ACVAEGAN
from method import metrics as MT
from method import baselines as BL

RES = config.RESULTS
SCARCE = [6, 7, 8, 9, 10]                 # information and intelligence mechanisms with scarce records
ALL_MISSIONS = (0, 1, 2, 3)
PROTOCOLS = {"iid": ((0, 1, 2, 3), (0, 1, 2, 3)),     # (training missions, test missions)
             "heldout": ((0, 1, 2), (3,))}            # held-out protocol: test on the multiharmonic route
NAV = dict(omega=6.25, amp=2.0, dur=5.0)  # navigation probe: lateral tone, 6.25 rad/s, 2 m/s^2, 5 s
NAV_R = dict(omega=6.25, amp=2.0, dur=5.0, wave=1, hold=0.1)   # stage 2: random probe, same RMS, values held 0.1 s
VIEW = dict(amp=1.5, dur=3.0)             # viewpoint probe: 1.5 m climb along a half sine, 3 s


# ----------------------------------------------------------------------------- files
def find(name):
    """Path of a result file; falls back to the shipped assets directory."""
    p = os.path.join(RES, name)
    if not os.path.exists(p) and os.path.exists(os.path.join(config.ASSETS, name)):
        return os.path.join(config.ASSETS, name)
    return p


def load_pickle(name):
    """Load a pickle from the results directory (or from the assets)."""
    with open(find(name), "rb") as fh:
        return pickle.load(fh)


def save_pickle(obj, name):
    """Write a pickle to the results directory; returns its path."""
    path = config.results(name)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
    return path


def load_assets(band=0.4):
    """Detector weights, OOD statistics of the detector features and the EOT patch of altitude band ``band``."""
    P = load_pickle("detector.pkl")
    O = load_pickle("ood_stats.pkl")
    pat = load_pickle("patches.pkl")
    return P, O, pat[band]


def load(name):
    """Closed-loop dataset ``data_<name>.pkl`` (train, probe, val, test, masq, redteam_train, redteam_probe)."""
    return load_pickle(f"data_{name}.pkl")


def attacker_checkpoint():
    """Checkpoint of the attacker used for the masquerade set and the red team.

    It is the checkpoint whose records are hardest to tell from drift for fresh
    passive detectors at zero natural excitation (smallest maximum accuracy of
    the CNN and XGBoost detectors in results/gan_ceiling.pkl); it is 600 in the paper.
    """
    rows_ = load_pickle("gan_ceiling.pkl")
    cand = [(max(r[3], r[4]), r[1]) for r in rows_ if r[0] == "iter" and r[2] == 0.0 and r[1] > 0]
    return min(cand)[1]


def load_generator(ckpt=600):
    """Generator checkpoint of the masquerade attacker (checkpoint 600 builds the red team)."""
    import jax
    import jax.numpy as jnp
    G = load_pickle("gan_attacker.pkl")
    return jax.tree_util.tree_map(jnp.asarray, G["saved"][ckpt])


# ----------------------------------------------------------------------------- specifications and runs
class ScriptedProbes:
    """Random admissible probes, used to collect probe-conditioned training data (probe set)."""

    def __init__(self, seed, p_nav=0.04, p_view=0.15, nav=NAV, view=VIEW, omega=None, cool=None):
        self.rng = np.random.default_rng(seed); self.p_nav = p_nav; self.p_view = p_view
        self.nav = nav; self.view = view; self.omega = omega; self.cool = cool

    def __call__(self, k, e_k, pr_k, idle):
        N = e_k.shape[0]
        rmin = np.exp(e_k[:, 22])
        u = self.rng.uniform(size=N)
        nav = idle & (rmin > 8.0) & (u < self.p_nav)
        view = idle & (rmin > 5.0) & (rmin < 14.0) & (u >= self.p_nav) & (u < self.p_nav + self.p_view)
        typ = np.where(nav, 1, np.where(view, 2, 0))
        om = self.nav["omega"] if self.omega is None else self.omega
        return dict(type=typ, omega=np.where(nav, om, 0.0), amp=np.where(nav, self.nav["amp"], np.where(view, self.view["amp"], 0.0)),
                    dur=np.where(nav, self.nav["dur"], np.where(view, self.view["dur"], 0.0)),
                    wave=np.where(nav, self.nav.get("wave", 0), 0), hold=np.full(N, self.nav.get("hold", 0.1)),
                    **({} if self.cool is None else dict(cool=np.full(N, self.cool))))


def build_specs(seed, reps_per_class, missions=ALL_MISSIONS, patch=None):
    """Specifications with ``reps_per_class[c]`` episodes of class c on every mission."""
    rng = np.random.default_rng(seed)
    parts = []
    for c, r in reps_per_class.items():
        if r > 0:
            parts.append(C.make_specs(rng, [c], list(missions), r))
    sp = concat_specs(parts)
    sp = C.apply_vision_threats(sp, rng, patch)
    return sp


def concat_specs(parts):
    """Concatenate episode specifications."""
    out = {}
    for k in parts[0]:
        if k == "N":
            out[k] = sum(p["N"] for p in parts)
        elif parts[0][k] is None:
            out[k] = None
        else:
            out[k] = np.concatenate([p[k] for p in parts], 0)
    return out


def subset_spec(sp, idx):
    """Episodes ``idx`` of a specification."""
    out = {}
    for k, v in sp.items():
        if k == "N":
            out[k] = len(idx)
        elif v is None:
            out[k] = None
        else:
            out[k] = v[idx]
    return out


def run(sp, P, O, seed, policy=None, chunk=400, record=False):
    """Simulate a specification in chunks of episodes (memory); returns the concatenated outputs."""
    outs = []
    for s in range(0, sp["N"], chunk):
        idx = np.arange(s, min(s + chunk, sp["N"]))
        sub = subset_spec(sp, idx)
        if hasattr(policy, "reset"):
            policy.reset(len(idx))
        t = time.time()
        o = C.simulate(sub, P, O, policy=policy, rng_seed=seed + s, record=record)
        outs.append(o)
        print(f"    simulated {idx[-1]+1}/{sp['N']} in {time.time()-t:.0f}s", flush=True)
    res = {}
    for k in outs[0]:
        res[k] = np.concatenate([o[k] for o in outs], 0)
    return res


def reshaped_spoofing(sp, gp, rng, exc=None):
    """Replace the scripted spoofer of every episode by the generator ``gp`` (pull-off and signal pattern)."""
    import jax.numpy as jnp
    from method import attacker as AT
    ctx = AT.sample_context(rng, sp["N"]) if exc is None else AT.sample_context(rng, sp["N"], exc=exc)
    ctx["alpha"] = jnp.asarray(sp["alpha"])
    ctx["dirn"] = jnp.asarray(np.arctan2(sp["spoof_dir"][:, 1], sp["spoof_dir"][:, 0]))
    b, cn0 = AT.generate(gp, ctx)
    sp["spoof_prof"] = np.asarray(b); sp["spoof_cn0"] = np.asarray(cn0)
    return sp


# ----------------------------------------------------------------------------- splits
def frame_states(d):
    """Latent state of every frame (N, K) from the labels and the grade of each episode."""
    return state_of(d["labels"], d["grade"][:, None] * np.ones_like(d["labels"]))


def select(d, n_scarce, missions=ALL_MISSIONS):
    """Keep the first ``n_scarce`` episodes per mission of each scarce mechanism (seed-0 split)."""
    keep = np.isin(d["mission"], missions)
    for c in SCARCE:
        for m in missions:
            idx = np.where((d["cls"] == c) & (d["mission"] == m))[0]
            keep[idx[n_scarce:]] = False
    return np.where(keep)[0]


def select_seeded(d, n, missions, seed):
    """Scarce split of a seed: seed 0 keeps the first episodes, other seeds draw them at random."""
    keep = np.isin(d["mission"], missions)
    rng = np.random.default_rng(1000 + seed)
    for c in SCARCE:
        for m in missions:
            idx = np.where((d["cls"] == c) & (d["mission"] == m))[0]
            if seed > 0:
                idx = rng.permutation(idx)
            keep[idx[n:]] = False
    return np.where(keep)[0]


def select_all(d, n, missions, seed):
    """Every class keeps ``n`` episodes per mission (learning curve beyond the base pool of 12)."""
    keep = np.zeros(len(d["cls"]), bool)
    rng = np.random.default_rng(1000 + seed)
    for c in np.unique(d["cls"]):
        for m in missions:
            idx = np.where((d["cls"] == c) & (d["mission"] == m))[0]
            if seed > 0:
                idx = rng.permutation(idx)
            keep[idx[:n]] = True
    return np.where(keep)[0]


def concat_sets(d1, d2):
    """Concatenate two closed-loop datasets episode-wise (base pool and its extension)."""
    out = {}
    for k, v in d1.items():
        out[k] = concat_specs([v, d2[k]]) if k == "spec" else np.concatenate([v, d2[k]], 0)
    return out


def merge(d1, i1, d2, i2):
    """Concatenate episodes i1 of d1 and i2 of d2 (used to add red team records)."""
    out = {}
    for k in ("E", "labels", "grade", "probe", "cls", "mission"):
        out[k] = np.concatenate([d1[k][i1], d2[k][i2]], 0)
    return out


# ----------------------------------------------------------------------------- fitting GA-AIF
def prep(tr, pr, idx_tr, idx_pr):
    """Standardisers, training frames, mixture emission and Markov prior from a training and a probe pool.

    The passive frames combine the training pool and the probe pool (every second
    frame); the probe factor is fitted on the probe pool, where probes were issued
    at random.
    """
    Xtr = transform(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
    Xpr = transform(pr["E"][idx_pr]); Spr = frame_states(pr)[idx_pr]; PIpr = probe_state(pr["probe"][idx_pr])
    std_m = Standardizer().fit(Xtr[Str == 0][:, MAIN])
    std_p = Standardizer().fit(Xpr[(Spr == 0) & (PIpr == 0)][:, PROBE])
    Xm = np.concatenate([std_m(Xtr[:, ::2][..., MAIN]).reshape(-1, len(MAIN)),
                         std_m(Xpr[:, ::2][..., MAIN]).reshape(-1, len(MAIN))])
    sm = np.concatenate([Str[:, ::2].ravel(), Spr[:, ::2].ravel()])
    Xp = std_p(Xpr[..., PROBE]).reshape(-1, len(PROBE))
    em = Emission().fit(Xm, sm, Xp, Spr.ravel(), PIpr.ravel())
    A = fit_transition([s for s in Str])
    return dict(std_m=std_m, std_p=std_p, Xm=Xm, sm=sm, em=em, A=A)


def pick_filter(em, P, va, idx_va, temps):
    """Select the evidence temperature and the alarm threshold on the validation set.

    The score is the validation mechanism macro-F1 plus half the presence F1.
    Returns the filter and the threshold gamma.
    """
    best = None
    for T in temps:
        f = Filter(em, P["A"], P["std_m"], P["std_p"], Te=T)
        Q, _ = f.run(va["E"][idx_va], use_probe=True)
        sc = MT.summarize_events(MT.event_attribution(Q, va["labels"][idx_va], va["cls"][idx_va], va["grade"][idx_va]))
        Pp = 1 - Q[..., 0]
        g = MT.best_gamma(Pp, va["labels"][idx_va])
        pf = MT.presence(Pp, va["labels"][idx_va], g)[2]
        s = sc["mech_f1"] + 0.5 * pf
        if best is None or s > best[0]:
            best = (s, f, g)
    return best[1], best[2]


def fit_assessor(tr, pr, va, idx_tr, idx_pr, idx_va, seed=0, temps=(1.0, 2.0, 4.0), verbose=True):
    """Fit GA-AIF: AC-VAEGAN likelihood, probe factor, Markov prior, temperature and alarm threshold.

    Returns the filter, the alarm threshold and the AC-VAEGAN.
    """
    t0 = time.time()
    P = prep(tr, pr, idx_tr, idx_pr)
    gen = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(P["Xm"], P["sm"], iters=4000, seed=seed + 1)
    em = HybridEmission(gen, np.full(NS, 1.0 / NS), P["em"])
    filt, gamma = pick_filter(em, P, va, idx_va, temps)
    if verbose:
        print(f"   fitted in {time.time()-t0:.0f}s, T={filt.Te}, gamma={gamma:.2f}", flush=True)
    return filt, gamma, gen


def classifier_Q(gen, std_m, E):
    """Frame-wise state probabilities of the AC-VAEGAN classifier head (the classifier comparator)."""
    X = std_m(transform(E)[..., MAIN])
    return gen.classify(X.reshape(-1, len(MAIN))).reshape(X.shape[:2] + (NS,))


# ----------------------------------------------------------------------------- evaluation
def evaluate(Q, d, idx, gamma):
    """Episode attribution and online presence scores of beliefs Q on episodes ``idx`` of dataset d."""
    lab = d["labels"][idx]; cls = d["cls"][idx]; gr = d["grade"][idx]
    rows = MT.event_attribution(Q, lab, cls, gr)
    sc = MT.summarize_events(rows)
    P = 1 - Q[..., 0]
    pr, rc, f1 = MT.presence(P, lab, gamma)
    dl, missed = MT.detection_delays(P, lab, cls, gamma)
    df1, dacc = MT.domain_frame_f1(Q, lab)
    fa_frame, fa_ep = MT.nominal_false_alarm(P, cls, gamma)
    sc.update(pres_prec=pr, pres_rec=rc, pres_f1=f1, delay=float(np.mean(dl)) if len(dl) else np.nan, missed=missed,
              dom_frame_f1=df1, dom_frame_acc=dacc, fa_frame=fa_frame, fa_episode=fa_ep,
              spoof_vs_drift=MT.pair_accuracy(rows, 6, 4), patch_vs_camo=MT.pair_accuracy(rows, 9, 5),
              bkdr_vs_camo=MT.pair_accuracy(rows, 10, 5))
    return sc, rows


def window_comparators(tr, va, te, idx_tr, idx_va, idx_te, which, seed, stride, extra_sets, tcn_iters=3000):
    """Train and evaluate the window comparators (RF, XGB, TCN) on the same scarce pool.

    ``extra_sets`` maps a name to further datasets (e.g. the masquerade set) that
    are evaluated with the threshold fitted on the validation set.
    """
    out = {}
    Ftr = BL.window_features(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
    mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0); sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-3
    nz = lambda F: (F - mu) / sd
    Xf = nz(Ftr[:, ::stride]).reshape(-1, Ftr.shape[-1]); yf = Str[:, ::stride].ravel()
    Fva = nz(BL.window_features(va["E"][idx_va])); Fte = nz(BL.window_features(te["E"][idx_te]))
    Fx = {k: nz(BL.window_features(d["E"])) for k, d in extra_sets.items()}
    for name in which:
        t0 = time.time()
        if name in ("XGB", "RF"):
            m = (BL.XGB() if name == "XGB" else BL.RF()).fit(Xf, yf, seed=seed)
            prob = lambda F: m.proba(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2] + (NS,))
        else:
            Xs = (Ftr[..., :26] - mu[:26]) / sd[:26]
            nn_, kk = np.meshgrid(np.arange(Xs.shape[0]), np.arange(0, Xs.shape[1], 3), indexing="ij")
            W = BL.LazyWindows(Xs, nn_.ravel(), kk.ravel())
            m = BL.TCN().fit(W, Str[nn_.ravel(), kk.ravel()], iters=tcn_iters, seed=seed)
            prob = lambda F: m.proba_seq(F[..., :26])
        g = MT.best_gamma(1 - prob(Fva)[..., 0], va["labels"][idx_va])
        sc, rows = evaluate(prob(Fte), te, idx_te, g)
        out[name] = dict(score=sc, rows=rows, time=time.time() - t0)
        for k, F in Fx.items():
            d = extra_sets[k]
            s2, r2 = evaluate(prob(F), d, np.arange(len(d["cls"])), g)
            out[name][k] = dict(score=s2, rows=r2)
        print(f"   {name}: {time.time()-t0:.0f}s mechF1 {sc['mech_f1']:.3f}", flush=True)
    return out


def summary_line(sc):
    """One-line summary of a score dict."""
    return (f"mechF1 {sc['mech_f1']:.3f} domAcc {sc['dom_acc']:.3f} gradeAcc {sc['grade_acc']:.3f} "
            f"presF1 {sc['pres_f1']:.3f} delay {sc['delay']:.2f} spoof/drift {sc['spoof_vs_drift']:.2f} "
            f"patch/lowvis {sc['patch_vs_camo']:.2f} bkdr/lowvis {sc['bkdr_vs_camo']:.2f}")
