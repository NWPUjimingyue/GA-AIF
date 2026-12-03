"""Step 21: validation of the passive part on the real flights of RflyMAD (Section V-E).

Flights are split into five folds stratified by mechanism; every fold serves once
as the test set, and a fifth of the remaining flights validates the evidence
temperature and the alarm threshold. Two regimes are run:

    full     every training flight
    scarce   four training flights per fault mechanism, all fault-free flights
    n8, n16  eight or sixteen training flights per fault mechanism (learning curve, Section S4-D)
    hil      every real training flight plus every hardware-in-the-loop flight of RflyMAD
    hilonly  hardware-in-the-loop flights only (transfer from simulation to the real flights)
    hiln8, hiln16, hilscarce  the real flights of n8, n16 or scarce plus every HIL flight
             Validation and test flights are real in every regime; each domain is standardized with
             its own nominal frames. HIL evidence: method/rfly_extract_ulog.py into real/feat_hil.

GA-AIF uses the same components as on the benchmark (AC-VAEGAN likelihood or
mixture likelihood, Markov prior, evidence temperature, belief filter) on the
seven mechanisms of the real flights. The comparators are those of Table I.
Frame models (GA-AIF, the AC-VAEGAN classifier, the MLP, XGBoost and the random
forest) receive the 25 channels with their causal one-second mean and standard
deviation; the sequence models (TCN, InceptionTime, PatchTST, TimesNet) receive
the last 32 frames of the 25 channels. The AC-VAEGAN classifier is the
classifier head of the AC-VAEGAN fitted for GA-AIF. The temperature grid is
wider than on the benchmark because the overlapping one-second windows make
consecutive frames more correlated.

The paper runs every method in the full regime and every method except PatchTST and
TimesNet, the two slowest, in the scarce regime.

Input: one evidence file per flight in $GAAIF_RESULTS/real/feat, written by method/rfly_extract.py
Usage: python -m experiments.s21_real_flight REGIME FOLD [METHODS]
Outputs: sweep/real_<regime>_f<fold>_<method>.pkl
"""
import os
import sys
import time
import pickle
import warnings

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
import config
from method.realdata import load, Prep, NM
from method.rfly_extract import CHANNELS
from method.vaegan import ACVAEGAN
from method import baselines as BL
from method.deep_baselines import MODELS
from method import evidential as EV

ROOT = os.path.join(config.RESULTS, "real")
DROP = ["pos_err_xy", "pos_err_z", "batt_v", "batt_i"]
KEEP = [i for i, c in enumerate(CHANNELS) if c not in DROP]
NSC = 4
STRIDE = 2
HSUB = 3            # HIL flights enter the training frames on a three times coarser grid
ITERS_DEEP = 2000
TEMPS = (1.0, 2.0, 4.0, 8.0, 16.0)
METHODS = ["GA-AIF", "ACVAEGAN-C", "GA-AIF-mix", "MLP", "XGB", "RF", "TCN", "InceptionTime", "PatchTST", "TimesNet",
           "GA-AIF-B", "EDL", "TMC", "EKNN"]
K_TRUST = 200          # reference frames of the local reliability (belief reasoning, GA-AIF-B)
# views of TMC: control and actuation, inertial sensors, magnetometer and barometer, GNSS, filter test ratios
VIEW_NAMES = [["vel_err", "att_err", "rate_err", "mot_mean", "mot_spread", "mot_maxdev", "thrust_sp"],
              ["acc_dev", "acc_std", "gyr_std", "vibe_acc", "vibe_gyr"],
              ["mag_dev", "mag_std", "inn_mag", "baro_dev", "inn_baro"],
              ["gps_eph", "gps_sats", "inn_gps_pos", "inn_gps_vel"], ["tr_vel", "tr_pos", "tr_hgt", "tr_mag"]]
EV_GRID = [dict(act="relu", lam_max=1.0), dict(act="relu", lam_max=0.1), dict(act="softplus", lam_max=0.1)]


# ----------------------------------------------------------------------------- data and splits
def flights():
    F, skipped = load(os.path.join(ROOT, "feat"))
    return F, skipped


def hil_flights():
    """Hardware-in-the-loop flights of RflyMAD (training only), extracted to real/feat_hil."""
    H, skipped = load(os.path.join(ROOT, "feat_hil"))
    return H, skipped


def splits(F, regime, fold, seed=0):
    """Indices of the training, validation and test flights of a fold."""
    y = np.array([f["mech"] for f in F]); g = np.arange(len(F))
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    tr_all, te = list(skf.split(np.zeros(len(F)), y, g))[fold]
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed + fold)
    a, b = next(sss.split(np.zeros(len(tr_all)), y[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if regime == "scarce":
        rng = np.random.default_rng(100 + fold)
        keep = [i for i in tr if y[i] == 0]
        for m in range(1, NM):
            idx = [i for i in tr if y[i] == m]
            keep += list(rng.choice(idx, size=min(NSC, len(idx)), replace=False))
        tr = np.array(sorted(keep))
    elif regime.startswith("n"):                      # learning curve: n<k> keeps k flights per fault mechanism
        k = int(regime[1:]); rng = np.random.default_rng(200 + fold)
        keep = [i for i in tr if y[i] == 0]
        for m in range(1, NM):
            idx = rng.permutation([i for i in tr if y[i] == m])
            keep += list(idx[:k])                     # nested: n8 is a subset of n16
        tr = np.array(sorted(keep))
    return tr, va, te


def reference_flights(F, va, regime, fold):
    """Reference flights of belief reasoning: the validation flights, with scarce training at most NSC per fault
    mechanism (the training budget), so that belief reasoning sees no more labeled faults than training."""
    if regime == "full":
        return va
    y = np.array([F[i]["mech"] for i in va]); rng = np.random.default_rng(300 + fold)
    keep = [i for i, m in zip(va, y) if m == 0]
    for m in range(1, NM):
        idx = [i for i, mm in zip(va, y) if mm == m]
        keep += list(rng.choice(idx, size=min(NSC, len(idx)), replace=False))
    return np.array(sorted(keep))


def window_feats(X):
    """Current frame and causal 1-s mean and standard deviation (K, 3C)."""
    K, C_ = X.shape
    cs = np.cumsum(np.vstack([np.zeros((1, C_)), X]), 0); cs2 = np.cumsum(np.vstack([np.zeros((1, C_)), X ** 2]), 0)
    k = np.arange(K); lo = np.maximum(0, k - 9); n = (k - lo + 1)[:, None]
    m = (cs[k + 1] - cs[lo]) / n; v = (cs2[k + 1] - cs2[lo]) / n - m ** 2
    return np.hstack([X, m, np.sqrt(np.maximum(v, 0))]).astype(np.float32)


def fit_transition(seqs, pseudo=0.25):
    Cn = np.full((NM, NM), pseudo)
    for s in seqs:
        np.add.at(Cn, (s[:-1], s[1:]), 1.0)
    return Cn / Cn.sum(1, keepdims=True)


def run_filter(ll, A, Te, q0, B=None):
    """Forward recursion of Lemma 1 on log-likelihoods ll (K, NM); with reliabilities B (K, NM) every belief is
    discounted and mapped back by the plausibility transformation (belief reasoning, Section III-E)."""
    lA = np.log(A); lq = np.log(q0); Q = np.zeros_like(ll)
    for k in range(len(ll)):
        lj = logsumexp(lq[:, None] + lA, 0) + ll[k] / Te
        lq = lj - logsumexp(lj)
        if B is not None:
            lq = np.log(EV.trust(np.exp(lq), B[k]) + 1e-300)
        Q[k] = np.exp(lq)
    return Q


# ----------------------------------------------------------------------------- evaluation
def best_gamma(Ps, ys, grid=np.linspace(0.3, 0.99, 47)):
    P = np.concatenate(Ps); y = np.concatenate(ys) > 0
    f = []
    for g in grid:
        p = P >= g; tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(grid[int(np.argmax(f))])


def score(Qs, F_te, gamma):
    """Attribution, presence and delay scores of beliefs Qs on test flights F_te."""
    c, ch, rows = [], [], []
    for Q, f in zip(Qs, F_te):
        if f["mech"] > 0:
            m = f["y"] == f["mech"]
            q = Q[m].mean(0).copy(); q[0] = 0
            c.append(f["mech"]); ch.append(int(np.argmax(q)))
            rows.append(dict(name=f["name"], c=f["mech"], c_hat=ch[-1], p=q / max(q.sum(), 1e-12)))
    c, ch = np.array(c), np.array(ch)
    P = np.concatenate([1 - Q[:, 0] for Q in Qs]); y = np.concatenate([f["y"] for f in F_te]) > 0
    p = P >= gamma; tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    delays, missed = [], 0
    for Q, f in zip(Qs, F_te):
        if f["mech"] == 0:
            continue
        k0 = np.where(f["y"] > 0)[0][0]
        hit = np.where(1 - Q[k0:, 0] >= gamma)[0]
        if len(hit):
            delays.append(hit[0] / 10.0)
        else:
            missed += 1
    return dict(mech_f1=f1_score(c, ch, labels=list(range(1, NM)), average="macro", zero_division=0),
                mech_acc=float((c == ch).mean()),
                per_class_f1=f1_score(c, ch, labels=list(range(1, NM)), average=None, zero_division=0),
                pres_f1=2 * tp / max(2 * tp + fp + fn, 1), fa_frame=fp / max((~y).sum(), 1),
                delay=float(np.median(delays)) if delays else np.nan, missed=missed, n=len(c)), rows


# ----------------------------------------------------------------------------- methods
def _norm(p):
    p = np.maximum(p, 0); return p / np.maximum(p.sum(1, keepdims=True), 1e-12)


def seq_windows(Xs, step=3, L=32):
    """Causal windows of L frames ending at every step-th frame of each flight."""
    W, idx = [], []
    for X in Xs:
        Xp = np.vstack([np.repeat(X[:1], L - 1, 0), X])
        ks = np.arange(0, len(X), step)
        W.append(np.stack([Xp[k:k + L] for k in ks])); idx.append(ks)
    return np.concatenate(W).astype(np.float32), idx


def seq_proba_many(m, Xd, chunk=4096, L=32):
    """Mechanism probabilities of a sequence model for many flights at once: the causal windows of
    the flights are streamed through shared chunks of one compiled shape, so memory stays bounded."""
    import jax
    import jax.numpy as jnp
    p, st = m.params, m.state
    f = jax.jit(lambda x: jax.nn.softmax(m.apply(p, st, x, False, None)[0], -1))
    keys = list(Xd)
    C = Xd[keys[0]].shape[1]
    out = {i: np.zeros((len(Xd[i]), NM), np.float32) for i in keys}
    buf = np.zeros((chunk, L, C), np.float32); dst = []

    def flush(n):
        r = _norm(np.asarray(f(jnp.asarray(buf)))[:n, :NM])
        a = 0
        for i, k0, k1 in dst:
            out[i][k0:k1] = r[a:a + k1 - k0]; a += k1 - k0
        dst.clear()

    n = 0
    for i in keys:
        Xp = np.vstack([np.repeat(Xd[i][:1], L - 1, 0), Xd[i]]).astype(np.float32)
        V = np.lib.stride_tricks.sliding_window_view(Xp, (L, C))[:, 0]
        k = 0
        while k < len(V):
            take = min(chunk - n, len(V) - k)
            buf[n:n + take] = V[k:k + take]; dst.append((i, k, k + take)); n += take; k += take
            if n == chunk:
                flush(n); n = 0
    if n:
        buf[n:] = 0.0
        flush(n)
    return out


def main(regime, fold, which):
    F, skipped = flights()
    base = regime[3:] if regime.startswith("hil") else regime         # hil<base>: real flights of <base> plus HIL
    tr, va, te = splits(F, base if base not in ("", "only") else "full", fold)
    scale = 1; n_real_flights = len(F); tr_real = tr
    if regime.startswith("hil"):                # hardware-in-the-loop flights join the training set; validation and test stay real
        H, skipped_hil = hil_flights()
        skipped = dict(real=skipped, hil=skipped_hil)
        hidx = np.arange(len(F), len(F) + len(H))
        F = F + H
        tr = hidx if regime == "hilonly" else np.concatenate([tr, hidx])
        scale = int(min(4, max(1, round(len(tr) / len(tr_real)))))   # iterations grow with the training set (at most 4x)
    # Each domain is standardized with the nominal frames of its own training flights (real or HIL); in
    # the HIL-only regime the real statistics come from the nominal frames of the real training flights.
    prep = Prep().fit([F[i] for i in tr_real])
    prep_hil = Prep().fit(H) if regime.startswith("hil") else prep
    dom = lambda i: prep_hil if i >= n_real_flights else prep
    stride = lambda i: STRIDE * HSUB if i >= n_real_flights else STRIDE
    allf = np.concatenate([tr, va, te])
    X = {i: dom(i)(F[i]["E"])[:, KEEP] for i in allf}               # channels (sequence models)
    Wf = {i: window_feats(X[i]) for i in allf}                        # 1-s window evidence (frame models)
    Wtr = np.concatenate([Wf[i][::stride(i)] for i in tr]); ytr = np.concatenate([F[i]["y"][::stride(i)] for i in tr])
    mu, sd = Wtr.mean(0), Wtr.std(0) + 1e-3
    Wf = {i: ((w - mu) / sd).astype(np.float32) for i, w in Wf.items()}
    Wtr = ((Wtr - mu) / sd).astype(np.float32)
    Fva = [F[i] for i in va]; Fte = [F[i] for i in te]
    A = fit_transition([F[i]["y"] for i in tr])
    q0 = np.r_[0.9, np.full(NM - 1, 0.1 / (NM - 1))]
    out_dir = os.path.join(config.RESULTS, "sweep"); os.makedirs(out_dir, exist_ok=True)
    seed = fold
    need_s = [m for m in which if m in ("TCN",) + tuple(MODELS)]
    if need_s:
        tr_r = [i for i in tr if i < n_real_flights]; tr_h = [i for i in tr if i >= n_real_flights]
        Ws, idx = seq_windows([X[i] for i in tr_r]) if tr_r else (np.zeros((0, 32, len(KEEP)), np.float32), [])
        ys = np.concatenate([F[i]["y"][k] for i, k in zip(tr_r, idx)]) if tr_r else np.zeros(0, int)
        if tr_h:                                                      # HIL windows on a coarser grid (bounded memory)
            Wh, idh = seq_windows([X[i] for i in tr_h], step=3 * HSUB)
            Ws = np.concatenate([Ws, Wh]); ys = np.concatenate([ys] + [F[i]["y"][k] for i, k in zip(tr_h, idh)])
            del Wh
    fn_of = lambda name: os.path.join(out_dir, f"real_{regime}_f{fold}_{name}.pkl")
    cache = {}

    def finish(name, prob, gamma, Te, t_fit):
        t1 = time.time()
        Qte = [prob(F[i], i) for i in te]
        t_test = (time.time() - t1) / sum(len(f["y"]) for f in Fte)
        sc, rows = score(Qte, Fte, gamma)
        res = dict(score=sc, rows=rows, gamma=gamma, Te=Te, time=t_fit, time_frame=t_test, regime=regime, fold=fold,
                   n_train=len(tr), n_val=len(va), n_test=len(te), skipped=skipped,
                   Q={F[i]["name"]: Qte[j].astype(np.float16) for j, i in enumerate(te)})
        with open(fn_of(name), "wb") as fh:
            pickle.dump(res, fh)
        print(f"{regime} f{fold} {name:13s} F1 {sc['mech_f1']*100:5.1f} acc {sc['mech_acc']*100:5.1f} "
              f"pres {sc['pres_f1']*100:5.1f} fa {sc['fa_frame']*100:4.1f} delay {sc['delay']:.2f} "
              f"Te {Te} fit {t_fit:.0f}s", flush=True)

    def frame_gamma(prob):
        return best_gamma([1 - prob(F[i], i)[:, 0] for i in va], [F[i]["y"] for i in va])

    for name in which:
        if os.path.exists(fn_of(name)):
            continue
        t0 = time.time()
        if name in ("GA-AIF", "ACVAEGAN-C", "GA-AIF-mix", "MLP"):
            key = "mix" if name == "GA-AIF-mix" else ("mlp" if name == "MLP" else "gen")
            if key not in cache:
                if key == "mix":
                    cache[key] = fit_mixture(Wtr, ytr)
                else:
                    kw = dict(d_adv=0.0, lam_adv=0.0, lam_fm=0.0) if key == "mlp" else {}
                    gen = ACVAEGAN(Wtr.shape[1], NM, seed=seed + 1).fit(Wtr, ytr, iters=4000 * scale, seed=seed + 1, **kw)
                    cache[key] = lambda Z, g=gen: np.log(g.classify(Z) + 1e-4) + np.log(NM)
                cache[key + "_t"] = time.time() - t0
            ll_fn = cache[key]; t_fit = cache[key + "_t"]
            if name in ("GA-AIF", "GA-AIF-mix"):
                best = None
                for Te in TEMPS:
                    Qv = [run_filter(ll_fn(Wf[i]), A, Te, q0) for i in va]
                    g = best_gamma([1 - Q[:, 0] for Q in Qv], [F[i]["y"] for i in va])
                    s, _ = score(Qv, Fva, g)
                    val = s["mech_f1"] + 0.5 * s["pres_f1"]
                    if best is None or val > best[0]:
                        best = (val, Te, g)
                _, Te, gamma = best
                prob = lambda f, i, Te=Te, ll_fn=ll_fn: run_filter(ll_fn(Wf[i]), A, Te, q0)
                finish(name, prob, gamma, Te, time.time() - t0)
            else:
                prob = lambda f, i, ll_fn=ll_fn: np.exp(ll_fn(Wf[i]) - logsumexp(ll_fn(Wf[i]), 1, keepdims=True))
                finish(name, prob, frame_gamma(prob), None, t_fit)
        elif name == "GA-AIF-B":
            # belief reasoning on the GA-AIF of this fold: the temperature of GA-AIF, reliabilities from the
            # validation flights (the real flights have no red team)
            if "gen" not in cache:
                gen = ACVAEGAN(Wtr.shape[1], NM, seed=seed + 1).fit(Wtr, ytr, iters=4000 * scale, seed=seed + 1)
                cache["gen"] = lambda Z, g=gen: np.log(g.classify(Z) + 1e-4) + np.log(NM)
                cache["gen_t"] = time.time() - t0
            ll_fn = cache["gen"]
            best = None                                   # temperature selected as for GA-AIF
            for Te in TEMPS:
                Qv = [run_filter(ll_fn(Wf[i]), A, Te, q0) for i in va]
                g = best_gamma([1 - Q[:, 0] for Q in Qv], [F[i]["y"] for i in va])
                s, _ = score(Qv, Fva, g)
                if best is None or s["mech_f1"] + 0.5 * s["pres_f1"] > best[0]:
                    best = (s["mech_f1"] + 0.5 * s["pres_f1"], Te, g)
            _, Te, g0 = best
            # the same assessor without belief reasoning (paired reference, GA-AIF-B0)
            finish("GA-AIF-B0", lambda f, i, Te=Te, ll_fn=ll_fn: run_filter(ll_fn(Wf[i]), A, Te, q0), g0, Te, cache["gen_t"])
            ref = reference_flights(F, va, regime, fold)
            Xr = np.concatenate([Wf[i][::STRIDE] for i in ref])
            Qr = np.concatenate([run_filter(ll_fn(Wf[i]), A, Te, q0)[::STRIDE] for i in ref])
            Sr = np.concatenate([F[i]["y"][::STRIDE] for i in ref])
            ctx = EV.ContextualTrust(Xr, Qr, Sr, NM, k=K_TRUST)
            prob = lambda f, i, Te=Te, ll_fn=ll_fn: run_filter(ll_fn(Wf[i]), A, Te, q0, ctx.beta(Wf[i]))
            finish(name, prob, frame_gamma(prob), Te, cache["gen_t"] + time.time() - t0)
        elif name in ("EDL", "TMC", "EKNN"):
            if name == "EKNN":
                m = EV.EKNN(NM).fit(Wtr, ytr, seed=seed)
            else:
                C = len(KEEP); names = [CHANNELS[j] for j in KEEP]
                views = [[p * C + names.index(c) for p in range(3) for c in v] for v in VIEW_NAMES]
                make = (lambda: EV.EDL(NM)) if name == "EDL" else (lambda: EV.TMC(NM, views))
                best = None
                for kw in EV_GRID:
                    mm = make().fit(Wtr, ytr, iters=4000 * scale, seed=seed + 1, **kw)
                    pv = lambda f, i, mm=mm: mm.opinion(Wf[i])[0]
                    g = frame_gamma(pv)
                    s, _ = score([pv(F[i], i) for i in va], Fva, g)
                    if best is None or s["mech_f1"] + 0.5 * s["pres_f1"] > best[0]:
                        best = (s["mech_f1"] + 0.5 * s["pres_f1"], mm)
                m = best[1]
            prob = lambda f, i, m=m: m.opinion(Wf[i])[0]
            finish(name, prob, frame_gamma(prob), None, time.time() - t0)
        elif name in ("XGB", "RF"):
            m = (BL.XGB() if name == "XGB" else BL.RF()).fit(Wtr, ytr, seed=seed)
            prob = lambda f, i, m=m: _norm(m.proba(Wf[i])[:, :NM])
            t_fit = time.time() - t0
            finish(name, prob, frame_gamma(prob), None, t_fit)
        elif name == "TCN":
            m = BL.TCN().fit(Ws, ys, iters=3000 * scale, seed=seed)
            prob = lambda f, i, m=m: _norm(m.proba_seq(X[i][None])[0][:, :NM])
            t_fit = time.time() - t0
            finish(name, prob, frame_gamma(prob), None, t_fit)
        else:
            ck = os.path.join(out_dir, f"ckpt_real_{regime}_f{fold}_{name}.pkl")
            m = MODELS[name]().fit(Ws, ys, iters=ITERS_DEEP * scale, seed=seed, ckpt=ck)
            t_fit = time.time() - t0
            Qc = seq_proba_many(m, {i: X[i] for i in np.concatenate([va, te])})
            prob = lambda f, i, Qc=Qc: Qc[i]
            finish(name, prob, frame_gamma(prob), None, t_fit)
            if os.path.exists(ck):
                os.remove(ck)


def fit_mixture(Xtr, ytr):
    """Diagonal Gaussian mixture per mechanism (the mixture likelihood)."""
    gms = []
    for m in range(NM):
        Z = Xtr[ytr == m]
        k = 2 if len(Z) >= 400 else 1
        gms.append(GaussianMixture(k, covariance_type="diag", reg_covar=0.05, random_state=0, max_iter=200).fit(Z))
    return lambda Z: np.stack([g.score_samples(Z) for g in gms], 1)


if __name__ == "__main__":
    regime, fold = sys.argv[1], int(sys.argv[2])
    which = sys.argv[3].split(",") if len(sys.argv) > 3 else METHODS
    main(regime, fold, which)
