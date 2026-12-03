"""Step 44: separation of the generalized likelihood ratio (Fig. 4(a) and (c), Lemma 4).

Linear model of step 35 with the probe window of the closed loop (5 s probe and 1 s tail, W = 60 frames):
    known candidate      Bhattacharyya distance D_B of Eq. (db) for the true spoofer type and delay,
    generalized ratio    z = max_theta l_theta over the candidate set of the assessor (compensating and anticipating
                         spoofer, delays 0.02 and 0.05 to 0.5 s), simulated with Gaussian innovation noise of the exact
                         covariance Sigma of the record; the true delay runs on a fine grid off the candidate delays.
The Bhattacharyya coefficient of z under spoofing and drift uses the histogram estimator of the closed-loop
measurement (step 43), so the two are directly comparable. The bound of Lemma 4 is evaluated alongside.

Part law: the law of the outcome under spoofing over the candidate set with a uniform prior (rev/outlaw3.pkl), used
by the assessor for the probe outcomes of spoofing (method.assessor.ProbeOutcome.set_spoof_law).

Outputs: results/rev/theory3.pkl, results/rev/outlaw3.pkl               Runtime: about 5 min each
Part ext: the same with the candidate set extended by the delay-optimal (cancelling) spoofer of Theorem 1
(rev/theory3x.pkl), which lies outside the candidate set of the closed loop.

usage: python -m experiments.s44_glr_theory [law | ext]
"""
import numpy as np

from experiments.common import save_pickle
from experiments import s35_probe_theory as P
from experiments.s43_round3_numbers import bc_hist, BINS

TAIL3 = 1.0
CAND = tuple(("extrap", d) for d in (0.02,) + tuple(np.round(np.arange(0.05, 0.51, 0.05), 2))) + \
       tuple(("predict", d) for d in (0.02,) + tuple(np.round(np.arange(0.05, 0.51, 0.05), 2)))
TAUS = tuple(np.round(np.arange(0.02, 0.501, 0.02), 2))
CAND_EXT = CAND + tuple(("opt", d) for d in (0.02,) + tuple(np.round(np.arange(0.05, 0.51, 0.05), 2)))   # with the
# delay-optimal (cancelling) spoofer of Theorem 1 as a third type
C_GLR = 12.0 - 8.0 * np.sqrt(2.0)                     # exponent factor of Lemma 4
MODES = ("extrap", "predict", "opt")                   # opt: delay-optimal spoofer of Theorem 1, outside the set


def mismatch_bound(m0, M, Si):
    """Balanced error bound of Lemma 4 for a true mean m0 that need not be a candidate: for every candidate theta
    with D_theta, the mismatch Delta_theta = |m0 - m_theta|^2_Sigma^-1 / 8 and the exponent
    a = (4 (D_0 - Delta_theta) - u)^2 / (16 D_theta); the false alarm is bounded by C exp(-u) / 2 as before.
    Returns the smallest bound on (P_FA + P_miss) / 2 over the candidates and a grid of thresholds u."""
    D0 = m0 @ Si @ m0 / 8.0; Dc = np.einsum("ca,ab,cb->c", M, Si, M) / 8.0
    dm = M - m0[None, :]; Dl = np.einsum("ca,ab,cb->c", dm, Si, dm) / 8.0
    best = 0.5
    for u in np.linspace(0.0, max(4 * D0, 1e-6), 200):
        fa = 0.5 * np.sum(np.exp(-(u + 4 * Dc) ** 2 / (16 * Dc)))
        g = 4 * (D0 - Dl) - u
        miss = np.where(g > 0, 0.5 * np.exp(-g ** 2 / (16 * Dc)), 1.0).min()
        best = min(best, 0.5 * (min(fa, 1.0) + miss))
    return best


def templates(w, info, cand, mats, Nf, chol=None):
    """Mean innovations of the spoofers in cand; mode opt is the delay-optimal spoofer of Theorem 1 (needs chol)."""
    F, H, K, Q = mats
    if any(m == "opt" for m, _ in cand):
        return np.array([P.optimal_mean(w, info, tau, mats, chol, Nf) if mode == "opt" else
                         templates(w, info, ((mode, tau),), mats, Nf)[0] for mode, tau in cand])
    n_tot = Nf * 10
    wf = np.r_[w, np.zeros(n_tot - len(w))]; inf = np.r_[info, np.full(n_tot - len(info), -99.0)]
    return np.array([P.innovation_response(P.residual(wf, inf, tau, mode)[9::10][:Nf], F, H, K).ravel()
                     for mode, tau in cand])


def main(R=20, n_mc=1500, cand=CAND, name="rev/theory3.pkl"):
    mats = P.filter_model()
    n = int(P.DUR / P.DT); Nf = int((P.DUR + TAIL3) / P.T)
    Sig = P.noise_cov(Nf, *[mats[i] for i in (0, 1, 2, 3)]); Si = np.linalg.inv(Sig); Lc = np.linalg.cholesky(Sig)
    rng = np.random.default_rng(3)
    out = dict(taus=np.array(TAUS), cand=cand, C=len(cand), W=Nf)
    for kind in ("sine", "random"):
        reps = 1 if kind == "sine" else R
        zs = {(m, t): [] for m in MODES for t in TAUS}; zd = []
        db = {(m, t): [] for m in MODES for t in TAUS}; mis = {(m, t): [] for m in MODES for t in TAUS}
        lk = {(m, t): [] for m in MODES for t in TAUS}; lkd = {(m, t): [] for m in MODES for t in TAUS}
        for r in range(reps):
            w, info = P.probe(kind, np.random.default_rng(100 + r), n)
            M = templates(w, info, cand, mats, Nf, Lc)                   # (C, 2N)
            MS = M @ Si; half = 0.5 * np.einsum("ca,ca->c", MS, M)
            eta = (Lc @ rng.normal(size=(Sig.shape[0], n_mc))).T          # (n_mc, 2N)
            zd.append((eta @ MS.T - half).max(1))
            for mode in MODES:
                T0 = templates(w, info, tuple((mode, t) for t in TAUS), mats, Nf, Lc)
                for t, m0 in zip(TAUS, T0):
                    y = m0 + eta
                    zs[(mode, t)].append((y @ MS.T - half).max(1))
                    d2 = float(m0 @ Si @ m0); db[(mode, t)].append(d2 / 8.0)
                    mis[(mode, t)].append(mismatch_bound(m0, M, Si))
                    lk[(mode, t)].append(y @ Si @ m0 - 0.5 * d2); lkd[(mode, t)].append(eta @ Si @ m0 - 0.5 * d2)
            print(kind, r, flush=True)
        zd = np.concatenate(zd)
        for mode in MODES:
            D = np.array([np.mean(db[(mode, t)]) for t in TAUS])
            out[(mode, kind, "bound_mis")] = np.array([np.mean(mis[(mode, t)]) for t in TAUS])
            out[(mode, kind, "DB")] = D
            out[(mode, kind, "BC_known")] = np.array([np.mean(np.exp(-np.array(db[(mode, t)]))) for t in TAUS])
            out[(mode, kind, "BC_known_hist")] = np.array([bc_hist(np.concatenate(lk[(mode, t)]), np.concatenate(lkd[(mode, t)]))
                                                           for t in TAUS])
            out[(mode, kind, "BC_glr")] = np.array([bc_hist(np.concatenate(zs[(mode, t)]), zd) for t in TAUS])
            # error of the best threshold on z (equal priors) and the bound of Lemma 4
            err = []
            for t in TAUS:
                a = np.concatenate(zs[(mode, t)]); th = np.quantile(np.r_[a, zd], np.linspace(0.01, 0.99, 99))
                err.append(min(0.5 * ((a <= x).mean() + (zd > x).mean()) for x in th))
            out[(mode, kind, "err_glr")] = np.array(err)
            out[(mode, kind, "bound")] = np.minimum(0.5, 0.5 * (len(cand) + 1) * np.exp(-C_GLR * D))
            if mode == "opt":
                print(mode, kind, "DB", np.round(D[::4], 2), "BCk", np.round(out[(mode, kind, "BC_known")][::4], 2),
                      "BCglr", np.round(out[(mode, kind, "BC_glr")][::4], 2), "err", np.round(out[(mode, kind, "err_glr")][::4], 3),
                      "mismatch bound", np.round(out[(mode, kind, "bound_mis")][::4], 3), flush=True)
                continue
            # delay bins of the closed-loop measurement (step 43), outcomes pooled over the delays of a bin
            bins = []
            for a, b in zip(BINS[:-1], BINS[1:]):
                ts = [t for t in TAUS if a <= t < b - 1e-9 or (b == BINS[-1] and t == b)]
                zk = np.concatenate([np.concatenate(lk[(mode, t)]) for t in ts])
                zkd = np.concatenate([np.concatenate(lkd[(mode, t)]) for t in ts])
                bins.append((bc_hist(zk, zkd), bc_hist(np.concatenate([np.concatenate(zs[(mode, t)]) for t in ts]), zd)))
            out[(mode, kind, "bins")] = np.array(bins)                   # (bins, 2): known candidate, generalized ratio
            print(mode, kind, "DB", np.round(D[::4], 2), "BCk", np.round(out[(mode, kind, "BC_known")][::4], 2),
                  "BCglr", np.round(out[(mode, kind, "BC_glr")][::4], 2), flush=True)
    save_pickle(out, name)


def tf(z):
    return np.sign(z) * np.log1p(np.abs(z))


def spoof_law(R=20, n_mc=100, q=0.99):
    """Law of the outcome under spoofing for the assessor (method.assessor.ProbeOutcome.set_spoof_law): uniform prior
    over the spoofer type and the delay in [0.02, 0.5] s, outcomes on the scale sign(z) log(1 + |z|). The outcome is
    visible when it exceeds the quantile q of the outcomes under drift; rho is the visible share and (mu, var, lw) a
    three-component mixture of the visible outcomes. Output: rev/outlaw3.pkl."""
    from sklearn.mixture import GaussianMixture
    mats = P.filter_model()
    n = int(P.DUR / P.DT); Nf = int((P.DUR + TAIL3) / P.T)
    Sig = P.noise_cov(Nf, *mats); Si = np.linalg.inv(Sig); Lc = np.linalg.cholesky(Sig)
    taus = np.round(np.arange(0.02, 0.501, 0.01), 2)
    rng = np.random.default_rng(11); out = {}
    for kind in ("sine", "random"):
        reps = 1 if kind == "sine" else R; nm = n_mc * (R if kind == "sine" else 1)
        zs, zd = [], []
        for r in range(reps):
            w, info = P.probe(kind, np.random.default_rng(500 + r), n)
            M = templates(w, info, CAND, mats, Nf); MS = M @ Si; half = 0.5 * np.einsum("ca,ca->c", MS, M)
            eta = (Lc @ rng.normal(size=(Sig.shape[0], nm))).T
            zd.append((eta @ MS.T - half).max(1))
            for mode in ("extrap", "predict"):
                T0 = templates(w, info, tuple((mode, t) for t in taus), mats, Nf)
                for m0 in T0:
                    zs.append(((m0 + eta) @ MS.T - half).max(1))
        zs, zd = tf(np.concatenate(zs)), tf(np.concatenate(zd))
        vstar = float(np.quantile(zd, q)); vis = zs[zs > vstar]; rho = float(len(vis) / len(zs))
        gm = GaussianMixture(3, covariance_type="diag", reg_covar=0.1, random_state=0).fit(vis[:, None])
        out[kind] = dict(rho=rho, mu=gm.means_[:, 0], var=gm.covariances_[:, 0], lw=np.log(gm.weights_), vstar=vstar,
                         drift_median=float(np.median(zd)), drift_q=np.quantile(zd, [0.05, 0.5, 0.95]))
        print(kind, "rho", round(rho, 3), "vstar", round(vstar, 2), "drift quantiles", np.round(out[kind]["drift_q"], 2),
              "visible mixture", np.round(gm.means_[:, 0], 2), np.round(gm.covariances_[:, 0], 2), np.round(gm.weights_, 2),
              flush=True)
    save_pickle(out, "rev/outlaw3.pkl")
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["law"]:
        spoof_law()
    elif sys.argv[1:] == ["ext"]:                       # candidate set extended by the cancelling spoofer
        main(cand=CAND_EXT, name="rev/theory3x.pkl")
    else:
        main()
