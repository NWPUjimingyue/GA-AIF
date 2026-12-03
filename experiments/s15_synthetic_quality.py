"""Step 15: quality of the synthetic evidence and data augmentation (Table S9, Fig. S5).

Follows the evaluation protocol of Zhang et al. (TGRS 2023). Generators of the
passive evidence block are trained on the scarce pool of a seed and level:
CVAE, AC-GAN (no encoder), VAE-GAN (no auxiliary loss) and AC-VAEGAN, all with
the architecture and budget of Table S6; random oversampling with jitter and
SMOTE are the classical references. For the scarce states the script reports
    GAN-train  frame accuracy on real test frames of a classifier trained on synthetic frames (diversity),
    GAN-test   frame accuracy on synthetic frames of a classifier trained on the full real pool (fidelity),
    AD, CS, PCC  absolute distance, cosine similarity and Pearson correlation of the state means, Eq. (S3),
    MMD        maximum mean discrepancy with a Gaussian kernel of median bandwidth,
and the episode macro-F1 of a random forest frame classifier trained on the
real scarce pool augmented to 1500 frames per scarce state (last column of Table S8).

usage: python -m experiments.s15_synthetic_quality 0,1,2 1,2,3,6

Outputs: results/genq/genq_n<n>_s<seed>.pkl (quality at n = 2, augmentation at every level, training history)
Runtime: about 10 min per level and seed
"""
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config
from method.assessor import Standardizer, transform, MAIN, NS, STATE_CLS
from method.vaegan import ACVAEGAN
from method import metrics as MT
from experiments.common import load, frame_states, select_seeded, save_pickle, SCARCE

SCARCE_STATES = [s for s in range(1, NS) if STATE_CLS[s] in SCARCE]
GENS = {
    "CVAE": dict(lam_adv=0.0, lam_fm=0.0, lam_ac=0.0, d_adv=0.0),
    "AC-GAN": dict(lam_vae=0.0, lam_adv=1.0, lam_fm=0.0, lam_ac=1.0),
    "VAE-GAN": dict(lam_ac=0.0),
    "AC-VAEGAN": dict(),
}
TARGET = 1500


def mmd_rbf(X, Y, rng, n=600):
    """Squared MMD with a Gaussian kernel of median bandwidth on subsamples of n frames."""
    X = X[rng.choice(len(X), min(n, len(X)), replace=False)]; Y = Y[rng.choice(len(Y), min(n, len(Y)), replace=False)]
    Z = np.concatenate([X, Y]); d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    h = np.median(d2[d2 > 0])
    K = np.exp(-d2 / h); nx = len(X)
    return K[:nx, :nx].mean() + K[nx:, nx:].mean() - 2 * K[:nx, nx:].mean()


def sim_metrics(Xr, Xg):
    """AD, CS and PCC between the channel means of real and synthetic frames, Eq. (S3)."""
    mr, mg = Xr.mean(0), Xg.mean(0)
    ad = np.abs(mr - mg).mean()
    cs = mr @ mg / (np.linalg.norm(mr) * np.linalg.norm(mg) + 1e-12)
    pcc = np.corrcoef(mr, mg)[0, 1]
    return ad, cs, pcc


def smote(X, n, rng, k=5):
    """SMOTE: interpolation between a frame and one of its k nearest neighbours (at most 2000 frames)."""
    if len(X) < 2:
        return X[rng.integers(len(X), size=n)]
    if len(X) > 2000:
        X = X[rng.choice(len(X), 2000, replace=False)]
    i = rng.integers(len(X), size=n)
    sq = (X ** 2).sum(1)
    d2 = sq[i][:, None] + sq[None] - 2 * X[i] @ X.T
    d2[np.arange(n), i] = np.inf
    nb = np.argsort(d2, 1)[:, :k]
    j = nb[np.arange(n), rng.integers(nb.shape[1], size=n)]
    lam = rng.uniform(size=(n, 1))
    return X[i] + lam * (X[j] - X[i])


def episode_f1(clf, std_m, te):
    """Episode-level mechanism macro-F1 of a frame classifier on the test set."""
    X = std_m(transform(te["E"])[..., MAIN])
    Q = clf.predict_proba(X.reshape(-1, len(MAIN)))
    full = np.zeros((Q.shape[0], NS)); full[:, clf.classes_] = Q
    Q = full.reshape(X.shape[:2] + (NS,))
    rows = MT.event_attribution(Q, te["labels"], te["cls"], te["grade"])
    return MT.summarize_events(rows)["mech_f1"], rows


def rf():
    """Random forest frame classifier of the evaluation protocol."""
    return RandomForestClassifier(n_estimators=120, min_samples_leaf=3, n_jobs=1, random_state=0, class_weight="balanced")


def run(seed, n, data, quality):
    """Train all generators on the scarce pool of (seed, n); quality metrics if ``quality``."""
    tr, pr, va, te = data
    mis = (0, 1, 2, 3)
    idx_tr = select_seeded(tr, n, mis, seed); idx_pr = select_seeded(pr, max(1, n // 2), mis, seed)
    Xtr = transform(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
    Xpr = transform(pr["E"][idx_pr]); Spr = frame_states(pr)[idx_pr]
    std_m = Standardizer().fit(Xtr[Str == 0][:, MAIN])
    Xm = np.concatenate([std_m(Xtr[:, ::2][..., MAIN]).reshape(-1, len(MAIN)), std_m(Xpr[:, ::2][..., MAIN]).reshape(-1, len(MAIN))])
    sm = np.concatenate([Str[:, ::2].ravel(), Spr[:, ::2].ravel()])
    counts = np.bincount(sm, minlength=NS)
    rng = np.random.default_rng(seed)
    out = dict(n=n, seed=seed, counts=counts)
    # real reference sets for the scarce states (test frames) and the full real training pool (GAN-test classifier)
    Xte = std_m(transform(te["E"])[..., MAIN]); Ste = frame_states(te)
    synth = {}
    t_gen = {}
    for name, kw in GENS.items():
        t0 = time.time()
        log = dict(log_every=50, val=(std_m(transform(va["E"])[..., MAIN])[:, ::8].reshape(-1, len(MAIN)),
                                     frame_states(va)[:, ::8].ravel())) if (quality and name == "AC-VAEGAN") else {}
        g = ACVAEGAN(len(MAIN), NS, seed=seed + 1).fit(Xm, sm, iters=4000, seed=seed + 1, **kw, **log)
        t_gen[name] = time.time() - t0
        if log:
            out["history"] = g.history
        synth[name] = {s: g.sample(s, TARGET, seed=seed + 7 * s) for s in range(NS) if counts[s] > 0}
    synth["Jitter"] = {s: Xm[sm == s][rng.integers(counts[s], size=TARGET)] + 0.3 * rng.normal(size=(TARGET, len(MAIN)))
                       for s in range(NS) if counts[s] > 0}
    synth["SMOTE"] = {s: smote(Xm[sm == s], TARGET, rng) for s in range(NS) if counts[s] > 0}
    out["t_gen"] = t_gen
    # augmentation: real pool plus synthetic frames for the scarce states up to TARGET frames each
    aug = {}
    f0, r0 = episode_f1(rf().fit(Xm, sm), std_m, te)
    aug["None"] = dict(mech_f1=f0, rows=r0)
    for name, S in synth.items():
        Xa = [Xm]; ya = [sm]
        for s in SCARCE_STATES:
            if counts[s] > 0 and counts[s] < TARGET:
                Xa.append(S[s][:TARGET - counts[s]]); ya.append(np.full(TARGET - counts[s], s))
        f1, r1 = episode_f1(rf().fit(np.concatenate(Xa), np.concatenate(ya)), std_m, te)
        aug[name] = dict(mech_f1=f1, rows=r1)
    out["aug"] = aug
    print(f"  aug n={n} seed={seed}: " + " ".join(f"{k} {v['mech_f1']:.3f}" for k, v in aug.items()), flush=True)
    if quality:
        # GAN-test classifier: full real training pool (all episodes of every class)
        Xfull = std_m(transform(tr["E"])[:, ::4][..., MAIN]).reshape(-1, len(MAIN)); sfull = frame_states(tr)[:, ::4].ravel()
        oracle = rf().fit(Xfull, sfull)
        scarce_te = np.isin(Ste, SCARCE_STATES)
        Xr_all = Xte[scarce_te]; sr_all = Ste[scarce_te]
        sub = rng.choice(len(Xr_all), min(6000, len(Xr_all)), replace=False)
        q = {}
        refs = {"Real (training pool)": {s: Xm[sm == s] for s in range(NS) if counts[s] > 0}}
        for name, S in list(refs.items()) + list(synth.items()):
            ads, css, pccs, mmds = [], [], [], []
            for s in SCARCE_STATES:
                if counts[s] == 0 or (Ste == s).sum() < 20:
                    continue
                ad, cs, pcc = sim_metrics(Xte[Ste == s], S[s]); ads.append(ad); css.append(cs); pccs.append(pcc)
                mmds.append(mmd_rbf(Xte[Ste == s], S[s], rng))
            # GAN-train: classifier trained on synthetic frames of every state, tested on real scarce frames
            Xs = np.concatenate([S[s][:600] for s in S]); ys = np.concatenate([np.full(len(S[s][:600]), s) for s in S])
            clf = rf().fit(Xs, ys)
            gtrain = (STATE_CLS[clf.predict(Xr_all[sub])] == STATE_CLS[sr_all[sub]]).mean()
            # GAN-test: real classifier on synthetic scarce frames
            Xg = np.concatenate([S[s][:400] for s in SCARCE_STATES if s in S]); yg = np.concatenate([np.full(len(S[s][:400]), s) for s in SCARCE_STATES if s in S])
            gtest = (STATE_CLS[oracle.predict(Xg)] == STATE_CLS[yg]).mean()
            q[name] = dict(gan_train=gtrain, gan_test=gtest, AD=np.mean(ads), CS=np.mean(css), PCC=np.mean(pccs), MMD=np.mean(mmds))
            print(f"  {name}: GAN-train {gtrain:.3f} GAN-test {gtest:.3f} AD {np.mean(ads):.3f} CS {np.mean(css):.3f} PCC {np.mean(pccs):.3f} MMD {np.mean(mmds):.4f}", flush=True)
        out["quality"] = q
        # samples for the figure: real test frames and synthetic frames of two scarce states
        out["samples"] = {s: dict(real=Xte[Ste == s][:400], syn={k: S_[s][:400] for k, S_ in synth.items() if s in S_})
                          for s in SCARCE_STATES if counts[s] > 0}
    return out


def main(seeds, levels):
    data = (load("train"), load("probe"), load("val"), load("test"))
    for seed in seeds:
        for n in levels:
            name = f"genq/genq_n{n}_s{seed}.pkl"
            if os.path.exists(os.path.join(config.RESULTS, name)):
                continue
            t0 = time.time()
            print(f"== n={n} seed={seed}", flush=True)
            save_pickle(run(seed, n, data, quality=(n == 2)), name)
            print(f"  done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")], [int(x) for x in sys.argv[2].split(",")])
