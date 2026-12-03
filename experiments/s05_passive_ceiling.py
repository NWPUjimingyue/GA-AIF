"""Step 5: passive ceiling of the masquerade (Lemma S1, Sec. S5-B).

For every checkpoint of the attacker, fresh passive detectors (a CNN of the
discriminator architecture and XGBoost on window summaries) are trained to tell
reshaped spoofing from drift. Their test accuracy is compared with the bound
1 - H_b^{-1}(log 2 - JS) of Lemma S1, where JS is the larger of the estimates
(V + log 4) / 2 obtained from the value V of each detector.
For the selected checkpoint the study is repeated at four levels of natural
excitation, without and with a navigation probe, and for the scripted spoofer.

Outputs: results/gan_ceiling.pkl (rows ("iter", ckpt, exc, acc_cnn, acc_xgb, JS)
         and ("exc", kind, exc, probed, acc_cnn, acc_xgb, JS))        Runtime: about 15 min
"""
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax
from xgboost import XGBClassifier

from method import attacker as AT
from experiments.common import load_pickle, save_pickle

EXC = [0.0, 0.25, 0.5, 1.0]           # natural excitation levels
K0P = AT.PRE + 60; NPR = 50           # probe start (frame) and length (frames)


def records(gp, rng, n, exc=None, probe=None, scripted=False):
    """Standardised attack-window features of n benign and n spoofed records."""
    out_d, out_s = [], []
    for s in range(0, n, 256):
        b = min(256, n - s)
        ctx = AT.sample_context(rng, b, probe=None if probe is None else probe[s:s + b], exc=exc)
        if scripted:
            bs = AT.scripted_bias(ctx); cs = jnp.tile(jnp.asarray(AT.SCRIPTED_CN0), (b, 1))
        else:
            bs, cs = AT.generate(gp, ctx)
        fd, _ = AT.rollout(ctx, False, AT.drift_bias(ctx), cs)
        fs, _ = AT.rollout(ctx, True, bs, cs)
        out_d.append(np.asarray(AT.norm_feat(fd))); out_s.append(np.asarray(AT.norm_feat(fs)))
    return np.concatenate(out_d), np.concatenate(out_s)


def fresh_discriminators(Xd, Xs, seed=0, iters=1500):
    """Train two independent passive detectors; return their test accuracies and the JS estimate.

    JS = max over the two detectors of (V + log 4) / 2, with V the empirical value
    of Eq. (9) on the test records, which lower-bounds the Jensen-Shannon divergence.
    """
    n = len(Xd); ntr = int(0.67 * n)
    X = np.concatenate([Xd, Xs]); y = np.r_[np.ones(n), np.zeros(n)]
    idx_tr = np.r_[np.arange(ntr), n + np.arange(ntr)]; idx_te = np.r_[np.arange(ntr, n), n + np.arange(ntr, n)]
    # CNN of the same architecture as the GAN discriminator
    key = jax.random.PRNGKey(seed + 11)
    dp = AT.disc_init(key)
    opt = optax.adam(5e-4); st = opt.init(dp)
    Xj = jnp.asarray(X, jnp.float32); yj = jnp.asarray(y, jnp.float32)

    @jax.jit
    def step(dp, st, xb, yb):
        def l(dp):
            return optax.sigmoid_binary_cross_entropy(AT.disc(dp, xb), yb).mean()
        v, g = jax.value_and_grad(l)(dp)
        u, st = opt.update(g, st, dp)
        return optax.apply_updates(dp, u), st, v
    rng = np.random.default_rng(seed)
    for it in range(iters):
        b = rng.choice(idx_tr, 256)
        dp, st, _ = step(dp, st, Xj[b], yj[b])
    lg = np.asarray(AT.disc(dp, Xj[idx_te]))
    acc_cnn = ((lg > 0) == (y[idx_te] > 0)).mean()
    pr = 1 / (1 + np.exp(-np.clip(lg, -20, 20)))
    pr = np.clip(pr, 1e-4, 1 - 1e-4)
    V = np.mean(np.log(pr[y[idx_te] > 0])) + np.mean(np.log(1 - pr[y[idx_te] == 0]))
    js = max(0.0, (V + np.log(4)) / 2)
    # gradient boosting on window summaries
    def summ(A):
        return np.concatenate([A.mean(1), A.std(1), A[:, -20:].mean(1) - A[:, :20].mean(1), A.max(1), A.min(1)], 1)
    S = summ(X)
    xg = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, verbosity=0)
    xg.fit(S[idx_tr], y[idx_tr])
    acc_xgb = (xg.predict(S[idx_te]) == y[idx_te]).mean()
    px = np.clip(xg.predict_proba(S[idx_te])[:, 1], 1e-4, 1 - 1e-4)
    Vx = np.mean(np.log(px[y[idx_te] > 0])) + np.mean(np.log(1 - px[y[idx_te] == 0]))
    js = max(js, (Vx + np.log(4)) / 2)
    return acc_cnn, acc_xgb, js


def probe_seq(rng, n, omega=6.25, amp=2.0):
    """Navigation probe (lateral tone in a random direction) inside the attack window."""
    ang = rng.uniform(0, 2 * np.pi, n)
    pr = np.zeros((n, AT.KTOT, 2)); kk = np.arange(NPR)
    s_ = amp * np.sin(omega * kk * AT.DT)
    pr[:, K0P + kk, 0] = s_[None] * np.cos(ang)[:, None]; pr[:, K0P + kk, 1] = s_[None] * np.sin(ang)[:, None]
    return pr


def bound(js):
    """Passive ceiling of Lemma S1, 1 - H_b^{-1}(log 2 - JS) (same function as in figures/fig_gan.py)."""
    from figures.fig_gan import ceiling
    return ceiling(js)


def main():
    t0 = time.time()
    G = load_pickle("gan_attacker.pkl")
    saved = G["saved"]
    AT.FEAT_MU = jnp.asarray(G["mu"]); AT.FEAT_SD = jnp.asarray(G["sd"])
    rng = np.random.default_rng(100)
    rows = []
    # passive ceiling along the training of the generator, at zero and at mixed natural excitation
    for it, gp in sorted(saved.items()):
        gpj = jax.tree_util.tree_map(jnp.asarray, gp)
        for exc in [0.0, None]:
            Xd, Xs = records(gpj, rng, 1536, exc=exc)
            a1, a2, js = fresh_discriminators(Xd, Xs, seed=it)
            rows.append(("iter", it, exc, a1, a2, js))
            print(f"iter {it} exc {exc}: cnn {a1:.3f} xgb {a2:.3f} JS {js:.3f} bound {bound(js):.3f}", flush=True)
    # selected generator versus the scripted attacker, by natural excitation, passive and probed
    cand = [(max(r[3], r[4]), r[1]) for r in rows if r[0] == "iter" and r[2] == 0.0 and r[1] > 0]
    best_it = min(cand)[1]
    print("attacker checkpoint", best_it, flush=True)
    gpj = jax.tree_util.tree_map(jnp.asarray, saved[best_it])
    for exc in EXC:
        for kind in ["scripted", "gan"]:
            for probed in [False, True]:
                pr = probe_seq(rng, 1536) if probed else None
                Xd, Xs = records(None if kind == "scripted" else gpj, rng, 1536, exc=exc, probe=pr, scripted=(kind == "scripted"))
                a1, a2, js = fresh_discriminators(Xd, Xs, seed=7)
                rows.append(("exc", kind, exc, probed, a1, a2, js))
                print(f"exc {exc} {kind} probed={probed}: cnn {a1:.3f} xgb {a2:.3f} JS {js:.3f} bound {bound(js):.3f}", flush=True)
    save_pickle(rows, "gan_ceiling.pkl")
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
