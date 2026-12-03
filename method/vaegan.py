"""AC-VAEGAN for evidence frames: likelihood learning from scarce records (Section III-C).

Follows the AC-VAEGAN of Zhang et al. (TGRS 2023): the decoder doubles as the
generator, the discriminator carries an auxiliary classifier head, and a
feature-matching term on the hidden layer of the discriminator (as in WL-SSGAN)
stabilises the generator. Conditioning is on the latent state s, so the
continuous latent h carries the nuisance variation shared by all states
(mission phase, manoeuvres). Sampling h for a scarce state combines the
signature of that state with nuisance variation learned from the abundant states.

Networks (Table S7)
    encoder q_zeta:     [e^M, onehot(s)] (55) -> 128 -> 128 -> mean and log variance of h (2 x 8)
    decoder p_vartheta: [h, onehot(s)] (39) -> 128 -> 128 -> mean of e^M (24), learned sigma
    discriminator f_xi: e^M (24) -> 128 -> 128, adversarial head D_xi (1), classifier head C_xi (31)

Losses: L_G of Eq. (S1) and L_D of Eq. (S2). The classifier head C_xi enters the
generative model of GA-AIF as the scaled likelihood of Eq. (11).

Variants used in the experiments (keyword arguments of :meth:`ACVAEGAN.fit`):
    AC-VAEGAN (default) | CVAE: lam_adv=lam_fm=lam_ac=0, d_adv=0 |
    AC-GAN: lam_vae=0, lam_adv=1, lam_fm=0, lam_ac=1 | VAE-GAN: lam_ac=0 |
    MLP classifier without the adversarial game: d_adv=lam_adv=lam_fm=0.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

DZ = 8


def _mlp_init(key, sizes):
    ps = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        ps.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i]), jnp.zeros(sizes[i + 1])))
    return ps


def _mlp(ps, x, last_act=False):
    for i, (W, b) in enumerate(ps):
        x = x @ W + b
        if i < len(ps) - 1 or last_act:
            x = jax.nn.leaky_relu(x, 0.2)
    return x


class ACVAEGAN:
    """Conditional AC-VAEGAN on frames of dimension dx with ns latent states."""

    def __init__(self, dx, ns, seed=0, hid=128):
        k = jax.random.PRNGKey(seed)
        k1, k2, k3, k4, k5 = jax.random.split(k, 5)
        self.ns = ns; self.dx = dx
        self.p = dict(enc=_mlp_init(k1, [dx + ns, hid, hid, 2 * DZ]),
                      dec=_mlp_init(k2, [DZ + ns, hid, hid, dx]),
                      logsig=jnp.full(dx, np.log(0.4)))
        self.d = dict(body=_mlp_init(k3, [dx, hid, hid]), adv=_mlp_init(k4, [hid, 1]), aux=_mlp_init(k5, [hid, ns]))

    @staticmethod
    def _disc(d, x):
        h = _mlp(d["body"], x, last_act=True)
        return _mlp(d["adv"], h)[:, 0], _mlp(d["aux"], h), h

    def fit(self, X, y, iters=4000, B=512, beta=0.5, lam_adv=0.1, lam_fm=1.0, lam_ac=0.5, seed=0, verbose=False, weights=None,
            d_adv=1.0, d_ac_fake=0.0, lam_vae=1.0, log_every=0, val=None):
        """Train on standardised frames X (n, dx) with states y (n,).

        Batches of B frames are drawn with weights that balance the states.
        Adam with learning rates 1e-3 (encoder and decoder) and 5e-4
        (discriminator). beta, lam_adv, lam_fm and lam_ac are the weights of
        Eq. (S1); d_adv scales the adversarial term of Eq. (S2). With log_every > 0
        the losses (and, given ``val`` = (X_val, y_val), the classifier accuracy on
        real and synthetic frames) are stored in ``self.history``.
        """
        rng = np.random.default_rng(seed)
        X = jnp.asarray(X, jnp.float32); n = X.shape[0]
        onehot = jax.nn.one_hot(jnp.asarray(y), self.ns)
        if weights is None:
            cnt = np.bincount(y, minlength=self.ns).astype(float)
            weights = 1.0 / np.maximum(cnt[y], 1.0)
        pw = weights / weights.sum()
        og = optax.adam(1e-3); od = optax.adam(5e-4)
        sg = og.init(self.p); sd = od.init(self.d)

        def g_loss(p, d, x, c, eps, key):
            mu, lv = jnp.split(_mlp(p["enc"], jnp.concatenate([x, c], 1)), 2, axis=1)
            lv = jnp.clip(lv, -8, 4)
            h = mu + jnp.exp(0.5 * lv) * eps
            xr = _mlp(p["dec"], jnp.concatenate([h, c], 1))
            sig = jnp.exp(p["logsig"])
            rec = (0.5 * ((x - xr) / sig) ** 2 + p["logsig"]).sum(1).mean()
            kl = (0.5 * (jnp.exp(lv) + mu ** 2 - 1 - lv)).sum(1).mean()
            hp = jax.random.normal(key, h.shape)
            xg = _mlp(p["dec"], jnp.concatenate([hp, c], 1)) + sig * jax.random.normal(jax.random.fold_in(key, 1), xr.shape)
            adv, aux, fh = self._disc(d, xg)
            _, _, fr = self._disc(d, x)
            l_adv = optax.sigmoid_binary_cross_entropy(adv, jnp.ones_like(adv)).mean()
            l_fm = ((fh.mean(0) - jax.lax.stop_gradient(fr.mean(0))) ** 2).sum()
            l_ac = optax.softmax_cross_entropy(aux, c).mean()
            return lam_vae * (rec + beta * kl) + lam_adv * l_adv + lam_fm * l_fm + lam_ac * l_ac, (rec, kl, l_adv, l_fm, l_ac)

        def d_loss(d, p, x, c, key):
            hp = jax.random.normal(key, (x.shape[0], DZ))
            sig = jnp.exp(p["logsig"])
            xg = _mlp(p["dec"], jnp.concatenate([hp, c], 1)) + sig * jax.random.normal(jax.random.fold_in(key, 2), x.shape)
            ar, auxr, _ = self._disc(d, x); af, auxf, _ = self._disc(d, jax.lax.stop_gradient(xg))
            return (d_adv * (optax.sigmoid_binary_cross_entropy(ar, jnp.ones_like(ar)).mean()
                             + optax.sigmoid_binary_cross_entropy(af, jnp.zeros_like(af)).mean())
                    + optax.softmax_cross_entropy(auxr, c).mean()
                    + d_ac_fake * optax.softmax_cross_entropy(auxf, c).mean())

        @jax.jit
        def step(p, d, sg, sd, x, c, eps, key):
            ld, gd = jax.value_and_grad(d_loss)(d, p, x, c, key)
            u, sd = od.update(gd, sd, d); d = optax.apply_updates(d, u)
            (lg, aux), gg = jax.value_and_grad(g_loss, has_aux=True)(p, d, x, c, eps, jax.random.fold_in(key, 7))
            u, sg = og.update(gg, sg, p); p = optax.apply_updates(p, u)
            return p, d, sg, sd, lg, ld, aux

        key = jax.random.PRNGKey(seed)
        p, d = self.p, self.d
        self.history = []
        for it in range(iters):
            idx = rng.choice(n, size=B, p=pw)
            eps = jnp.asarray(rng.normal(size=(B, DZ)), jnp.float32)
            key, sub = jax.random.split(key)
            p, d, sg, sd, lg, ld, aux = step(p, d, sg, sd, X[idx], onehot[idx], eps, sub)
            if log_every and (it % log_every == 0 or it == iters - 1):
                row = dict(it=it, G=float(lg), D=float(ld), rec=float(aux[0]), kl=float(aux[1]), adv=float(aux[2]),
                           fm=float(aux[3]), ac=float(aux[4]))
                if val is not None:
                    _, av, _ = self._disc(d, jnp.asarray(val[0], jnp.float32))
                    row["val_acc"] = float((np.asarray(av).argmax(1) == val[1]).mean())
                    self.p, self.d = p, d
                    ys = np.asarray(val[1])
                    xs = self.sample_batch(ys, seed=it)
                    _, ag, _ = self._disc(d, jnp.asarray(xs, jnp.float32))
                    row["syn_acc"] = float((np.asarray(ag).argmax(1) == ys).mean())
                self.history.append(row)
            if verbose and it % 1000 == 0:
                print(f"   vaegan it {it} G {float(lg):.3f} D {float(ld):.3f} rec {float(aux[0]):.3f} kl {float(aux[1]):.3f}", flush=True)
        self.p, self.d = p, d
        return self

    def sample(self, state, n, seed=0):
        """n synthetic frames of one state (h from the prior, plus the learned output noise)."""
        rng = np.random.default_rng(seed)
        c = jax.nn.one_hot(jnp.full(n, state), self.ns)
        h = jnp.asarray(rng.normal(size=(n, DZ)), jnp.float32)
        x = _mlp(self.p["dec"], jnp.concatenate([h, c], 1))
        x = x + jnp.exp(self.p["logsig"]) * jnp.asarray(rng.normal(size=x.shape), jnp.float32)
        return np.asarray(x)

    def sample_batch(self, states, seed=0):
        """One synthetic frame per entry of ``states``."""
        rng = np.random.default_rng(seed)
        c = jax.nn.one_hot(jnp.asarray(states), self.ns)
        h = jnp.asarray(rng.normal(size=(len(states), DZ)), jnp.float32)
        x = _mlp(self.p["dec"], jnp.concatenate([h, c], 1))
        x = x + jnp.exp(self.p["logsig"]) * jnp.asarray(rng.normal(size=x.shape), jnp.float32)
        return np.asarray(x)

    def classify(self, X):
        """Classifier head C_xi(s | e): state probabilities (n, ns)."""
        _, aux, _ = self._disc(self.d, jnp.asarray(X, jnp.float32))
        return np.asarray(jax.nn.softmax(aux, -1))
