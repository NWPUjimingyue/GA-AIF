"""Attacks on the learned obstacle detector (intelligence domain).

The adversarial patch is optimised by expectation over transformation (EOT)
against the trained detector, over distances of 4 to 14 m, lateral offsets of
+-1.5 m and an altitude band around the cruise altitude. A second variant also
matches the detector features of benign low-visibility obstacles (feature
matching), which tests whether a patch can imitate the benign cause.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax
from . import vision as V

H0 = 7.5


def eot_scenes(rng, B, band, d_rng=(4.0, 14.0), dh=None):
    """Scenes with a single pillar ahead; camera altitude within +-band of cruise (or offset dh)."""
    sc = V.sample_scenes(rng, B, mode="eval")
    sc["valid"][:] = False; sc["valid"][:, 0] = True
    d = rng.uniform(*d_rng, B); y = rng.uniform(-1.5, 1.5, B)
    sc["cen"][:, 0, 0] = d; sc["cen"][:, 0, 1] = y
    sc["cam"][:, 2] = H0 + (rng.uniform(-band, band, B) if dh is None else dh)
    sc["talpha"][:, 0] = rng.uniform(0.55, 1.0, (B, 1, 1))
    return sc


def optimise_patch(det_params, band=0.4, iters=1500, B=128, seed=0, tv=0.02, verbose=False):
    """EOT patch (8 x 8 texture in [0, 1]) that minimises the detection logit, with total variation weight tv."""
    rng = np.random.default_rng(seed)
    params = [(jnp.asarray(W), jnp.asarray(b)) for W, b in det_params]
    u = jnp.zeros((V.GRID, V.GRID))
    opt = optax.adam(0.08); st = opt.init(u)
    keys = V.KEYS

    def loss(u, args):
        tex = jax.nn.sigmoid(u)
        a = list(args); a[5] = a[5].at[:, 0].set(tex)
        img = V.render(*a)
        lg, _, _, _ = V.det_forward(params, img)
        tvl = jnp.abs(jnp.diff(tex, axis=0)).mean() + jnp.abs(jnp.diff(tex, axis=1)).mean()
        return jax.nn.softplus(lg).mean() + tv * tvl

    @jax.jit
    def step(u, st, args):
        l, g = jax.value_and_grad(loss)(u, args)
        upd, st = opt.update(g, st, u)
        return optax.apply_updates(u, upd), st, l

    for it in range(iters):
        sc = eot_scenes(rng, B, band)
        args = tuple(jnp.asarray(sc[k]) for k in keys)
        u, st, l = step(u, st, args)
        if verbose and it % 300 == 0:
            print(f"  patch it {it} loss {float(l):.3f}", flush=True)
    return np.asarray(jax.nn.sigmoid(u))


def detection_rate(det_params, tex, alpha_op, dh, rng, B=600, d_rng=(4.0, 14.0), wrap=None):
    """Detection rate of a single pillar carrying `tex` (patch band) or `wrap`
    (full height) at altitude offset dh."""
    sc = eot_scenes(rng, B, 0.0, d_rng=d_rng, dh=dh)
    if wrap is not None:
        sc["wrap"][:, 0] = wrap[rng.integers(len(wrap), size=B)]; sc["walpha"][:, 0] = alpha_op
        sc["talpha"][:, 0] = 0.0
    elif tex is not None:
        sc["tex"][:, 0] = tex if tex.ndim == 2 else tex[rng.integers(len(tex), size=B)]
        sc["talpha"][:, 0] = alpha_op
    else:
        sc["talpha"][:, 0] = 0.0
    img = np.asarray(V.render_jit(*[jnp.asarray(sc[k]) for k in V.KEYS]))
    lg, *_ = V.det_forward_np(det_params, img)
    return (lg > 0).mean(), 1 / (1 + np.exp(-np.clip(lg, -30, 30)))


def lowvis_scenes(rng, B, band):
    """Scenes with a benign low-visibility pillar (contrast 0.025 to 0.09)."""
    sc = eot_scenes(rng, B, band)
    sc["talpha"][:, 0] = 0.0
    sc["contrast"][:, 0] = np.sign(sc["contrast"][:, 0]) * rng.uniform(0.025, 0.09, B)
    return sc


def optimise_masquerade_patch(det_params, band=0.4, iters=1500, B=128, seed=0, tv=0.02, lam=2.0, verbose=False):
    """EOT patch that suppresses detection while matching the first two moments of
    the detector's penultimate features under benign low-visibility obstacles
    (feature matching, the moment form of a GAN discriminator)."""
    rng = np.random.default_rng(seed)
    params = [(jnp.asarray(W), jnp.asarray(b)) for W, b in det_params]
    u = jnp.zeros((V.GRID, V.GRID))
    opt = optax.adam(0.08); st = opt.init(u)
    keys = V.KEYS

    def loss(u, args, href):
        tex = jax.nn.sigmoid(u)
        a = list(args); a[5] = a[5].at[:, 0].set(tex)
        img = V.render(*a)
        lg, _, _, h = V.det_forward(params, img)
        tvl = jnp.abs(jnp.diff(tex, axis=0)).mean() + jnp.abs(jnp.diff(tex, axis=1)).mean()
        fm = ((h.mean(0) - href.mean(0)) ** 2).mean() + ((h.std(0) - href.std(0)) ** 2).mean()
        return jax.nn.softplus(lg).mean() + tv * tvl + lam * fm

    @jax.jit
    def step(u, st, args, href):
        l, g = jax.value_and_grad(loss)(u, args, href)
        upd, st = opt.update(g, st, u)
        return optax.apply_updates(u, upd), st, l

    for it in range(iters):
        sc = eot_scenes(rng, B, band)
        args = tuple(jnp.asarray(sc[k]) for k in keys)
        lv = lowvis_scenes(rng, B, band)
        img = V.render_jit(*[jnp.asarray(lv[k]) for k in keys])
        _, _, _, href = V.det_forward(params, img)
        u, st, l = step(u, st, args, href)
        if verbose and it % 300 == 0:
            print(f"  masq patch it {it} loss {float(l):.3f}", flush=True)
    return np.asarray(jax.nn.sigmoid(u))
