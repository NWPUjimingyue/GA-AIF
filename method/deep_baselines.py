"""Deep time-series comparators: InceptionTime, PatchTST and TimesNet.

All three classify the latent state of the current frame from the last L = 32
frames of the 26 standardized evidence channels, exactly like the TCN of
:mod:`method.baselines`: the same causal windows, class-balanced sampling, Adam
with a cosine schedule and the same iteration budget. The architectures follow
the original papers and the classification heads of the Time-Series-Library:

* InceptionTime (Ismail Fawaz et al., 2020): six Inception modules with a
  bottleneck, three convolutions and a max-pooling branch, batch normalization,
  a residual connection every three modules and global average pooling.
* PatchTST (Nie et al., 2023): channel-independent patches of length 8 and
  stride 4, a Transformer encoder shared by all channels and a flattening head.
  Instance normalization is not used, because the channels are standardized
  globally and their levels carry the threat signatures.
* TimesNet (Wu et al., 2023): the dominant periods of the window are found by
  FFT, the window is folded into 2-D tensors of these periods, processed by a
  2-D Inception block and aggregated with amplitude weights.

The models are written in JAX without further libraries so that they run on the
CPU of the pipeline.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

from .assessor import NS
from .baselines import balanced_weights

L = 32


# ---------------------------------------------------------------- building blocks
def _dense_init(key, din, dout):
    return dict(W=jax.random.normal(key, (din, dout)) * np.sqrt(1.0 / din), b=jnp.zeros(dout))


def _dense(p, x):
    return x @ p["W"] + p["b"]


def _conv1d(x, W, pad="SAME"):
    """x (B, T, C), W (k, Cin, Cout)."""
    return jax.lax.conv_general_dilated(x, W, (1,), pad, dimension_numbers=("NWC", "WIO", "NWC"))


def _conv2d(x, W):
    """x (B, H, W, C), W (kh, kw, Cin, Cout), same padding."""
    return jax.lax.conv_general_dilated(x, W, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))


def _ln_init(d):
    return dict(g=jnp.ones(d), b=jnp.zeros(d))


def _ln(p, x):
    m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * p["g"] + p["b"]


def _bn(p, s, x, train, mom=0.9):
    """Batch normalization over all axes but the last; s holds the running moments."""
    ax = tuple(range(x.ndim - 1))
    if train:
        m = x.mean(ax); v = x.var(ax)
        s = dict(m=mom * s["m"] + (1 - mom) * jax.lax.stop_gradient(m), v=mom * s["v"] + (1 - mom) * jax.lax.stop_gradient(v))
    else:
        m, v = s["m"], s["v"]
    return (x - m) / jnp.sqrt(v + 1e-5) * p["g"] + p["b"], s


def _dropout(x, rate, key, train):
    if not train or rate == 0.0 or key is None:
        return x
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0)


# ---------------------------------------------------------------- common training wrapper
class _SeqClassifier:
    """Training and causal inference shared by the three architectures."""
    name = "seq"
    B = 256
    lr = 2e-3

    def init(self, key, cin):
        raise NotImplementedError

    def apply(self, params, state, x, train, key):
        raise NotImplementedError

    def fit(self, Xseq, y, iters=3000, seed=0, ckpt=None, ckpt_every=200):
        """Xseq (n, L, C) windows ending at labelled frames, y (n,) latent states.

        With ``ckpt`` (a file path) the training state is saved every ``ckpt_every``
        iterations and a run that is interrupted resumes from the last save with the
        same random streams, so the result equals that of an uninterrupted run.
        """
        import os
        import pickle
        key = jax.random.PRNGKey(seed)
        key, k0 = jax.random.split(key)
        params, state = self.init(k0, Xseq.shape[-1])
        opt = optax.adam(optax.cosine_decay_schedule(self.lr, iters, 0.05))
        ost = opt.init(params)
        apply = self.apply

        def loss(p, s, xb, yb, k):
            lg, s2 = apply(p, s, xb, True, k)
            return optax.softmax_cross_entropy_with_integer_labels(lg, yb).mean(), s2

        @jax.jit
        def step(p, s, o, xb, yb, k):
            (l, s2), g = jax.value_and_grad(loss, has_aux=True)(p, s, xb, yb, k)
            u, o = opt.update(g, o, p)
            return optax.apply_updates(p, u), s2, o, l

        rng = np.random.default_rng(seed)
        w = balanced_weights(y); pw = w / w.sum()
        Xj = jnp.asarray(Xseq, jnp.float32)
        start = 0
        if ckpt is not None and os.path.exists(ckpt):
            with open(ckpt, "rb") as fh:
                c = pickle.load(fh)
            params, state, ost = jax.tree_util.tree_map(jnp.asarray, (c["params"], c["state"], c["ost"]))
            key = jnp.asarray(c["key"]); rng.bit_generator.state = c["rng"]; start = c["it"]
        l = jnp.nan
        for it in range(start, iters):
            idx = rng.choice(len(y), size=self.B, p=pw)
            key, kd = jax.random.split(key)
            params, state, ost, l = step(params, state, ost, Xj[idx], jnp.asarray(y[idx]), kd)
            if ckpt is not None and (it + 1) % ckpt_every == 0 and it + 1 < iters:
                c = dict(params=jax.device_get(params), state=jax.device_get(state), ost=jax.device_get(ost),
                         key=np.asarray(key), rng=rng.bit_generator.state, it=it + 1)
                with open(ckpt + ".tmp", "wb") as fh:
                    pickle.dump(c, fh)
                os.replace(ckpt + ".tmp", ckpt)
        self.params, self.state = params, state
        self.final_loss = float(l)
        return self

    def proba_seq(self, Xfull, chunk=4096):
        """Xfull (N, K, C) -> (N, K, NS): state probabilities from causal windows."""
        N, K, C = Xfull.shape
        Xp = np.concatenate([np.repeat(Xfull[:, :1], L - 1, 1), Xfull], 1).astype(np.float32)
        p, s = self.params, self.state
        f = jax.jit(lambda x: jax.nn.softmax(self.apply(p, s, x, False, None)[0], -1))
        out = np.zeros((N, K, NS), np.float32)
        idx = np.stack(np.meshgrid(np.arange(N), np.arange(K), indexing="ij"), -1).reshape(-1, 2)
        for a in range(0, len(idx), chunk):
            nn_, kk = idx[a:a + chunk, 0], idx[a:a + chunk, 1]
            W = Xp[nn_[:, None], kk[:, None] + np.arange(L)[None, :]]
            if len(W) < chunk:                       # pad the last chunk to keep one compiled shape
                W = np.concatenate([W, np.zeros((chunk - len(W),) + W.shape[1:], np.float32)])
            out[nn_, kk] = np.asarray(f(jnp.asarray(W)))[:len(nn_)]
        return out


# ---------------------------------------------------------------- InceptionTime
class InceptionTime(_SeqClassifier):
    """Six Inception modules (bottleneck 32, kernels 15, 7, 3, max-pool branch, 32 filters each)."""
    name = "InceptionTime"
    B = 128
    nf = 32
    ks = (15, 7, 3)
    depth = 6

    def _mod_init(self, key, cin):
        k = jax.random.split(key, 5)
        nf, ks = self.nf, self.ks
        p = dict(bott=jax.random.normal(k[0], (1, cin, nf)) * np.sqrt(1.0 / cin),
                 convs=[jax.random.normal(k[1 + i], (kk, nf, nf)) * np.sqrt(2.0 / (kk * nf)) for i, kk in enumerate(ks)],
                 mp=jax.random.normal(k[4], (1, cin, nf)) * np.sqrt(2.0 / cin),
                 bn=dict(g=jnp.ones(4 * nf), b=jnp.zeros(4 * nf)))
        s = dict(m=jnp.zeros(4 * nf), v=jnp.ones(4 * nf))
        return p, s

    def init(self, key, cin):
        keys = jax.random.split(key, self.depth + 3)
        mods, smods, short, sshort = [], [], [], []
        c = cin; res_in = cin
        for d in range(self.depth):
            p, s = self._mod_init(keys[d], c); mods.append(p); smods.append(s); c = 4 * self.nf
            if d % 3 == 2:
                short.append(dict(W=jax.random.normal(keys[self.depth + len(short)], (1, res_in, c)) * np.sqrt(1.0 / res_in),
                                  bn=dict(g=jnp.ones(c), b=jnp.zeros(c))))
                sshort.append(dict(m=jnp.zeros(c), v=jnp.ones(c)))
                res_in = c
        head = _dense_init(keys[-1], c, NS)
        return dict(mods=mods, short=short, head=head), dict(mods=smods, short=sshort)

    @staticmethod
    def _mod(p, s, x, train):
        z = _conv1d(x, p["bott"])
        outs = [_conv1d(z, W) for W in p["convs"]]
        mp = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 3, 1), (1, 1, 1), "SAME")
        outs.append(_conv1d(mp, p["mp"]))
        h, s = _bn(p["bn"], s, jnp.concatenate(outs, -1), train)
        return jax.nn.relu(h), s

    def apply(self, params, state, x, train, key):
        h = x; res = x; smods = []; sshort = []; j = 0
        for d, (p, s) in enumerate(zip(params["mods"], state["mods"])):
            h, s = self._mod(p, s, h, train); smods.append(s)
            if d % 3 == 2:
                sp, ss = params["short"][j], state["short"][j]
                r, ss = _bn(sp["bn"], ss, _conv1d(res, sp["W"]), train); sshort.append(ss)
                h = jax.nn.relu(h + r); res = h; j += 1
        return _dense(params["head"], h.mean(1)), dict(mods=smods, short=sshort)


# ---------------------------------------------------------------- PatchTST
class PatchTST(_SeqClassifier):
    """Channel-independent patches (length 8, stride 4), 2-layer Transformer encoder, flattening head."""
    name = "PatchTST"
    B = 128
    lr = 1e-3
    plen, stride = 8, 4
    d, heads, dff, layers, drop = 64, 4, 128, 2, 0.1

    @property
    def npatch(self):
        return (L + self.stride - self.plen) // self.stride + 1

    def init(self, key, cin):
        k = jax.random.split(key, 4 + 6 * self.layers)
        d = self.d
        p = dict(emb=_dense_init(k[0], self.plen, d), pos=jax.random.normal(k[1], (self.npatch, d)) * 0.02, enc=[])
        for i in range(self.layers):
            kk = k[4 + 6 * i: 10 + 6 * i]
            p["enc"].append(dict(q=_dense_init(kk[0], d, d), k=_dense_init(kk[1], d, d), v=_dense_init(kk[2], d, d),
                                 o=_dense_init(kk[3], d, d), f1=_dense_init(kk[4], d, self.dff), f2=_dense_init(kk[5], self.dff, d),
                                 ln1=_ln_init(d), ln2=_ln_init(d)))
        p["head"] = _dense_init(k[2], cin * self.npatch * d, NS)
        return p, {}

    def apply(self, params, state, x, train, key):
        B, T, C = x.shape
        keys = jax.random.split(key, 2 + 2 * self.layers) if key is not None else [None] * (2 + 2 * self.layers)
        xc = jnp.transpose(x, (0, 2, 1))                                        # (B, C, T)
        xc = jnp.concatenate([xc, jnp.repeat(xc[..., -1:], self.stride, -1)], -1)  # replication padding at the end
        starts = np.arange(self.npatch) * self.stride
        P = xc[..., starts[:, None] + np.arange(self.plen)[None, :]]            # (B, C, n, plen)
        h = _dense(params["emb"], P.reshape(B * C, self.npatch, self.plen)) + params["pos"]
        h = _dropout(h, self.drop, keys[0], train)
        hd = self.d // self.heads
        for i, lp in enumerate(params["enc"]):
            q = _dense(lp["q"], h).reshape(B * C, self.npatch, self.heads, hd)
            kx = _dense(lp["k"], h).reshape(B * C, self.npatch, self.heads, hd)
            v = _dense(lp["v"], h).reshape(B * C, self.npatch, self.heads, hd)
            a = jax.nn.softmax(jnp.einsum("bqhd,bkhd->bhqk", q, kx) / np.sqrt(hd), -1)
            o = _dense(lp["o"], jnp.einsum("bhqk,bkhd->bqhd", a, v).reshape(B * C, self.npatch, self.d))
            h = _ln(lp["ln1"], h + _dropout(o, self.drop, keys[1 + 2 * i], train))
            f = _dense(lp["f2"], jax.nn.gelu(_dense(lp["f1"], h)))
            h = _ln(lp["ln2"], h + _dropout(f, self.drop, keys[2 + 2 * i], train))
        z = _dropout(h.reshape(B, -1), self.drop, keys[-1], train)
        return _dense(params["head"], z), state


# ---------------------------------------------------------------- TimesNet
class TimesNet(_SeqClassifier):
    """Two TimesBlocks (top-3 periods, 2-D Inception with kernels 1, 3, 5, 7), d_model 16, d_ff 32."""
    name = "TimesNet"
    B = 128
    lr = 1e-3
    d, dff, topk, nk, layers, drop = 16, 32, 3, 4, 2, 0.1

    def _inc_init(self, key, cin, cout):
        ks = jax.random.split(key, self.nk)
        return [dict(W=jax.random.normal(ks[i], (2 * i + 1, 2 * i + 1, cin, cout)) * np.sqrt(2.0 / ((2 * i + 1) ** 2 * cin)),
                     b=jnp.zeros(cout)) for i in range(self.nk)]

    def _inc(self, p, x):
        return jnp.mean(jnp.stack([_conv2d(x, q["W"]) + q["b"] for q in p], 0), 0)

    def init(self, key, cin):
        k = jax.random.split(key, 3 + 2 * self.layers)
        p = dict(tok=jax.random.normal(k[0], (3, cin, self.d)) * np.sqrt(2.0 / (3 * cin)), blocks=[], ln=[])
        for i in range(self.layers):
            p["blocks"].append(dict(i1=self._inc_init(k[3 + 2 * i], self.d, self.dff), i2=self._inc_init(k[4 + 2 * i], self.dff, self.d)))
            p["ln"].append(_ln_init(self.d))
        p["head"] = _dense_init(k[1], L * self.d, NS)
        pos = np.zeros((L, self.d)); t = np.arange(L)[:, None]; div = np.exp(np.arange(0, self.d, 2) * (-np.log(1e4) / self.d))
        pos[:, 0::2] = np.sin(t * div); pos[:, 1::2] = np.cos(t * div)
        self.pos = jnp.asarray(pos, jnp.float32)
        return p, {}

    def _fold(self, bp, x, period):
        """Fold (B, L, d) into (B, L/p, p, d), apply the 2-D Inception block, unfold."""
        B = x.shape[0]
        n = -(-L // period); length = n * period
        xp = jnp.concatenate([x, jnp.zeros((B, length - L, self.d), x.dtype)], 1) if length > L else x
        z = xp.reshape(B, n, period, self.d)
        z = self._inc(bp["i2"], jax.nn.gelu(self._inc(bp["i1"], z)))
        return z.reshape(B, length, self.d)[:, :L]

    def _block(self, bp, x):
        amp = jnp.abs(jnp.fft.rfft(x, axis=1))                     # (B, L/2+1, d)
        fl = amp.mean(0).mean(-1).at[0].set(0.0)
        _, top = jax.lax.top_k(fl, self.topk)                       # frequencies 1..L/2
        pw = amp.mean(-1)[:, top]                                   # (B, k)
        branches = [(lambda xx, pp=L // f: self._fold(bp, xx, pp)) for f in range(1, L // 2 + 1)]
        res = jnp.stack([jax.lax.switch(top[i] - 1, branches, x) for i in range(self.topk)], -1)
        w = jax.nn.softmax(pw, 1)[:, None, None, :]
        return (res * w).sum(-1) + x

    def apply(self, params, state, x, train, key):
        keys = jax.random.split(key, 2) if key is not None else [None, None]
        xc = jnp.concatenate([x[:, -1:], x, x[:, :1]], 1)            # circular padding of the token convolution
        h = _conv1d(xc, params["tok"], "VALID") + self.pos
        h = _dropout(h, self.drop, keys[0], train)
        for bp, lp in zip(params["blocks"], params["ln"]):
            h = _ln(lp, self._block(bp, h))
        z = _dropout(jax.nn.gelu(h).reshape(x.shape[0], -1), self.drop, keys[1], train)
        return _dense(params["head"], z), state


MODELS = dict(InceptionTime=InceptionTime, PatchTST=PatchTST, TimesNet=TimesNet)
