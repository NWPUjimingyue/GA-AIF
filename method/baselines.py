"""Discriminative comparators of Section V-A: XGBoost, random forest and a TCN.

XGBoost and the random forest classify every frame from a causal one-second
window of means and standard deviations (:func:`window_features`); the TCN sees
the last 32 frames. All are trained on the 31 states with class-balanced weights.
The AC-VAEGAN classifier and the MLP comparator are in :mod:`method.vaegan`.
"""
import numpy as np
import jax, jax.numpy as jnp, optax
from sklearn.ensemble import RandomForestClassifier
from .assessor import transform, NS

W = 10


def window_features(E):
    """E (N,K,26) raw -> (N,K,78): current frame, 1-s mean and std (causal)."""
    X = transform(E)
    N, K, C = X.shape
    cs = np.cumsum(np.concatenate([np.zeros((N, 1, C)), X], 1), 1)
    cs2 = np.cumsum(np.concatenate([np.zeros((N, 1, C)), X ** 2], 1), 1)
    k = np.arange(K); lo = np.maximum(0, k - W + 1); n = (k - lo + 1)[None, :, None]
    m = (cs[:, k + 1] - cs[:, lo]) / n
    v = (cs2[:, k + 1] - cs2[:, lo]) / n - m ** 2
    return np.concatenate([X, m, np.sqrt(np.maximum(v, 0))], -1)


def balanced_weights(y):
    """Sample weights that balance the 31 states."""
    cnt = np.bincount(y, minlength=NS).astype(float)
    w = 1.0 / np.maximum(cnt[y], 1.0)
    return w / w.mean()


class XGB:
    """Gradient-boosted trees: 250 trees of depth 6, learning rate 0.1."""

    def fit(self, X, y, seed=0):
        """Fit on window features X (n, 78) with states y (n,)."""
        self.classes = np.unique(y)
        self.map = {c: i for i, c in enumerate(self.classes)}
        yy = np.array([self.map[c] for c in y])
        from xgboost import XGBClassifier          # imported here, so the ROS 2 nodes need no XGBoost
        self.m = XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.1, subsample=0.8,
                               colsample_bytree=0.8, tree_method="hist", verbosity=0, random_state=seed, n_jobs=2)
        self.m.fit(X, yy, sample_weight=balanced_weights(y))
        return self

    def proba(self, X):
        """State probabilities (n, 31); states absent from training get zero."""
        p = self.m.predict_proba(X)
        out = np.zeros((X.shape[0], NS)); out[:, self.classes] = p
        return out


class RF:
    """Random forest: 200 trees, minimum leaf size 3, balanced class weights."""

    def fit(self, X, y, seed=0):
        """Fit on window features X (n, 78) with states y (n,)."""
        self.m = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=2, random_state=seed,
                                        class_weight="balanced")
        self.m.fit(X, y)
        return self

    def proba(self, X):
        """State probabilities (n, 31); states absent from training get zero."""
        p = self.m.predict_proba(X)
        out = np.zeros((X.shape[0], NS)); out[:, self.m.classes_] = p
        return out


class TCN:
    """Causal temporal convolutional network on the last 32 frames."""
    L = 32

    def _init(self, key, cin):
        ks = jax.random.split(key, 5)
        conv = []
        c = cin
        for i, d in enumerate([1, 2, 4, 8]):
            conv.append((jax.random.normal(ks[i], (3, c, 48)) * np.sqrt(1.0 / (3 * c)), jnp.zeros(48), d))
            c = 48
        head = (jax.random.normal(ks[4], (48, NS)) * np.sqrt(1.0 / 48), jnp.zeros(NS))
        return conv, head

    @staticmethod
    def _fwd(conv, head, x):
        h = x
        for W_, b, d in conv:
            hp = jnp.pad(h, ((0, 0), (2 * d, 0), (0, 0)))
            h = jax.lax.conv_general_dilated(hp, W_, (1,), "VALID", rhs_dilation=(d,),
                                             dimension_numbers=("NWC", "WIO", "NWC")) + b
            h = jax.nn.relu(h)
        return h[:, -1] @ head[0] + head[1]

    def fit(self, Xseq, y, iters=3000, B=256, seed=0):
        """Xseq (n, L, C) windows ending at labelled frames, y (n,)."""
        key = jax.random.PRNGKey(seed)
        conv, head = self._init(key, Xseq.shape[-1])
        self.d = [c[2] for c in conv]
        params = dict(conv=[(c[0], c[1]) for c in conv], head=head)
        opt = optax.adam(optax.cosine_decay_schedule(2e-3, iters, 0.05)); st = opt.init(params)
        dil = self.d
        fwd = self._fwd

        def loss(p, xb, yb):
            conv_ = [(W_, b, d) for (W_, b), d in zip(p["conv"], dil)]
            lg = fwd(conv_, p["head"], xb)
            return optax.softmax_cross_entropy_with_integer_labels(lg, yb).mean()

        @jax.jit
        def step(p, s, xb, yb):
            l, g = jax.value_and_grad(loss)(p, xb, yb)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s, l

        rng = np.random.default_rng(seed)
        w = balanced_weights(y); pw = w / w.sum()
        Xj = Xseq if isinstance(Xseq, LazyWindows) else jnp.asarray(Xseq, jnp.float32)
        for it in range(iters):
            idx = rng.choice(len(y), size=B, p=pw)
            params, st, l = step(params, st, jnp.asarray(Xj[idx], jnp.float32), jnp.asarray(y[idx]))
        self.params = params
        return self

    def proba_seq(self, Xfull):
        """Xfull (N,K,C) -> (N,K,NS), causal windows."""
        N, K, C = Xfull.shape
        Xp = np.concatenate([np.repeat(Xfull[:, :1], self.L - 1, 1), Xfull], 1)
        conv_ = [(W_, b, d) for (W_, b), d in zip(self.params["conv"], self.d)]
        f = jax.jit(lambda x: jax.nn.softmax(self._fwd(conv_, self.params["head"], x), -1))
        out = np.zeros((N, K, NS))
        for k in range(K):
            out[:, k] = np.asarray(f(jnp.asarray(Xp[:, k:k + self.L], jnp.float32)))
        return out


class LazyWindows:
    """The windows of ``seq_windows``, built batch by batch from the padded series (same values, bounded memory)."""

    def __init__(self, Xfull, idx_n, idx_k, L=32):
        self.Xp = np.concatenate([np.repeat(Xfull[:, :1], L - 1, 1), Xfull], 1).astype(np.float32)
        self.n, self.k, self.L = np.asarray(idx_n), np.asarray(idx_k), L
        self.shape = (len(self.n), L, Xfull.shape[-1])

    def __len__(self):
        return len(self.n)

    def __getitem__(self, idx):
        return self.Xp[self.n[idx][:, None], self.k[idx][:, None] + np.arange(self.L)]


def seq_windows(Xfull, idx_n, idx_k, L=32):
    """Windows of the last L frames ending at frames (idx_n, idx_k), padded at the start of an episode."""
    Xp = np.concatenate([np.repeat(Xfull[:, :1], L - 1, 1), Xfull], 1)
    return np.stack([Xp[n, k:k + L] for n, k in zip(idx_n, idx_k)])
