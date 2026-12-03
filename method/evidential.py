"""Belief reasoning of GA-AIF and the evidential comparators (Section III-E, Lemma 2, Table S10).

Belief functions on a frame of K classes (the latent states, or the mechanisms)
    A source that outputs class probabilities p is a Bayesian mass function, m({k}) = p_k.
    Contextual discounting (Mercier, Quost and Denoeux) assigns the source a reliability
    beta_k in [0, 1] for every true class k. The discounted plausibility of a singleton is
        pl_k = 1 - beta_k (1 - p_k),
    so a class in which the source is unreliable keeps a plausibility of at least 1 - beta_k,
    and the mass of a confident wrong answer moves to the meta-class that also contains it.
    :func:`fit_reliability` estimates beta by least squares between pl and the class
    indicator; the problem separates over the classes, so the solution is closed form.

Dempster combination with a Bayesian prediction (Lemma 2)
    Combining the predicted belief q^- with a discounted source by Dempster's rule gives
        q(s) proportional to q^-(s) pl_s,   with degree of conflict  K = 1 - sum_s q^-(s) pl_s,
    so the belief update keeps the form of Lemma 1 with the plausibility as likelihood, and
    the free energy at its minimum is -log(1 - K). :class:`TrustedEmission` replaces the
    passive factor psi_M of GA-AIF by the discounted plausibility; the private probe factor
    psi_R stays trusted.

Cautious report with meta-classes
    :func:`cautious_sets` keeps every class whose pignistic probability reaches eps times the
    largest one (the cautious decision rule of Liu et al.); a set of two or more classes is a
    meta-class. :func:`utility` scores set-valued reports by the discounted accuracy and the
    utilities u65 and u80 of Zaffalon et al.

Evidential comparators
    :class:`EDL`    evidential deep learning (Sensoy et al.): ReLU evidence, Dirichlet opinion,
                    expected squared error with an annealed Kullback-Leibler penalty
    :class:`TMC`    trusted multi-view classification (Han et al.): one evidential network per
                    evidence block, opinions combined by the reduced Dempster rule
    :class:`EKNN`   evidential k-nearest neighbours (Denoeux)
Every comparator returns the pignistic probabilities (n, K) and the mass of ignorance (n,).
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------------- belief functions
def fit_reliability(P, y, K=None, weights=None, floor=0.0):
    """Contextual reliabilities beta (K,) of a Bayesian source with outputs P (n, K) on labelled frames y (n,).

    Minimises sum_i w_i sum_k (pl_ik - delta_ik)^2 with pl_ik = 1 - beta_k (1 - P_ik); the objective
    separates over k, so beta_k = clip(sum_i w_i (1 - delta_ik)(1 - P_ik) / sum_i w_i (1 - P_ik)^2, floor, 1).
    """
    P = np.asarray(P, float); y = np.asarray(y)
    K = P.shape[1] if K is None else K
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    D = np.eye(K)[y]
    A = 1.0 - P
    num = (w[:, None] * (1.0 - D) * A).sum(0)
    den = (w[:, None] * A * A).sum(0)
    beta = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0)
    return np.clip(beta, floor, 1.0)


def balance_weights(y, K):
    """Weights that give every class present in y the same total weight."""
    cnt = np.bincount(y, minlength=K).astype(float)
    w = 1.0 / np.maximum(cnt[y], 1.0)
    return w / w.mean()


def discounted_pl(P, beta):
    """Singleton plausibilities of a Bayesian source after contextual discounting: 1 - beta (1 - P)."""
    return 1.0 - np.asarray(beta)[None] * (1.0 - P)


def dempster_bayes(q_pred, pl):
    """Dempster combination of a Bayesian belief q_pred (n, K) with a source of singleton plausibilities pl (n, K).

    Returns the combined (Bayesian) belief and the degree of conflict K = 1 - sum q_pred pl.
    """
    j = q_pred * pl
    z = j.sum(-1, keepdims=True)
    return j / np.maximum(z, 1e-300), 1.0 - z[..., 0]


def pair_mass(P, beta, i, j):
    """Mass that contextual discounting moves to the meta-class {i, j} of a Bayesian source.

    For a Bayesian source, m({i, j}) = (P_i (1 - beta_j) + P_j (1 - beta_i)) prod_{k not in {i, j}} beta_k.
    """
    rest = np.prod(np.delete(beta, [i, j]))
    return (P[..., i] * (1 - beta[j]) + P[..., j] * (1 - beta[i])) * rest


def cautious_sets(p, eps):
    """Cautious report: boolean (n, K) set of the classes whose probability reaches eps times the largest one."""
    p = np.asarray(p, float)
    return p >= eps * p.max(-1, keepdims=True)


def utility(sets, y):
    """Discounted accuracy and the utilities u65 and u80 (Zaffalon et al.) of set-valued reports.

    sets (n, K) boolean, y (n,) true classes. A correct set of size m scores 1/m (discounted accuracy),
    1.6/m - 0.6/m^2 (u65) or 2.2/m - 1.2/m^2 (u80); a wrong set scores zero.
    """
    sets = np.asarray(sets, bool); y = np.asarray(y)
    m = sets.sum(1).astype(float)
    hit = sets[np.arange(len(y)), y]
    da = np.where(hit, 1.0 / m, 0.0)
    u65 = np.where(hit, 1.6 / m - 0.6 / m ** 2, 0.0)
    u80 = np.where(hit, 2.2 / m - 1.2 / m ** 2, 0.0)
    return dict(disc_acc=float(da.mean()), u65=float(u65.mean()), u80=float(u80.mean()),
                imprecise=float((m > 1).mean()), committed_err=float(((m == 1) & ~hit).mean()),
                set_size=float(m.mean()))


def best_eps(p, y, grid=np.linspace(0.05, 1.0, 20)):
    """Threshold eps of the cautious report with the largest u65 on labelled data."""
    best = max(grid, key=lambda e: (utility(cautious_sets(p, e), y)["u65"], e))
    return float(best)


# ----------------------------------------------------------------------------- GA-AIF with belief reasoning
class TrustedEmission:
    """Passive factor of GA-AIF replaced by the contextually discounted plausibility of the AC-VAEGAN source.

    log psi_M(s, e) = log(1 - beta_s (1 - C_xi(s | e))); with beta = 1 this is the scaled likelihood of
    Eq. (11) up to a constant. The probe factor is the trusted factor of the base emission.
    """

    def __init__(self, base, beta):
        self.base = base; self.beta = np.asarray(beta, float)
        self.probe = base.probe

    def source(self, X):
        """Class probabilities of the passive source (n, NS)."""
        return self.base.gen.classify(X)

    def loglik_main(self, X, blocks=None):
        """log of the discounted plausibility (n, NS)."""
        return np.log(discounted_pl(self.source(X), self.beta) + 1e-12)

    def loglik_probe(self, X, pi):
        return self.base.loglik_probe(X, pi)

    def __getattr__(self, name):
        if name in ("base", "beta", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.base, name)


class ContextualTrust:
    """Local contextual reliability of the passive assessor (inner reliability of Liu et al., estimated from neighbours).

    The reference frames are labelled frames with known states (validation frames and red team records) together
    with the assessor's own beliefs there. For a query frame x the reliabilities beta_s(x) solve the least-squares
    problem of :func:`fit_reliability` on the k nearest reference frames in the space of standardized evidence, so
    the assessor is discounted only where it was wrong on similar evidence. States listed in ``keep`` are never
    discounted.
    """

    def __init__(self, Xref, Qref, Sref, K, k=50, keep=(0,)):
        self.X = np.asarray(Xref, np.float32); self.k = k
        self.nn = NearestNeighbors(n_neighbors=k).fit(self.X)
        self.A = (1.0 - np.asarray(Qref, np.float32)); self.S = np.asarray(Sref); self.K = K; self.keep = list(keep)

    def neighbours(self, X):
        """Indices of the k nearest reference frames: exhaustive search for the few frames of an online step,
        a tree for large batches."""
        if len(X) > 64 or not hasattr(self, "X"):          # assessors pickled before the exhaustive search use the tree
            return self.nn.kneighbors(X)[1]
        if not hasattr(self, "_x2"):
            self._x2 = (self.X * self.X).sum(1)
        d = self._x2[None] - 2.0 * X @ self.X.T
        return np.argpartition(d, self.k - 1, axis=1)[:, :self.k]

    def beta(self, X, chunk=4096):
        """Reliabilities (m, K) of the assessor at the query frames X (m, d)."""
        X = np.asarray(X, np.float32); out = np.ones((len(X), self.K), np.float32)
        for i in range(0, len(X), chunk):
            idx = self.neighbours(X[i:i + chunk])
            A = self.A[idx]; D = np.eye(self.K, dtype=np.float32)[self.S[idx]]
            num = ((1.0 - D) * A).sum(1); den = (A * A).sum(1)
            b = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 1.0)
            ms = getattr(self, "min_support", 0)
            if ms > 0:                       # reliabilities supported by fewer than ms frames of the state are kept at 1
                b = np.where(D.sum(1) >= ms, b, 1.0)
            out[i:i + chunk] = np.clip(b, 0.0, 1.0)
        out[:, self.keep] = 1.0
        return out


PAIRS = {4: (6,), 5: (9, 10)}     # benign mechanism -> attacks that imitate it (drift <- spoofing; low visibility <- patch, backdoor)


def trust(q, beta):
    """Belief after contextual discounting, mapped back to a probability by the plausibility transformation:
    q~(s) proportional to pl(s) = 1 - beta_s (1 - q(s))."""
    pl = 1.0 - beta * (1.0 - q)
    return pl / pl.sum(-1, keepdims=True)


class TrustedFilter:
    """GA-AIF filter with belief reasoning: after every update by Lemma 1 the belief is discounted by the local
    reliability of the assessor and mapped back by the plausibility transformation, so a belief that the red team
    showed to be wrong on similar evidence keeps the plausibility of the competing states (Section III-E)."""

    def __init__(self, base, ctx, feedback=True, split=False):
        self.f = base; self.ctx = ctx; self.feedback = feedback; self.split = split
        self.em, self.A, self.Te = base.em, base.A, base.Te
        self.std_main, self.std_probe, self.q0 = base.std_main, base.std_probe, base.q0
        self.probe_w = getattr(base, "probe_w", None); self.probe_shift = getattr(base, "probe_shift", None)
        self.outcome = getattr(base, "outcome", None)

    def run(self, E, pi=None, use_probe=True, blocks=None, use_prior=True):
        from .assessor import transform, MAIN, PROBE, NS
        N, K, _ = E.shape
        X = transform(E); Xm = self.std_main(X[..., MAIN]); Xp = self.std_probe(X[..., PROBE])
        pi = np.zeros((N, K), int) if pi is None else pi
        B = self.ctx.beta(Xm.reshape(-1, Xm.shape[-1])).reshape(N, K, -1)
        Q = np.zeros((N, K, NS)); F = np.zeros((N, K)); Qraw = np.zeros((N, K, NS))
        self.reset(N)
        for k in range(K):
            Q[:, k] = self._update(Xm[:, k], Xp[:, k], pi[:, k], B[:, k], use_probe, blocks, use_prior)
            Qraw[:, k] = self.qraw; F[:, k] = self.F
        self.Qraw = Qraw
        return Q, F

    def reset(self, N):
        self.lq = np.log(np.broadcast_to(self.q0, (N, len(self.q0)))).copy(); self.lqM = self.lq.copy()
        self.lr = self.lq.copy(); self.lp = self.lq.copy(); self.lqD = self.lq.copy()
        self._track = dict(z=np.full(N, -np.inf), p=np.zeros(N, int)); self._aux = np.zeros(N)

    def _update(self, Xm, Xp, pi, beta, use_probe=True, blocks=None, use_prior=True):
        """One frame of belief reasoning.

        split (default of stage 2): two exact recursions of Lemma 1, the passive belief q^M from the passive
        evidence and the full belief q from all evidence; only the passive belief is discounted, and the probe
        evidence enters through the ratio q / q^M, so the trusted belief is the combination by Dempster's rule of the
        discounted passive source with the distinct probe source. feedback (original): the trusted belief replaces
        the belief in the next prediction."""
        from scipy.special import logsumexp
        from .assessor import frame_loglik, frame_parts
        logA = np.log(self.A); N = Xm.shape[0]
        pred = (lambda lq: logsumexp(lq[:, :, None] + logA[None], 1)) if use_prior else \
            (lambda lq: np.log(np.full_like(lq, 1.0 / lq.shape[1])))
        if getattr(self, "split", False):
            a, b = frame_parts(self, Xm, Xp, pi, use_probe, blocks)
            # detection belief: the passive recursion over all frames, which reports the presence of a threat
            ljD = pred(self.lqD) + a; self.lqD = ljD - logsumexp(ljD, 1, keepdims=True)
            if getattr(self, "no_outcome", False):          # ablation: probes act only through the passive channels
                b = np.zeros_like(b)
            elif getattr(self, "mask", False):              # stage 3: the frames of a probe window enter only
                a = np.where((np.asarray(pi) > 0)[:, None], 0.0, a)   # the probe outcome (disjoint observations)
            ljM = pred(self.lqM) + a; self.lqM = ljM - logsumexp(ljM, 1, keepdims=True)
            beta = self.cap_pairs(beta, np.exp(self.lqM))
            beta = self.hold_pairs(beta)
            lj = pred(self.lq) + a + b; lz = logsumexp(lj, 1, keepdims=True); self.lq = lj - lz
            # probe source: the same Markov prior driven only by the probe outcomes, relative to the prior alone
            lr = pred(self.lr) + b; self.lr = lr - logsumexp(lr, 1, keepdims=True)
            lp = pred(self.lp); self.lp = lp - logsumexp(lp, 1, keepdims=True)
            lpl = np.log(1.0 - beta * (1.0 - np.exp(self.lqM)) + 1e-300) + (self.lr - self.lp)
            self.F = -lz[:, 0]; self.qraw = np.exp(self.lq)
            return np.exp(lpl - logsumexp(lpl, 1, keepdims=True))
        ll = frame_loglik(self, Xm, Xp, pi, use_probe, blocks)
        lj = pred(self.lq) + ll; lz = logsumexp(lj, 1, keepdims=True)
        q = np.exp(lj - lz); qt = trust(q, beta); self.F = -lz[:, 0]; self.qraw = q
        self.lq = np.log(qt + 1e-300) if getattr(self, "feedback", True) else lj - lz
        return qt

    def cap_pairs(self, beta, qM):
        """Reliability cap of the confusable pairs: where the passive belief attributes the threat to a benign
        mechanism b that an attack a can imitate, the reliability of the passive belief for the states of a is at
        most pair_cap (Lemma S1: a generative attacker can make the passive evidence of a and b alike)."""
        cap = getattr(self, "pair_cap", None)
        if cap is None:
            return beta
        from .assessor import MECH, STATE_CLS
        top = np.argmax(qM @ MECH, 1)
        beta = beta.copy()
        for b_, attacks in PAIRS.items():
            m = top == b_
            if m.any():
                cols = np.isin(STATE_CLS, attacks)
                beta[np.ix_(m, cols)] = np.minimum(beta[np.ix_(m, cols)], cap)
        return beta

    def hold_pairs(self, beta):
        """Stage 4: the reliability cap also holds while the probe source supports an attack of a pair by more
        than ``hold`` nats over the prior (log of r / p of its best state), whatever the passive belief attributes the
        threat to, so that passive evidence that resumes after a probe window cannot overrule the outcome."""
        h = getattr(self, "hold", None); cap = getattr(self, "pair_cap", None)
        if h is None or cap is None:
            return beta
        from .assessor import STATE_CLS
        sup = self.lr - self.lp
        beta = beta.copy()
        for b_, attacks in PAIRS.items():
            cols = np.isin(STATE_CLS, attacks)
            m = sup[:, cols].max(1) > h
            if m.any():
                beta[np.ix_(m, cols)] = np.minimum(beta[np.ix_(m, cols)], cap)
        return beta

    def step(self, e_k, pi_k):
        from .assessor import transform, MAIN, PROBE
        X = transform(e_k[:, None])[:, 0]
        Xm = self.std_main(X[:, MAIN]); Xp = self.std_probe(X[:, PROBE])
        return self._update(Xm, Xp, pi_k, self.ctx.beta(Xm))


# ----------------------------------------------------------------------------- evidential comparators
def _mlp_init(key, sizes):
    ps = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        ps.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i]), jnp.zeros(sizes[i + 1])))
    return ps


def _mlp(ps, x):
    for i, (W, b) in enumerate(ps):
        x = x @ W + b
        if i < len(ps) - 1:
            x = jax.nn.leaky_relu(x, 0.2)
    return x


def _edl_loss(alpha, y1, lam, kind="ce"):
    """Evidential loss of Sensoy et al.: the expected cross-entropy (``ce``, digamma form, also used by Han et al.)
    or the expected squared error (``mse``) under Dir(alpha), plus lam times KL(Dir(alpha_tilde) || Dir(1))."""
    S = alpha.sum(-1, keepdims=True); p = alpha / S
    if kind == "ce":
        err = (y1 * (jax.scipy.special.digamma(S) - jax.scipy.special.digamma(alpha))).sum(-1)
    else:
        err = ((y1 - p) ** 2 + p * (1 - p) / (S + 1)).sum(-1)
    at = y1 + (1 - y1) * alpha                                  # misleading evidence only
    K = alpha.shape[-1]; St = at.sum(-1)
    kl = (jax.scipy.special.gammaln(St) - jax.scipy.special.gammaln(K) - jax.scipy.special.gammaln(at).sum(-1)
          + ((at - 1) * (jax.scipy.special.digamma(at) - jax.scipy.special.digamma(St)[:, None])).sum(-1))
    return (err + lam * kl).mean()


def _balanced_batches(y, K, B, iters, seed):
    rng = np.random.default_rng(seed)
    w = balance_weights(y, K); pw = w / w.sum()
    for _ in range(iters):
        yield rng.choice(len(y), size=B, p=pw)


class EDL:
    """Evidential deep learning: MLP (hid, hid) with ReLU evidence and a Dirichlet opinion."""

    def __init__(self, K, hid=128):
        self.K = K; self.hid = hid

    def fit(self, X, y, iters=4000, B=512, seed=0, anneal=0.1, kind="ce", lam_max=1.0, act="relu"):
        X = jnp.asarray(X, jnp.float32); Y1 = jax.nn.one_hot(jnp.asarray(y), self.K)
        p = _mlp_init(jax.random.PRNGKey(seed), [X.shape[1], self.hid, self.hid, self.K])
        opt = optax.adam(optax.cosine_decay_schedule(1e-3, iters, 0.05)); st = opt.init(p)
        self.act = jax.nn.relu if act == "relu" else (jax.nn.softplus if act == "softplus" else jnp.exp)

        def loss(p, xb, yb, lam):
            return _edl_loss(self.act(_mlp(p, xb)) + 1.0, yb, lam, kind)

        @jax.jit
        def step(p, st, xb, yb, lam):
            l, g = jax.value_and_grad(loss)(p, xb, yb, lam)
            u, st = opt.update(g, st, p)
            return optax.apply_updates(p, u), st, l

        for it, idx in enumerate(_balanced_batches(np.asarray(y), self.K, B, iters, seed)):
            lam = lam_max * min(1.0, it / max(1.0, anneal * iters))
            p, st, _ = step(p, st, X[idx], Y1[idx], lam)
        self.p = p
        self._f = jax.jit(lambda x: self.act(jnp.clip(_mlp(self.p, x), -50, 50)) + 1.0)
        return self

    def opinion(self, X, chunk=65536):
        """Pignistic probabilities (n, K) and uncertainty mass u = K / S (n,)."""
        X = np.asarray(X, np.float32)
        al = np.concatenate([np.asarray(self._f(jnp.asarray(X[i:i + chunk]))) for i in range(0, len(X), chunk)])
        S = al.sum(1, keepdims=True)
        b = (al - 1) / S; u = self.K / S[:, 0]
        return b + u[:, None] / self.K, u


def _reduced_dempster(b1, u1, b2, u2):
    """Reduced Dempster rule of two subjective opinions (Han et al.)."""
    C = (b1[:, :, None] * b2[:, None, :]).sum((1, 2)) - (b1 * b2).sum(1)
    z = 1.0 - C
    b = (b1 * b2 + b1 * u2[:, None] + b2 * u1[:, None]) / z[:, None]
    u = u1 * u2 / z
    return b, u


class TMC:
    """Trusted multi-view classification: one evidential MLP per evidence block, combined by the reduced Dempster rule."""

    def __init__(self, K, views, hid=64):
        self.K = K; self.views = [np.asarray(v) for v in views]; self.hid = hid

    def _opinions(self, ps, x):
        out = []
        for p, v in zip(ps, self.views):
            al = self.act(jnp.clip(_mlp(p, x[:, v]), -50, 50)) + 1.0
            S = al.sum(-1, keepdims=True)
            out.append((al, (al - 1) / S, self.K / S[:, 0]))
        return out

    def _combine(self, ops):
        b, u = ops[0][1], ops[0][2]
        for _, b2, u2 in ops[1:]:
            C = (b.sum(1) * b2.sum(1)) - (b * b2).sum(1)
            z = 1.0 - C
            b, u = (b * b2 + b * u2[:, None] + b2 * u[:, None]) / z[:, None], u * u2 / z
        S = self.K / u
        return b * S[:, None] + 1.0                                    # Dirichlet parameters of the combined opinion

    def fit(self, X, y, iters=4000, B=512, seed=0, anneal=0.1, kind="ce", lam_max=1.0, act="relu"):
        X = jnp.asarray(X, jnp.float32); Y1 = jax.nn.one_hot(jnp.asarray(y), self.K)
        self.act = jax.nn.relu if act == "relu" else jax.nn.softplus
        keys = jax.random.split(jax.random.PRNGKey(seed), len(self.views))
        ps = [_mlp_init(k, [len(v), self.hid, self.hid, self.K]) for k, v in zip(keys, self.views)]
        opt = optax.adam(optax.cosine_decay_schedule(1e-3, iters, 0.05)); st = opt.init(ps)

        def loss(ps, xb, yb, lam):
            ops = self._opinions(ps, xb)
            l = sum(_edl_loss(al, yb, lam, kind) for al, _, _ in ops)
            return l + _edl_loss(self._combine(ops), yb, lam, kind)

        @jax.jit
        def step(ps, st, xb, yb, lam):
            l, g = jax.value_and_grad(loss)(ps, xb, yb, lam)
            u, st = opt.update(g, st, ps)
            return optax.apply_updates(ps, u), st, l

        for it, idx in enumerate(_balanced_batches(np.asarray(y), self.K, B, iters, seed)):
            lam = lam_max * min(1.0, it / max(1.0, anneal * iters))
            ps, st, _ = step(ps, st, X[idx], Y1[idx], lam)
        self.ps = ps
        self._f = jax.jit(lambda x: self._combine(self._opinions(self.ps, x)))
        return self

    def opinion(self, X, chunk=65536):
        """Pignistic probabilities (n, K) and uncertainty mass (n,) of the combined opinion."""
        X = np.asarray(X, np.float32)
        al = np.concatenate([np.asarray(self._f(jnp.asarray(X[i:i + chunk]))) for i in range(0, len(X), chunk)])
        S = al.sum(1, keepdims=True)
        b = (al - 1) / S; u = self.K / S[:, 0]
        return b + u[:, None] / self.K, u


class EKNN:
    """Evidential k-nearest neighbours (Denoeux): every neighbour of class q supports {q} with mass
    alpha exp(-gamma_q d^2); the neighbours are combined by Dempster's rule. At most ``cap``
    reference frames are kept per class."""

    def __init__(self, K, k=10, alpha=0.95, cap=4000):
        self.K = K; self.k = k; self.alpha = alpha; self.cap = cap

    def fit(self, X, y, seed=0):
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:self.cap] for c in np.unique(y)])
        self.X = np.asarray(X[keep], np.float32); self.y = np.asarray(y[keep])
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(self.X)
        self.gamma = np.ones(self.K)
        for c in np.unique(self.y):                                    # gamma_q: inverse mean squared distance in class q
            Z = self.X[self.y == c][:2000]
            if len(Z) > 1:
                d, _ = NearestNeighbors(n_neighbors=min(len(Z), 6)).fit(Z).kneighbors(Z)
                self.gamma[c] = 1.0 / max(np.mean(d[:, 1:] ** 2), 1e-6)
        return self

    def opinion(self, X, chunk=20000):
        """Pignistic probabilities (n, K) and the mass of ignorance (n,)."""
        X = np.asarray(X, np.float32)
        P, U = [], []
        for i in range(0, len(X), chunk):
            d, idx = self.nn.kneighbors(X[i:i + chunk])
            cls = self.y[idx]
            s = self.alpha * np.exp(-self.gamma[cls] * d ** 2)          # support of each neighbour
            lr = np.log1p(-np.minimum(s, 1 - 1e-9))                     # log(1 - s)
            L = np.zeros((len(d), self.K))
            np.add.at(L, (np.repeat(np.arange(len(d)), self.k), cls.ravel()), lr.ravel())
            keepq = np.exp(L)                                           # prod over the neighbours of class q of (1 - s)
            tot = np.exp(L.sum(1))                                      # prod over all neighbours
            mq = (1 - keepq) * tot[:, None] / np.maximum(keepq, 1e-300)
            z = mq.sum(1) + tot
            m = mq / z[:, None]; u = tot / z
            P.append(m + u[:, None] / self.K); U.append(u)
        return np.concatenate(P), np.concatenate(U)
