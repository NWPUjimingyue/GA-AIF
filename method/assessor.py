"""GA-AIF assessor: hierarchical generative model, belief update and probing (Section III).

Latent state (Section III-B)
    s = 0 for nominal flight, otherwise a pair (mechanism c, grade g) with ten
    mechanisms and three grades, so |S| = 31. The domain d(s), the mechanism
    c(s) and the grade are read off the state (``STATE_DOM``, ``STATE_CLS``,
    ``STATE_GRADE``); ``MECH`` maps state beliefs to mechanism beliefs.

Generative model, Eqs. (3) and (4)
    Markov prior A (:func:`fit_transition`, pseudo-count 0.25) and a
    block-structured emission psi = psi_M * psi_R. The passive factor psi_M is
    either a Gaussian mixture per state (:class:`Emission`, the mixture baseline)
    or the classifier head of the AC-VAEGAN used as a scaled likelihood
    C_xi(s | e) / p(s), Eq. (11) (:class:`HybridEmission`, the GA-AIF default).
    The probe factor psi_R is a mixture conditioned on the probe state.

Belief update, Lemma 1 and Eq. (9)
    :class:`Filter` runs the exact forward recursion with an evidence
    temperature T that compensates the frame-to-frame correlation of the
    filtered channels. ``run`` processes recorded evidence; ``reset``/``step``
    is the online interface used inside the closed loop.

Active attribution, Eqs. (17) and (18)
    :class:`EFEPolicy` compares the admissible probes by expected free energy
    G(pi) = -IG(pi) + kappa_pi, with the information gain taken over the
    mechanism belief. Because IG cannot exceed the entropy of that belief
    (Theorem 3), probes are only evaluated when the entropy exceeds the cost.
"""
import numpy as np
from sklearn.mixture import GaussianMixture
from scipy.special import logsumexp
from sim.core import NCLS, DOMAIN_OF

NG = 3                          # severity grades per mechanism
NS = 1 + (NCLS - 1) * NG        # 31 latent states
MAIN = list(range(24))          # passive channels e^M (six blocks)
PROBE = [24, 25]                # probe channels e^prb (navigation and viewpoint statistics)


def state_of(cls, grade):
    """State index of (mechanism, grade); nominal flight is state 0."""
    cls = np.asarray(cls); grade = np.asarray(grade)
    return np.where(cls == 0, 0, 1 + (cls - 1) * NG + grade)


def cls_of_state(s):
    """Mechanism c(s) of a state."""
    s = np.asarray(s)
    return np.where(s == 0, 0, 1 + (s - 1) // NG)


def grade_of_state(s):
    """Grade of a state (-1 for nominal flight)."""
    s = np.asarray(s)
    return np.where(s == 0, -1, (s - 1) % NG)


STATE_CLS = cls_of_state(np.arange(NS))
MECH = np.eye(NCLS)[cls_of_state(np.arange(NS))]   # (NS, NCLS) state-to-mechanism map
STATE_DOM = DOMAIN_OF[STATE_CLS]
STATE_GRADE = grade_of_state(np.arange(NS))


NAV_PI_WIN = 28                 # frames after a navigation probe with probe state 1 (stage 4: 40, the memory of
                                # the navigation statistic, its window of 28 frames and its lags of up to 12 frames)


def probe_state(probe_hist, nav_win=None, view_win=30):
    """pi_k = 1 if a nav probe ran in the last nav_win frames, 2 for a view probe."""
    nav_win = NAV_PI_WIN if nav_win is None else nav_win
    N, K = probe_hist.shape
    pi = np.zeros((N, K), int)
    for k in range(K):
        a = probe_hist[:, max(0, k - nav_win + 1):k + 1]
        b = probe_hist[:, max(0, k - view_win + 1):k + 1]
        pi[:, k] = np.where((a == 1).any(1), 1, np.where((b == 2).any(1), 2, 0))
    return pi


def transform(E):
    """Monotone transforms that make heavy-tailed channels closer to Gaussian."""
    X = np.array(E, dtype=float)
    X[..., 24] = np.log(X[..., 24] + 0.02)
    X[..., 25] = np.arcsinh(X[..., 25] / 0.05)
    X[..., 2] = np.log(X[..., 2] + 0.05)
    X[..., 9] = np.log(X[..., 9] + 0.05)
    X[..., 12] = np.log(X[..., 12] + 0.01)
    X[..., 13] = np.log(X[..., 13] + 0.01)
    X[..., 14] = np.log(X[..., 14] + 0.05)
    X[..., 15] = np.log(X[..., 15] + 0.01)
    X[..., 18] = np.log(X[..., 18] + 0.02)
    X[..., 19] = np.log(X[..., 19] + 0.02)
    X[..., 21] = np.log(X[..., 21] + 0.01)
    X[..., 23] = np.log(X[..., 23] + 0.05)
    X[..., 6] = np.log(X[..., 6] + 0.01)
    return X


class Standardizer:
    """Per-channel standardisation fitted on nominal frames."""

    def fit(self, X):
        """Fit the channel means and standard deviations."""
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-3
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class Emission:
    """Mixture emission: a diagonal Gaussian mixture per state for the passive block, and per
    (probe state, state) for the probe block, with back-off to the mechanism and to nominal
    flight when a state has too few frames under a probe."""

    def __init__(self, ncomp=2, reg=0.05, min_frames=40):
        self.ncomp = ncomp; self.reg = reg; self.min_frames = min_frames

    def fit(self, Xmain, smain, Xprobe, sprobe, piprobe, extra=None):
        """Xmain (n,24) standardized frames with states smain; probe block
        frames Xprobe (m,2) with states sprobe and probe states piprobe.
        extra: optional dict state -> synthetic main-block frames."""
        self.main = {}
        glob_var = Xmain.var(0) + self.reg
        for s in range(NS):
            X = Xmain[smain == s]
            if extra is not None and s in extra:
                X = np.concatenate([X, extra[s]], 0) if len(X) else extra[s]
            self.main[s] = self._fit(X, glob_var)
        self.probe = {}
        pv = Xprobe.var(0) + self.reg
        for pi in range(3):
            for s in range(NS):
                X = Xprobe[(sprobe == s) & (piprobe == pi)]
                if len(X) < self.min_frames:
                    # back off to the mechanism level, then to the nominal state
                    c = STATE_CLS[s]
                    X = Xprobe[(STATE_CLS[sprobe] == c) & (piprobe == pi)]
                    if len(X) < self.min_frames:
                        X = Xprobe[(sprobe == 0) & (piprobe == pi)]
                self.probe[(pi, s)] = self._fit(X, pv)
        return self

    def _fit(self, X, glob_var):
        if len(X) < self.min_frames:
            mu = X.mean(0) if len(X) else np.zeros(len(glob_var))
            return ("g", mu[None], glob_var[None] * 2.0, np.array([0.0]))
        k = self.ncomp if len(X) >= 4 * self.min_frames else 1
        gm = GaussianMixture(k, covariance_type="diag", reg_covar=self.reg, random_state=0, max_iter=200).fit(X)
        return ("g", gm.means_, gm.covariances_, np.log(gm.weights_))

    @staticmethod
    def _ll(model, X):
        _, mu, var, lw = model
        d = X[:, None, :] - mu[None]
        ll = -0.5 * ((d * d) / var[None] + np.log(2 * np.pi * var[None])).sum(-1) + lw[None]
        return logsumexp(ll, 1)

    def loglik_main(self, X, blocks=None):
        """X (n,24) -> (n,NS); blocks: optional list of channel indices kept
        (withdrawn channels are marginalised exactly, diagonal covariances)."""
        out = np.zeros((X.shape[0], NS))
        for s in range(NS):
            m = self.main[s]
            if blocks is not None:
                m = (m[0], m[1][:, blocks], m[2][:, blocks], m[3]); Xs = X[:, blocks]
            else:
                Xs = X
            out[:, s] = self._ll(m, Xs)
        return out

    def loglik_probe(self, X, pi):
        """X (n,2) probe-block frames with probe states pi (n,) -> log psi_R (n,NS)."""
        out = np.zeros((X.shape[0], NS))
        for p in range(3):
            m = pi == p
            if m.any():
                for s in range(NS):
                    out[m, s] = self._ll(self.probe[(p, s)], X[m])
        return out

    def probe_arrays(self, pi):
        """Stack the probe-block mixtures of all states: mu (NS,2,d), var (NS,2,d), lw (NS,2)."""
        if not hasattr(self, "_pa"):
            self._pa = {}
        if pi not in self._pa:
            d = self.probe[(pi, 0)][1].shape[1]
            mu = np.zeros((NS, 2, d)); var = np.ones((NS, 2, d)); lw = np.full((NS, 2), -np.inf)
            for s in range(NS):
                _, m, v, w = self.probe[(pi, s)]
                k = len(w); mu[s, :k] = m; var[s, :k] = v; lw[s, :k] = w - logsumexp(w)
            self._pa[pi] = (mu, var, lw)
        return self._pa[pi]

    def loglik_probe_all(self, X, pi):
        """X (M,d) -> (M,NS) under probe state pi (vectorised)."""
        mu, var, lw = self.probe_arrays(pi)
        d = X[:, None, None, :] - mu[None]
        ll = -0.5 * ((d * d) / var[None] + np.log(2 * np.pi * var[None])).sum(-1) + lw[None]
        return logsumexp(ll, -1)

    def sample_probe_batch(self, rng, states, pi):
        """Draw one probe-block outcome per state in ``states`` under probe pi (used by the EFE)."""
        mu, var, lw = self.probe_arrays(pi)
        w = np.exp(lw[states]); w = w / w.sum(1, keepdims=True)
        comp = (rng.uniform(size=len(states))[:, None] > np.cumsum(w, 1)).sum(1)
        comp = np.minimum(comp, 1)
        m = mu[states, comp]; v = var[states, comp]
        return m + np.sqrt(v) * rng.normal(size=m.shape)

    def sample_probe(self, rng, s, pi, n):
        """Draw n probe-block outcomes of state s under probe pi."""
        _, mu, var, lw = self.probe[(pi, s)]
        comp = rng.choice(len(lw), size=n, p=np.exp(lw - logsumexp(lw)))
        return mu[comp] + np.sqrt(var[comp]) * rng.normal(size=(n, mu.shape[1]))


class HybridEmission:
    """GA-AIF emission: passive factor from the classifier head of the AC-VAEGAN as a scaled
    likelihood, Eq. (11), psi_M(s, e) = C_xi(s | e) / p(s), which equals p(e | s) up to a factor
    that does not depend on s; probe factor from a fitted :class:`Emission`."""

    def __init__(self, gen, prior, probe_em, floor=1e-4):
        self.gen = gen; self.lprior = np.log(prior + 1e-12); self.pe = probe_em; self.floor = floor
        self.probe = probe_em.probe

    def loglik_main(self, X, blocks=None):
        """log psi_M (n, NS) of standardised passive frames X (n, 24)."""
        p = self.gen.classify(X)
        return np.log(p + self.floor) - self.lprior[None]

    def loglik_probe(self, X, pi):
        """log psi_R (n, NS) from the probe factor."""
        return self.pe.loglik_probe(X, pi)

    def __getattr__(self, name):
        if name in ("pe", "gen", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.pe, name)


class ProbeOutcome:
    """Probe factor of stage 2: one outcome per probe.

    The outcome of a probe is the largest standardized probe statistic over its window (the contiguous frames with
    probe state pi > 0), and psi_R(s, z; pi) is its law under the mechanism c(s): a one-dimensional Gaussian mixture
    fitted on the probe records, with back-off to nominal flight for mechanisms with few probes. The filter applies
    psi_R once, at the frame that closes the window, and the information gain of the expected free energy draws the
    same single outcome."""

    def __init__(self, ncomp=2, min_win=8, var_floor=0.05, close=(60, 40), aux=False, last=False, slog=False):
        self.ncomp = ncomp; self.min_win = min_win; self.var_floor = var_floor
        self.close = {1: close[0], 2: close[1]}       # frames from the probe start to the outcome (probe + 1 s)
        # stage 3: the navigation outcome is the matched statistic of method.matched (aux), read at the frame
        # that closes the window (last), in the signed logarithm sign(z) log(1 + |z|) (slog)
        self.aux = aux; self.last = last; self.slog = slog

    def tf(self, z):
        """Outcome scale of the mixture: signed logarithm for the matched statistic."""
        return np.sign(z) * np.log1p(np.abs(z)) if self.slog else z

    def windows(self, Xp, S, PI, Z=None, ep=False):
        """(outcome, mechanism, pi, length) of every probe window of standardized probe channels Xp (N, K, 2); the
        outcome is the maximum over the first ``close`` frames of the window, or, for navigation probes with the
        matched statistic Z (N, K), its value at the closing frame."""
        out = []
        for i in range(Xp.shape[0]):
            pi = PI[i]; k = 0
            while k < len(pi):
                if pi[k] > 0:
                    p = pi[k]; e = k
                    while e < len(pi) and pi[e] == p:
                        e += 1
                    if e - k >= self.close[p]:
                        e2 = k + self.close[p]
                        c = np.bincount(STATE_CLS[S[i, k:e2]], minlength=NCLS).argmax()
                        if p == 1 and self.aux and Z is not None:
                            zz = Z[i, e2 - 1] if self.last else Z[i, k:e2].max()
                            out.append((self.tf(zz), c, p, e2 - k) + ((i,) if ep else ()))
                        else:
                            out.append((Xp[i, k:e2, p - 1].max(), c, p, e2 - k) + ((i,) if ep else ()))
                    k = e
                else:
                    k += 1
        return out

    def fit(self, Xp, S, PI, tie_vision=True, Z=None, ep_cls=None):
        """ep_cls (stage 4): class of every record; the nominal law then uses the windows of nominal records
        only, since the nominal frames that follow a threat (the release of a spoofer, the decay of drift) carry its
        residual."""
        from sim.core import VISION_CLASSES
        W = self.windows(Xp, S, PI, Z, ep=True); self.n = {}
        self.model = {}
        for p in (1, 2):
            z0 = np.array([w[0] for w in W if w[2] == p and w[1] == 0 and (ep_cls is None or ep_cls[w[4]] == 0)])
            for c in range(NCLS):
                z = z0 if c == 0 else np.array([w[0] for w in W if w[2] == p and w[1] == c]); self.n[(p, c)] = len(z)
                tied = tie_vision and ((p == 1 and c in VISION_CLASSES) or (p == 2 and c not in VISION_CLASSES))
                if (tied and c > 0) or len(z) < self.min_win:
                    z = z0
                if len(z) < 2:                       # no windows of this probe type: uninformative unit law
                    self.model[(p, c)] = (np.zeros(1), np.ones(1), np.zeros(1)); continue
                k = self.ncomp if len(z) >= 30 else 1
                gm = GaussianMixture(k, covariance_type="diag", reg_covar=self.var_floor, random_state=0).fit(z[:, None])
                self.model[(p, c)] = (gm.means_[:, 0], gm.covariances_[:, 0], np.log(gm.weights_))
        return self

    def set_spoof_law(self, rho, mu, var, lw, c=6, p=1, benign=4):
        """Stage 4: law of the navigation outcome under spoofing from the candidate set of the statistic.

        With probability 1 - rho the outcome of a spoofer is invisible and follows the law of its benign cause
        (drift, fitted on the probe records); with probability rho it follows the visible mixture (mu, var, lw) on the
        outcome scale, computed offline from the linear model of the closed loop with a uniform prior over the
        candidate types and delays (experiments.s44_glr_theory)."""
        m0, v0, l0 = self.model[(p, benign)]
        lw = np.asarray(lw, float) - logsumexp(lw)
        self.model[(p, c)] = (np.r_[m0, mu], np.r_[v0, var], np.r_[l0 - logsumexp(l0) + np.log(1 - rho), lw + np.log(rho)])
        self.spoof_rho = rho
        return self

    def loglik(self, z, p, raw=True):
        """log psi_R (n, NS) of outcomes z (n,) of probes of type p (raw values are mapped to the outcome scale)."""
        if raw and p == 1 and self.aux:
            z = self.tf(np.asarray(z, float))
        L = np.zeros((len(z), NCLS))
        for c in range(NCLS):
            mu, var, lw = self.model[(p, c)]
            d = z[:, None] - mu[None]
            L[:, c] = logsumexp(-0.5 * d * d / var[None] - 0.5 * np.log(2 * np.pi * var[None]) + lw[None], 1)
        return L[:, STATE_CLS]

    def sample(self, rng, states, p):
        """One outcome per state in ``states`` under probe type p."""
        out = np.zeros(len(states)); cls = STATE_CLS[states]
        for c in np.unique(cls):
            m = cls == c; mu, var, lw = self.model[(p, c)]
            comp = rng.choice(len(lw), size=m.sum(), p=np.exp(lw - logsumexp(lw)))
            out[m] = mu[comp] + np.sqrt(var[comp]) * rng.normal(size=m.sum())
        return out


def outcome_step(f, Xp, pi, track):
    """Outcome term (n, NS) of one frame for a filter with a ProbeOutcome ``f.outcome``.

    A window opens when the probe state becomes positive; the running maximum of its statistic is taken over
    ``f.outcome.close[p]`` frames, the outcome enters once at the last of them, and the window stays closed until the
    probe state returns to zero. ``track`` (running maximum z, type p, frame count n) is updated in place."""
    nE = len(pi); ll = np.zeros((nE, NS))
    if "n" not in track:
        track["n"] = np.zeros(nE, int)
    zmax, ptype, cnt = track["z"], track["p"], track["n"]
    p_now = np.asarray(pi)
    aux = getattr(f, "_aux", None) if getattr(f.outcome, "aux", False) else None
    last = getattr(f.outcome, "last", False)
    ended = (ptype != 0) & (p_now == 0)                     # probe state back to zero: ready for the next window
    zmax[ended] = -np.inf; ptype[ended] = 0; cnt[ended] = 0
    for p in (1, 2):
        new = (p_now == p) & (ptype == 0)
        ptype[new] = p
        m = (p_now == p) & (ptype == p) & (cnt >= 0)
        if m.any():
            val = aux if (p == 1 and aux is not None) else Xp[:, p - 1]
            zmax[m] = val[m] if (p == 1 and aux is not None and last) else np.maximum(zmax[m], val[m]); cnt[m] += 1
            fire = m & (cnt == f.outcome.close[p])
            if fire.any():
                ll[fire] = f.outcome.loglik(zmax[fire], p); cnt[fire] = -1       # closed until pi returns to zero
    return ll


def fit_transition(state_seqs, pseudo=0.25):
    """Markov prior A estimated from labelled state sequences with an additive pseudo-count."""
    C = np.full((NS, NS), pseudo)
    for seq in state_seqs:
        np.add.at(C, (seq[:-1], seq[1:]), 1.0)
    return C / C.sum(1, keepdims=True)


class Filter:
    """Belief update of Lemma 1: exact forward recursion with evidence temperature Te.

    q_k(s) is proportional to q_k^-(s) psi(s, e_k; pi_k)^(1/Te), where
    q_k^-(s) = sum_s' q_{k-1}(s') A_{s's} is the predicted belief. The negative
    log normaliser is the free energy at its minimum.
    """

    def __init__(self, em, A, std_main, std_probe, Te=3.0, q0=None):
        self.em = em; self.A = A; self.logA = np.log(A); self.Te = Te
        self.std_main = std_main; self.std_probe = std_probe
        self.q0 = q0 if q0 is not None else np.r_[0.9, np.full(NS - 1, 0.1 / (NS - 1))]

    def run(self, E, pi=None, use_probe=True, blocks=None, use_prior=True):
        """E (N,K,NCH) raw evidence -> posteriors (N,K,NS), surprise (N,K)."""
        N, K, _ = E.shape
        X = transform(E)
        Xm = self.std_main(X[..., MAIN]); Xp = self.std_probe(X[..., PROBE])
        if pi is None:
            pi = np.zeros((N, K), int)
        Q = np.zeros((N, K, NS)); F = np.zeros((N, K))
        lq = np.log(np.broadcast_to(self.q0, (N, NS)))
        self._track = dict(z=np.full(N, -np.inf), p=np.zeros(N, int))
        for k in range(K):
            ll = frame_loglik(self, Xm[:, k], Xp[:, k], pi[:, k], use_probe, blocks)
            lpred = logsumexp(lq[:, :, None] + self.logA[None], 1) if use_prior else np.log(np.full((N, NS), 1.0 / NS))
            lj = lpred + ll
            lz = logsumexp(lj, 1, keepdims=True)
            lq = lj - lz
            Q[:, k] = np.exp(lq); F[:, k] = -lz[:, 0]
        return Q, F

    # ---- online interface used inside the simulator ----
    def reset(self, N):
        """Start N parallel beliefs from the initial belief q0."""
        self.lq = np.log(np.broadcast_to(self.q0, (N, NS))).copy()
        self._track = dict(z=np.full(N, -np.inf), p=np.zeros(N, int))

    def step(self, e_k, pi_k):
        """One online update with the raw evidence e_k (N,26) and probe states pi_k (N,)."""
        X = transform(e_k[:, None])[:, 0]
        Xm = self.std_main(X[:, MAIN]); Xp = self.std_probe(X[:, PROBE])
        ll = frame_loglik(self, Xm, Xp, pi_k, True)
        lpred = logsumexp(self.lq[:, :, None] + self.logA[None], 1)
        lj = lpred + ll
        self.lq = lj - logsumexp(lj, 1, keepdims=True)
        return np.exp(self.lq)


def frame_parts(f, Xm, Xp, pi, use_probe=True, blocks=None):
    """Tempered log-likelihood of one frame split into the passive part (passive channels and the probe statistic
    without a probe) and the probe part (probe statistic under a probe), both (n, NS); their sum is frame_loglik."""
    pw = getattr(f, "probe_w", None); sh = getattr(f, "probe_shift", None)
    if sh is not None:
        Xm = Xm - sh[pi]
    llm = f.em.loglik_main(Xm, blocks) if blocks is not None else f.em.loglik_main(Xm)
    w = (1.0 / f.Te) if pw is None else pw
    llm = llm / f.Te
    if not use_probe:
        return llm, np.zeros_like(llm)
    if getattr(f, "outcome", None) is not None:       # stage 2: passive statistic per frame, one outcome per probe
        act = (np.asarray(pi) > 0)[:, None]
        llp0 = w * f.em.loglik_probe(Xp, np.zeros_like(pi))
        return llm + np.where(act, 0.0, llp0), outcome_step(f, Xp, pi, f._track)
    llp = w * f.em.loglik_probe(Xp, pi)
    act = (np.asarray(pi) > 0)[:, None]
    return llm + np.where(act, 0.0, llp), np.where(act, llp, 0.0)


def frame_loglik(f, Xm, Xp, pi, use_probe=True, blocks=None):
    """Tempered log-likelihood of one frame for every state (n, NS).

    With a ProbeOutcome ``f.outcome`` (stage 2), the passive part and the outcome of a closing probe window are added.

    Original filters divide the passive and the probe factor by the evidence temperature Te. Filters of stage 2
    carry ``probe_w``: the probe factor then enters with the weight probe_w (1/W for a statistic over a sliding window
    of W frames, so a probe counts as about (duration + W - 1) / W outcomes, as in the information gain), and
    ``probe_shift`` (3, n_main) removes the mean shift of the standardized passive channels under each probe state."""
    if getattr(f, "outcome", None) is not None:
        a, b = frame_parts(f, Xm, Xp, pi, use_probe, blocks)
        return a + b
    pw = getattr(f, "probe_w", None); sh = getattr(f, "probe_shift", None)
    if sh is not None:
        Xm = Xm - sh[pi]
    ll = f.em.loglik_main(Xm, blocks) if blocks is not None else f.em.loglik_main(Xm)
    if pw is None:
        if use_probe:
            ll = ll + f.em.loglik_probe(Xp, pi)
        return ll / f.Te
    ll = ll / f.Te
    if use_probe:
        ll = ll + pw * f.em.loglik_probe(Xp, pi)
    return ll


def entropy(q, axis=-1):
    """Shannon entropy in nats."""
    return -(q * np.log(q + 1e-12)).sum(axis)


W_NAV, W_VIEW = 28, 30          # windows of the navigation and viewpoint probe statistics (frames)


class EFEPolicy:
    """Selects probes by expected free energy at each idle frame.

    G(pi) = -IG(pi) + cost(pi), G(0) = 0. IG is the expected reduction of the
    posterior entropy from one probe outcome, estimated by Monte Carlo under the
    probe-conditioned emission. Probes are only offered when admissible (nav
    probe: no obstacle within the safety margin; view probe: a radar-confirmed
    obstacle 5-14 m ahead).
    """

    def __init__(self, filt, cost=(0.0, 0.25, 0.25), nav=dict(omega=6.25, amp=2.0, dur=5.0),
                 view=dict(omega=0.0, amp=1.5, dur=3.0), nmc=48, seed=0, mode="efe", outcome_te=1.0, level="mechanism",
                 outcomes="single", prune=0.0, cool=2.0, trigger=None):
        # trigger (stage 3): rule that replaces the expected free energy, (name, parameter) with name in
        # random (probability per admissible frame), periodic (frames between probe starts), entropy (threshold on
        # the mechanism entropy), alarm (threshold on the threat presence) and drift (passive belief on drift)
        self.trigger = trigger
        self.f = filt; self.cost = np.asarray(cost); self.nav = nav; self.view = view
        self.nmc = nmc; self.rng = np.random.default_rng(seed); self.mode = mode
        self.outcome_te = outcome_te; self.level = level; self.outcomes = outcomes; self.prune = prune; self.cool = cool
        self.log = []

    def expected_ig(self, q, pi):
        """q (n,NS) predicted beliefs -> expected information gain (n,), vectorised Monte Carlo.

        The outcome is the probe statistic after the probe; its likelihood is the
        probe factor of the generative model under probe state pi."""
        n = q.shape[0]; H0 = entropy(q); S = self.nmc
        qn = q / q.sum(1, keepdims=True)
        if self.prune > 0:                   # states below the mass prune do not enter the outcome model
            qn = np.where(qn >= self.prune, qn, 0.0); qn = qn / qn.sum(1, keepdims=True)
        u = self.rng.uniform(size=(n, S))
        ss = (u[..., None] > np.cumsum(qn, 1)[:, None, :]).sum(-1)
        ss = np.minimum(ss, NS - 1)
        pw = getattr(self.f, "probe_w", None)
        pw = (1.0 / self.f.Te) if pw is None else pw
        if getattr(self.f, "outcome", None) is not None:      # stage 2: the single outcome that the filter applies
            z = self.f.outcome.sample(self.rng, ss.ravel(), pi)
            ll = self.f.outcome.loglik(z, pi, raw=False).reshape(n, S, NS)
        elif self.outcomes == "single":        # original: one outcome with temperature outcome_te
            X = self.f.em.sample_probe_batch(self.rng, ss.ravel(), pi)
            ll = self.f.em.loglik_probe_all(X, pi).reshape(n, S, NS) / self.outcome_te
        else:                                # stage 2: the frames that the filter will weigh, as m independent draws
            frames = (self.nav["dur"] if pi == 1 else self.view["dur"]) / 0.1 + (W_NAV if pi == 1 else W_VIEW) - 1
            m = 3; wgt = pw * frames / m
            X = self.f.em.sample_probe_batch(self.rng, np.repeat(ss.ravel(), m), pi)
            ll = wgt * self.f.em.loglik_probe_all(X, pi).reshape(n, S, m, NS).sum(2)
        lpost = np.log(qn + 1e-12)[:, None, :] + ll
        post = np.exp(lpost - logsumexp(lpost, -1, keepdims=True))
        if self.level == "mechanism":
            return entropy(qn @ MECH) - entropy(post @ MECH).mean(1)
        return H0 - entropy(post).mean(1)

    def set_aux(self, z):
        """Matched probe statistic of the current frame (method.matched), passed by the simulator."""
        self.f._aux = np.asarray(z, float)

    def _nav_cmd(self, cmd, start):
        cmd["type"][start] = 1; cmd["omega"][start] = self.nav["omega"]; cmd["amp"][start] = self.nav["amp"]
        cmd["dur"][start] = self.nav["dur"]; cmd["wave"][start] = self.nav.get("wave", 0)
        cmd["hold"][start] = self.nav.get("hold", 0.1)
        return cmd

    def _view_cmd(self, cmd, start):
        cmd["type"][start] = 2; cmd["omega"][start] = 0.0; cmd["amp"][start] = self.view["amp"]
        cmd["dur"][start] = self.view["dur"]
        return cmd

    def _rule2(self, k, q, Hq, adm_nav, adm_view, cmd):
        """Trigger rules of stage 4 with both probes (two confusable pairs).

        ("pairs", None): navigation probe while the passive belief names drift, viewpoint probe while it names low
        visibility (the rule that names both pairs and their probes). ("drift", None): navigation probe while it names
        drift. Other rules (random, periodic, entropy, alarm) decide when to probe as in :meth:`_rule` and draw the
        probe at random among the admissible ones."""
        name, par = self.trigger[:2]
        qM = np.exp(self.f.lqM) if hasattr(self.f, "lqM") else q
        mech = np.argmax(qM @ MECH, 1)
        if name in ("pairs", "drift"):
            nav = adm_nav & (mech == 4)
            view = adm_view & (mech == 5) if name == "pairs" else np.zeros_like(nav)
        else:
            if name == "random":
                go = self.rng.uniform(size=len(q)) < par
            elif name == "periodic":
                go = (k - self.last_start) >= par
            elif name == "entropy":
                go = Hq > par
            elif name == "alarm":
                go = (1.0 - q[:, 0]) > par
            else:
                raise ValueError(name)
            pick_nav = self.rng.uniform(size=len(q)) < 0.5
            nav = go & adm_nav & (pick_nav | ~adm_view)
            view = go & adm_view & ~nav & (~pick_nav | ~adm_nav)
        self.last_start = np.where(nav | view, k, self.last_start)
        return self._view_cmd(self._nav_cmd(cmd, nav), view)

    def _rule(self, k, q, Hq, adm_nav, cmd):
        """Probe starts of a trigger rule (navigation probes only)."""
        name, par = self.trigger[:2]
        if name == "random":
            go = self.rng.uniform(size=len(q)) < par
        elif name == "periodic":
            go = (k - self.last_start) >= par
        elif name == "entropy":
            go = Hq > par
        elif name == "alarm":
            go = (1.0 - q[:, 0]) > par
        elif name == "drift":
            qM = np.exp(self.f.lqM) if hasattr(self.f, "lqM") else q
            go = np.argmax(qM @ MECH, 1) == 4
        else:
            raise ValueError(name)
        start = adm_nav & go
        self.last_start = np.where(start, k, self.last_start)
        return self._nav_cmd(cmd, start)

    def __call__(self, k, e_k, pr_k, idle):
        """Online policy, called by the simulator at every frame (Algorithm S2).

        Updates the belief with the evidence e_k, then, for the episodes that are
        idle and admissible and whose belief is in doubt, compares no probe
        (G = 0) with the navigation and viewpoint probes and returns the commands.
        """
        N = e_k.shape[0]
        pi_k = self.cur_pi(pr_k)
        q = self.f.step(e_k, pi_k)
        self.Q.append(q)
        if hasattr(self.f, "lqM"):
            self.QM.append(np.exp(self.f.lqM).astype(np.float16))
        if hasattr(self.f, "lqD"):
            self.QD.append(np.exp(self.f.lqD).astype(np.float16))
        cmd = dict(type=np.zeros(N, int), omega=np.zeros(N), amp=np.zeros(N), dur=np.zeros(N),
                   wave=np.zeros(N, int), hold=np.full(N, 0.1), cool=np.full(N, self.cool))
        if self.mode == "passive":
            return cmd
        # admissibility: a navigation probe needs 8 m of clearance, a viewpoint probe a
        # radar-confirmed obstacle 5-14 m ahead
        rmin = np.exp(e_k[:, 22])
        adm_nav = idle & (rmin > 8.0)
        adm_view = idle & (rmin > 5.0) & (rmin < 14.0)
        qp = q @ self.f.A                                   # predicted belief q_{k+1}^-
        Hq = entropy(qp @ MECH) if self.level == "mechanism" else entropy(qp)
        self.Hgate.append(Hq); self.idle.append(np.asarray(idle).copy()); self.dec.append(cmd["type"])
        if self.trigger is not None:
            if len(self.trigger) > 2 and self.trigger[2] == "both":
                return self._rule2(k, q, Hq, adm_nav, adm_view, cmd)
            return self._rule(k, q, Hq, adm_nav, cmd)
        # Theorem 3(i): IG <= H, so no probe can have negative EFE unless H exceeds the cost
        cand = np.where((adm_nav | adm_view) & (Hq > self.cost[1:].min()))[0]
        if len(cand) == 0:
            return cmd
        G = np.zeros((len(cand), 3))
        G[:, 1] = np.where(adm_nav[cand], -self.expected_ig(qp[cand], 1) + self.cost[1], np.inf)
        G[:, 2] = np.where(adm_view[cand], -self.expected_ig(qp[cand], 2) + self.cost[2], np.inf)
        best = G.argmin(1)
        for j, i in enumerate(cand):
            b = best[j]
            if b == 1:
                cmd["type"][i] = 1; cmd["omega"][i] = self.nav["omega"]; cmd["amp"][i] = self.nav["amp"]; cmd["dur"][i] = self.nav["dur"]
                cmd["wave"][i] = self.nav.get("wave", 0); cmd["hold"][i] = self.nav.get("hold", 0.1)
            elif b == 2:
                cmd["type"][i] = 2; cmd["omega"][i] = 0.0; cmd["amp"][i] = self.view["amp"]; cmd["dur"][i] = self.view["dur"]
        self.log.append((k, cand, G, best))
        return cmd

    def reset(self, N):
        """Reset the beliefs and logs for a new batch of N episodes."""
        self.f.reset(N); self.Q = []; self.QM = []; self.QD = []; self.hist = np.zeros((N, 0), int); self.log = []
        self.last_start = np.full(N, -10 ** 6); self.f._aux = np.zeros(N)
        self.Hgate = []; self.idle = []; self.dec = []     # gate entropy, idle flag and decision of every frame

    def cur_pi(self, pr_k):
        """Probe state of the current frame from the recent probe history."""
        self.hist = np.concatenate([self.hist, pr_k[:, None]], 1)[:, -max(30, NAV_PI_WIN):]
        a = self.hist[:, -NAV_PI_WIN:]; b = self.hist[:, -30:]
        return np.where((a == 1).any(1), 1, np.where((b == 2).any(1), 2, 0))
