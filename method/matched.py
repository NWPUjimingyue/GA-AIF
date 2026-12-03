"""Probe outcome: the log-likelihood ratios Lambda_theta of Eq. (6) for every candidate spoofer theta and their maximum,
the generalized likelihood ratio o of Eq. (5) (attribute ``glr``), over candidate delays from 0.02 s to 0.5 s.

Under a spoofer of type and delay theta, the innovations y of the navigation filter over the window of a probe are
y = S * delta_theta + eta, where delta_theta is the residual that the spoofer leaves (known to the defender up to theta,
since the defender knows its own probe commands and its inertial record), S is the innovation sensitivity of the
filter and eta the innovation noise. Without a spoofer, y = eta. The statistic of one probe is

    z = log (1/C) sum_theta exp( sum_k  m~_k^T Sig^-1 y~_k  -  1/2 m~_k^T Sig^-1 m~_k ),     m = S * delta_theta,

the log Bayes factor with a uniform prior over C candidate delays (returned by ``step``; the outcome of the paper is
the maximum o = max_theta Lambda_theta, kept in ``glr``) of the compensating and the anticipating spoofer,
where ~ denotes causal whitening by a vector autoregression of the innovation noise fitted on nominal flights, and the
sums run over the W frames of the probe window. Each term is the log-likelihood ratio Lambda_theta of Eq. (6).

Innovations and templates are standardized by the innovation standard deviations of the filter, so that changes of
the GNSS noise with the carrier-to-noise ratio do not enter the statistic.
"""
import numpy as np

DT, T = 0.01, 0.1
QA, QB = 0.15 ** 2, 0.002 ** 2
COMP_STEPS = tuple(range(10, 51, 5))            # candidate delays of a compensating spoofer (physics steps, 0.1 to 0.5 s)
ANT_STEPS = tuple(range(5, 51, 5))              # candidate delays of an anticipating spoofer (0.05 to 0.5 s)
COMP_STEPS3 = (2,) + tuple(range(5, 51, 5))     # stage 4: candidate delays 0.02 to 0.5 s for both spoofers
ANT_STEPS3 = (2,) + tuple(range(5, 51, 5))
W_MF = 60                                       # frames of a probe window (5 s probe and 1 s tail)
P_VAR = 6                                       # order of the whitening autoregression


def steady_gains(sig_p=0.3, sig_v=0.08, iters=400):
    """Steady state of the navigation filter of the simulator (one axis, state [position, velocity, accelerometer
    bias]) with the sequential GNSS position and velocity updates at the frame rate: F, Kp, Kv (3,)."""
    F = np.array([[1, T, -0.5 * T * T], [0, 1, -T], [0, 0, 1]])
    Q = np.array([[T ** 3 / 3 * QA, T ** 2 / 2 * QA, 0], [T ** 2 / 2 * QA, T * QA, 0], [0, 0, T * QB]])
    P = np.diag([1.0, 0.25, 0.04])
    for _ in range(iters):
        P = F @ P @ F.T + Q
        Kp = P[:, 0] / (P[0, 0] + sig_p ** 2); P = P - np.outer(Kp, P[0])
        Kv = P[:, 1] / (P[1, 1] + sig_v ** 2); P = P - np.outer(Kv, P[1])
    return F, Kp, Kv


def fit_var(Y, p=P_VAR, ridge=1e-6):
    """Vector autoregression y_k = sum_j A_j y_{k-j} + e_k of standardized innovations Y (n, K, 2), fitted by least
    squares on all windows of n records: coefficients A (p, 2, 2) and the residual covariance (2, 2)."""
    X, Z = [], []
    for y in Y:
        K = len(y)
        if K <= p:
            continue
        Z.append(y[p:])
        X.append(np.concatenate([y[p - j:K - j] for j in range(1, p + 1)], 1))
    X = np.concatenate(X); Z = np.concatenate(Z)
    B = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ Z)        # (2p, 2)
    A = np.stack([B[2 * j:2 * j + 2].T for j in range(p)])
    R = Z - X @ B
    return A, np.cov(R.T)


class MatchedStat:
    """Online matched probe statistic for N vehicles and both horizontal axes."""

    def __init__(self, N, A, Sig, W=W_MF, sig=(0.3, 0.08), C=None):
        self.N = N; self.A = np.asarray(A); self.p = len(A); self.W = W
        self.Si = np.linalg.inv(Sig)
        self.F, self.Kp, self.Kv = steady_gains(*sig)
        self.C = len(COMP_STEPS) + len(ANT_STEPS) if C is None else C
        self.glr = np.zeros(N); self.arg = np.zeros(N, int)
        self.e = np.zeros((self.C, N, 2, 3))                     # template filter deviations per candidate and axis
        self.yh = np.zeros((N, 2, self.p, 2))                    # last p standardized innovations (newest first)
        self.mh = np.zeros((self.C, N, 2, self.p, 2))            # last p standardized templates
        self.L = np.zeros((self.C, N, W))                        # per-frame log-likelihood ratio terms (ring)
        self.j = 0

    def _whiten(self, x, hist):
        """Causal whitening x_k - sum_j A_j x_{k-j}; x (..., 2), hist (..., p, 2) newest first."""
        return x - np.einsum("jab,...jb->...a", self.A, hist)

    def step(self, nu, nuv, sp, sv, delta, valid):
        """One frame: innovations nu, nuv (N, 2) of position and velocity, their standard deviations sp, sv (N, 2),
        residual templates delta (C, N, 2 axes, 2) of position and velocity, valid (N,) frames with a GNSS update.
        Returns the statistic z (N,) over the last W frames."""
        F, Kp, Kv = self.F, self.Kp, self.Kv
        e = self.e
        # innovation response of the filter to the templates (sequential position and velocity update)
        mp = delta[..., 0] - e[..., 0]
        e = e + mp[..., None] * Kp
        mv = delta[..., 1] - e[..., 1]
        e = e + mv[..., None] * Kv
        self.e = np.einsum("ij,cnaj->cnai", F, e)
        v = valid.astype(float)[:, None]
        y = np.stack([nu * v / sp, nuv * v / sv], -1)                                   # (N, 2, 2)
        m = np.stack([mp * v / sp, mv * v / sv], -1)                                    # (C, N, 2, 2)
        yw = self._whiten(y, self.yh); mw = self._whiten(m, self.mh)
        self.yh = np.concatenate([y[:, :, None], self.yh[:, :, :-1]], 2)
        self.mh = np.concatenate([m[:, :, :, None], self.mh[:, :, :, :-1]], 3)
        siy = np.einsum("ab,nxb->nxa", self.Si, yw)
        l = np.einsum("cnxa,nxa->cn", mw, siy) - 0.5 * np.einsum("cnxa,ab,cnxb->cn", mw, self.Si, mw)
        self.L[:, :, self.j] = l; self.j = (self.j + 1) % self.W
        S = self.L.sum(2)
        mx = S.max(0)
        self.glr = mx; self.arg = S.argmax(0)          # generalized likelihood ratio and its candidate
        return mx + np.log(np.exp(S - mx).mean(0))
