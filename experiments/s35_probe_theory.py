"""Step 35: probe-induced separation of Lemma 3 and Theorem 1 and attribution error of Theorem 2 for the lateral loop of the
simulator (stage 2; Fig. 4(a) and (b), Sec. S5-C).

Linear model of one horizontal axis at the frame rate (T = 0.1 s):
    closed-loop probe response  Gamma: PD guidance (kp, kd) and second-order attitude loop (omega_n, zeta), 100 Hz,
    navigation filter            steady-state Kalman filter of the simulator (position, velocity, accelerometer bias)
                                 with GNSS position and velocity updates,
    innovation noise             white GNSS position and velocity noise, Gauss-Markov GNSS error with a 20 s time
                                 constant that the filter does not model, accelerometer noise of the filter model.
The spoofer residual d (position and velocity) passes through the innovation sensitivity S(z) of the filter. The
separation D_B = m^T Sigma_N^{-1} m / 8 uses the exact covariance Sigma_N of the stacked innovations over the N frames
of the record; the closed form of Lemma 3 (sine, Eq. (23)) evaluates |S c|^2 / S_eta at the probe frequency.

Three spoofers: the compensating spoofer (mode extrap), the anticipating spoofer of Theorem 1 (mode predict) and the
cancelling spoofer of Theorem 1 (mode opt), which adds to the anticipating report a correction built from the probe
samples known by t_k - tau and removes, frame by frame, every part of the causally whitened innovation that these
samples determine (Eq. (26)). Its separation D_tau of Eq. (27) is the smallest expected separation of any spoofer with
delay tau against a random probe (Theorem 1(ii)).

Outputs: results/rev/theory.pkl; part design: rev/design.pkl; part offset: rev/offset.pkl; part error: rev/error.pkl      Runtime: minutes
"""
import numpy as np
from scipy.linalg import solve_discrete_are

import config
from experiments.common import save_pickle

DT, T = 0.01, 0.1
WN, ZT, KP, KD = 6.0, 10.0 / 12.0, 1.0, 1.6
SIG_P, SIG_V, A_GM, S_GM = 0.3, 0.08, 0.995, 0.03
QA, QB = 0.15 ** 2, 0.002 ** 2
AMP, OMEGA, DUR, HOLD = 2.0, 6.25, 5.0, 0.1
TAIL = 3.0                                    # frames after the probe kept in the record (s)


def response(w):
    """Displacement and velocity (n, 2) of the closed-loop probe model from rest for the command w (n,) at 100 Hz."""
    dp = dv = a = ad = 0.0; out = np.zeros((len(w), 2))
    for i, x in enumerate(w):
        u = x - KP * dp - KD * dv
        add = WN ** 2 * (u - a) - 2 * ZT * WN * ad
        ad += add * DT; a += ad * DT; dv += a * DT; dp += dv * DT
        out[i] = dp, dv
    return out


def impulse(n):
    """Responses (n, 2) to a unit command step of one physics step (columns: displacement, velocity) and acceleration."""
    e = np.zeros(n); e[0] = 1.0
    dp = dv = a = ad = 0.0; out = np.zeros((n, 3))
    for i, x in enumerate(e):
        u = x - KP * dp - KD * dv
        add = WN ** 2 * (u - a) - 2 * ZT * WN * ad
        ad += add * DT; a += ad * DT; dv += a * DT; dp += dv * DT
        out[i] = dp, dv, a
    return out


def filter_model():
    """Steady-state predictor of the navigation filter: F, H, K (joint position and velocity update)."""
    F = np.array([[1, T, -0.5 * T * T], [0, 1, -T], [0, 0, 1]])
    Q = np.array([[T ** 3 / 3 * QA, T ** 2 / 2 * QA, 0], [T ** 2 / 2 * QA, T * QA, 0], [0, 0, T * QB]])
    H = np.array([[1.0, 0, 0], [0, 1.0, 0]]); R = np.diag([SIG_P ** 2, SIG_V ** 2])
    P = solve_discrete_are(F.T, H.T, Q, R)           # a priori covariance
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    return F, H, K, Q


def innovation_response(d, F, H, K):
    """Innovations (N, 2) of the filter error dynamics driven by the measurement disturbance d (N, 2), from zero:
    nu_k = d_k - H e_k,  e_{k+1} = F (I - K H) e_k + F K d_k."""
    e = np.zeros(3); out = np.zeros_like(d); Acl = F @ (np.eye(3) - K @ H); B = F @ K
    for k in range(len(d)):
        out[k] = d[k] - H @ e
        e = Acl @ e + B @ d[k]
    return out


def noise_cov(N, F, H, K, Q):
    """Exact stationary covariance (2N, 2N) of the stacked innovation noise over N frames.

    Augmented state z = [filter error e (3), Gauss-Markov error g (1)]:
        e+ = F (I - K H) e + F K (g h + n) + process,   nu = -H e + g h + n,   h = (1, 0),
    with white measurement noise n ~ N(0, R) and the filter's process noise Q."""
    R = np.diag([SIG_P ** 2, SIG_V ** 2]); h = np.array([1.0, 0.0])
    I = np.eye(3); Acl = F @ (I - K @ H)
    A = np.zeros((4, 4)); A[:3, :3] = Acl; A[:3, 3] = F @ K @ h; A[3, 3] = A_GM
    Bn = np.zeros((4, 2)); Bn[:3] = F @ K                          # measurement noise into the state
    C = np.zeros((2, 4)); C[:, :3] = -H; C[:, 3] = h
    Qz = np.zeros((4, 4)); Qz[:3, :3] = Q; Qz[3, 3] = S_GM ** 2
    # stationary state covariance P = A P A' + Bn R Bn' + Qz  (noise n enters both state and output at the same time)
    from scipy.linalg import solve_discrete_lyapunov
    P = solve_discrete_lyapunov(A, Bn @ R @ Bn.T + Qz)
    Sig = np.zeros((2 * N, 2 * N))
    Ak = np.eye(4)
    for lag in range(N):
        if lag == 0:
            blk = C @ P @ C.T + R
        else:
            blk = C @ Ak @ (A @ P @ C.T + Bn @ R)                  # E[nu_{k+lag} nu_k^T]
            Ak = Ak @ A
        for k in range(N - lag):
            Sig[2 * (k + lag):2 * (k + lag) + 2, 2 * k:2 * k + 2] = blk
            if lag:
                Sig[2 * k:2 * k + 2, 2 * (k + lag):2 * (k + lag) + 2] = blk.T
    return Sig


def eta_psd(theta, F, H, K, Q):
    """Spectral density matrix (2, 2) of the innovation noise at normalized frequency theta (Whittle form)."""
    R = np.diag([SIG_P ** 2, SIG_V ** 2]); h = np.array([1.0, 0.0])
    I = np.eye(3); Acl = F @ (I - K @ H)
    A = np.zeros((4, 4)); A[:3, :3] = Acl; A[:3, 3] = F @ K @ h; A[3, 3] = A_GM
    Bn = np.zeros((4, 2)); Bn[:3] = F @ K
    C = np.zeros((2, 4)); C[:, :3] = -H; C[:, 3] = h
    z = np.exp(1j * theta); G = C @ np.linalg.inv(z * np.eye(4) - A)
    Tn = G @ Bn + np.eye(2)                                      # white measurement noise
    Tw = G                                                       # process and Gauss-Markov noise
    Qz = np.zeros((4, 4)); Qz[:3, :3] = Q; Qz[3, 3] = S_GM ** 2
    return Tn @ R @ Tn.conj().T + Tw @ Qz @ Tw.conj().T


def sensitivity(theta, F, H, K):
    z = np.exp(1j * theta)
    return np.eye(2) - H @ np.linalg.inv(z * np.eye(3) - F @ (np.eye(3) - K @ H)) @ F @ K


def gamma_freq(omega):
    s = 1j * omega
    return WN ** 2 / ((s * s + 2 * ZT * WN * s + WN ** 2) * s * s + WN ** 2 * (KD * s + KP))


def closed_form(omega, tau, F, H, K, Q):
    """Phi(omega) of Eq. (24): separation per unit probe energy of a long sine (frame samples)."""
    x = omega * tau
    chi_p = 1 - np.exp(-1j * x) * (1 + 1j * x - x * x / 2); chi_v = 1 - np.exp(-1j * x) * (1 + 1j * x)
    g = gamma_freq(omega); c = g * np.array([chi_p, 1j * omega * chi_v])
    th = omega * T
    m = sensitivity(th, F, H, K) @ c
    return float(np.real(m.conj() @ np.linalg.solve(eta_psd(th, F, H, K, Q), m)))


def residual(w, info, tau, mode):
    """Spoofer residual (n, 2) at 100 Hz: extrapolation error of the delayed track (extrap) or the response to the
    commands unknown at t - tau (predict); info (n,) is the information time of each command sample."""
    n = len(w); d = int(round(tau / DT)); X = response(w)
    if mode == "extrap":
        imp = impulse(n)
        acc = np.convolve(w, imp[:, 2])[:n]
        Xd = np.vstack([np.zeros((d, 2)), X[:n - d]]); Ad = np.r_[np.zeros(d), acc[:n - d]]
        rp = Xd[:, 0] + tau * Xd[:, 1] + 0.5 * tau ** 2 * Ad - X[:, 0]
        rv = Xd[:, 1] + tau * Ad - X[:, 1]
        return np.stack([rp, rv], 1)
    imp = impulse(n)[:, :2]; r = np.zeros((n, 2))
    t = np.arange(n) * DT
    for i in range(n):                                            # response to the commands unknown at t_i - tau
        j = np.where(info[:i + 1] > t[i] - tau + 1e-9)[0]
        if len(j):
            r[i] = (w[j][:, None] * imp[i - j]).sum(0)
    return r


def probe(kind, rng, n):
    t = np.arange(n) * DT
    if kind == "sine":
        return AMP * np.sin(OMEGA * t), np.zeros(n)
    hs = int(round(HOLD / DT)); v = rng.normal(size=n // hs + 1) * AMP / np.sqrt(2)
    return np.repeat(v, hs)[:n], np.repeat(np.arange(len(v)) * HOLD, hs)[:n]


def separation(w, info, tau, mode, mats, Sig_inv, Nf):
    F, H, K, Q = mats
    n_tot = Nf * 10
    wf = np.r_[w, np.zeros(n_tot - len(w))]; inf = np.r_[info, np.full(n_tot - len(info), -99.0)]
    r = residual(wf, inf, tau, mode)[9::10][:Nf]                   # frame samples
    m = innovation_response(r, F, H, K).ravel()
    return m @ Sig_inv @ m / 8.0


def optimal_columns(w, info, tau, mats, chol, Nf):
    """Whitened innovation response of the delay-optimal (cancelling) spoofer, one column per information time.
    chol is the lower Cholesky factor of the innovation covariance. The spoofer cancels, frame by frame, every part of
    the whitened innovation that depends on samples it already knows (information time <= t_k - tau). Column g holds
    the whitened response of the samples with information time g under the anticipating spoofer; the keep mask marks
    the frames at which these samples are still unknown, the only frames where the column survives.
    Returns X (Nf, 2, G), keep (Nf, G)."""
    from scipy.linalg import solve_triangular
    F, H, K, Q = mats
    n_tot = Nf * 10
    wf = np.r_[w, np.zeros(n_tot - len(w))]; inf = np.r_[info, np.full(n_tot - len(info), -99.0)]
    tf = (np.arange(Nf) * 10 + 9) * DT
    gs = np.unique(inf[(wf != 0) & (inf > -50)])
    X = np.zeros((Nf, 2, len(gs))); keep = np.zeros((Nf, len(gs)), bool)
    for c, g in enumerate(gs):
        wg = np.where(inf == g, wf, 0.0)
        r = residual(wg, inf, tau, "predict")[9::10][:Nf]
        m = innovation_response(r, F, H, K).ravel()
        X[:, :, c] = solve_triangular(chol, m, lower=True).reshape(Nf, 2)
        keep[:, c] = g > tf - tau + 1e-9
    return X, keep


def optimal_mean(w, info, tau, mats, chol, Nf):
    """Mean innovation (stacked, 2 Nf) under the delay-optimal spoofer: chol times the surviving whitened response."""
    X, keep = optimal_columns(w, info, tau, mats, chol, Nf)
    return chol @ np.einsum("kic,kc->ki", X, keep).ravel()


def single_hold_gain(tau, hold=HOLD, Tw=DUR):
    """Whitened energy gamma of one interior hold against the delay-optimal spoofer (Theorem 2(ii)) and the rate
    log(1 + sigma_w^2 gamma / 4) / (2 m T_h), m = ceil(tau / T_h), of the bound on the mean attribution error."""
    mats = filter_model(); F, H, K, Q = mats
    n = int(round(Tw / DT)); Nf = int(round((Tw + TAIL) / T)); hs = int(round(hold / DT)); nh = int(np.ceil(n / hs))
    chol = np.linalg.cholesky(noise_cov(Nf, F, H, K, Q))
    info = np.repeat(np.arange(nh) * hold, hs)[:n]
    X, keep = optimal_columns(np.ones(n), info, tau, mats, chol, Nf)
    g = float(((X[:, :, nh // 2] * keep[:, None, nh // 2]) ** 2).sum())
    m = int(np.ceil(tau / hold - 1e-9))
    return g, np.log1p(AMP ** 2 / 2 * g / 4) / (2 * m * hold)


def optimal_separation(w, info, tau, mats, chol, Nf):
    """D_B of the delay-optimal spoofer for one probe (Theorem 1): half-sum of the surviving whitened innovation."""
    X, keep = optimal_columns(w, info, tau, mats, chol, Nf)
    Y = np.einsum("kic,kc->ki", X, keep)
    return float((Y ** 2).sum() / 8.0)


def main(taus=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5), R=20):
    mats = filter_model(); F, H, K, Q = mats
    n = int(DUR / DT); Nf = int((DUR + TAIL) / T)
    Sig = noise_cov(Nf, F, H, K, Q); Sig_inv = np.linalg.inv(Sig)
    out = dict(taus=np.array(taus), K=K)
    chol = np.linalg.cholesky(Sig)
    rng = np.random.default_rng(0)
    wS, iS = probe("sine", rng, n)
    for mode in ("extrap", "predict"):
        out[(mode, "sine")] = np.array([separation(wS, iS, tau, mode, mats, Sig_inv, Nf) for tau in taus])
        vals = []
        for tau in taus:
            rng = np.random.default_rng(1)
            vals.append([separation(*probe("random", rng, n), tau, mode, mats, Sig_inv, Nf) for _ in range(R)])
        out[(mode, "random")] = np.array(vals)
        print(mode, "sine", np.round(out[(mode, "sine")], 3), "random", np.round(out[(mode, "random")].mean(1), 3), flush=True)
    out[("opt", "sine")] = np.array([optimal_separation(wS, iS, tau, mats, chol, Nf) for tau in taus])
    vals = []
    for tau in taus:
        rng = np.random.default_rng(1)
        vals.append([optimal_separation(*probe("random", rng, n), tau, mats, chol, Nf) for _ in range(R)])
    out[("opt", "random")] = np.array(vals)
    print("opt", "sine", np.round(out[("opt", "sine")], 3), "random", np.round(out[("opt", "random")].mean(1), 3), flush=True)
    # closed form of Lemma 3 for the sine against the exact finite record
    Ew = (wS[9::10] ** 2).sum()
    out["closed"] = np.array([Ew / 8 * closed_form(OMEGA, tau, F, H, K, Q) for tau in taus])
    om = np.linspace(0.5, 30, 120); out["omega"] = om
    out["Phi"] = {tau: np.array([closed_form(o, tau, F, H, K, Q) for o in om]) for tau in (0.1, 0.3, 0.5)}
    print("closed form", np.round(out["closed"], 3), flush=True)
    save_pickle(out, "rev/theory.pkl")


def design(taus=(0.1, 0.2, 0.3, 0.4, 0.5), R=10):
    """Expected separation of candidate probes of equal energy against both spoofers (max-min design)."""
    mats = filter_model(); F, H, K, Q = mats
    n = int(DUR / DT); Nf = int((DUR + TAIL) / T)
    Sig = noise_cov(Nf, F, H, K, Q); Sig_inv = np.linalg.inv(Sig); chol = np.linalg.cholesky(Sig)
    t = np.arange(n) * DT

    def make(kind, h, rng):
        hs = int(round(h / DT)); nb = n // hs + 1; info = np.repeat(np.arange(nb) * h, hs)[:n]
        if kind == "sine":
            return AMP * np.sin(OMEGA * t), np.zeros(n)
        if kind == "random":
            return np.repeat(rng.normal(size=nb) * AMP / np.sqrt(2), hs)[:n], info
        x = np.repeat(rng.normal(size=nb) * np.sqrt(0.5), hs)[:n]; y = np.repeat(rng.normal(size=nb) * np.sqrt(0.5), hs)[:n]
        return AMP * (x * np.cos(OMEGA * t) + y * np.sin(OMEGA * t)), info

    out = {}
    for kind, h in (("sine", 0.1), ("random", 0.1), ("random", 0.2), ("random", 0.3), ("narrow", 0.2), ("narrow", 0.4)):
        for mode in ("extrap", "predict", "opt"):
            vals = []
            for tau in taus:
                rng = np.random.default_rng(5)
                reps = 1 if kind == "sine" else R
                if mode == "opt":
                    vals.append(np.mean([optimal_separation(*make(kind, h, rng), tau, mats, chol, Nf) for _ in range(reps)]))
                else:
                    vals.append(np.mean([separation(*make(kind, h, rng), tau, mode, mats, Sig_inv, Nf) for _ in range(reps)]))
            out[(kind, h, mode)] = np.array(vals)
        print(kind, h, {m: np.round(out[(kind, h, m)], 2) for m in ("extrap", "predict", "opt")}, flush=True)
    out["taus"] = np.array(taus)
    # hold rule of Theorem 2(ii): rate of the bound for each hold length and delay
    holds = (0.1, 0.2, 0.3, 0.5)
    out["rate"] = {h: np.array([single_hold_gain(tau, h)[1] for tau in taus]) for h in holds}
    print("rate of the bound (nats/s)", {h: np.round(v, 3) for h, v in out["rate"].items()}, flush=True)
    save_pickle(out, "rev/design.pkl")


def offset(taus=(0.02, 0.04, 0.06, 0.08, 0.1, 0.2), starts=(0.0, 0.05, 0.08), R=20):
    """Separation of the random probe against the anticipating spoofer when its holds start at an offset from the
    frames (Section S1-E, remark on Theorem 1(ii)). The frames lie at 0.09 + 0.1 k s; a start of 0 puts every hold
    0.09 s before the next frame (the holds of GA-AIF), a start of 0.05 s puts it 0.04 s before the next frame."""
    mats = filter_model(); F, H, K, Q = mats
    n = int(DUR / DT); Nf = int((DUR + TAIL) / T)
    Sig = noise_cov(Nf, F, H, K, Q); Sig_inv = np.linalg.inv(Sig); chol = np.linalg.cholesky(Sig)
    t = np.arange(n) * DT

    def make(rng, start):
        idx = np.floor((t - start) / HOLD + 1e-9).astype(int) + 1            # hold index, 0 before the first start
        v = rng.normal(size=idx.max() + 1) * AMP / np.sqrt(2)
        return v[idx], np.where(idx == 0, 0.0, start + (idx - 1) * HOLD)

    out = dict(taus=np.array(taus), starts=np.array(starts))
    for st in starts:
        vals = []
        for tau in taus:
            rng = np.random.default_rng(1)
            vals.append(np.mean([separation(*make(rng, st), tau, "predict", mats, Sig_inv, Nf) for _ in range(R)]))
        out[st] = np.array(vals)
        vals = []
        for tau in taus:
            rng = np.random.default_rng(1)
            vals.append(np.mean([optimal_separation(*make(rng, st), tau, mats, chol, Nf) for _ in range(R)]))
        out[("opt", st)] = np.array(vals)
        print("hold start", st, "anticipating", np.round(out[st], 4), "delay-optimal", np.round(out[("opt", st)], 4), flush=True)
    save_pickle(out, "rev/offset.pkl")


def error(taus=(0.1, 0.2, 0.3, 0.5), durs=(0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0), R=200):
    """Attribution error of a probe against the anticipating and the cancelling spoofer in calm air with equal prior
    masses (Theorem 2; rev/error.pkl). The minimum error given the probe is Q(sqrt(2 D_B)). For the sine, the bounds
    of part (i) follow from D_B. For the random probe, the matrix M of part (ii) is built from the response to every
    hold, its bound is det(I + sigma_w^2 M / 4)^(-1/2) / 2 (Eq. (30)), the bound of Eq. (31) uses the holds whose
    starts lie at least tau apart, and the mean error is estimated over R draws. Keys with the suffix _opt refer to
    the cancelling spoofer."""
    from scipy.stats import norm
    mats = filter_model(); F, H, K, Q = mats
    hs = int(round(HOLD / DT)); sig2 = AMP ** 2 / 2
    out = dict(taus=np.array(taus), durs=np.array(durs))
    for tau in taus:
        rows = []
        for Tw in durs:
            n = int(round(Tw / DT)); Nf = int(round((Tw + TAIL) / T)); n_tot = Nf * 10
            Sig_inv = np.linalg.inv(noise_cov(Nf, F, H, K, Q))
            wS, iS = probe("sine", None, n)
            D = separation(wS, iS, tau, "predict", mats, Sig_inv, Nf)
            nh = int(np.ceil(n / hs)); info = np.r_[np.repeat(np.arange(nh) * HOLD, hs)[:n], np.full(n_tot - n, -99.0)]
            C = []
            for j in range(nh):                                       # innovation response to hold j
                w = np.zeros(n_tot); w[j * hs:min((j + 1) * hs, n)] = 1.0
                r = residual(w, info, tau, "predict")[9::10][:Nf]
                C.append(innovation_response(r, F, H, K).ravel())
            C = np.array(C).T
            M = C.T @ Sig_inv @ C
            ev = np.clip(np.linalg.eigvalsh(M), 0.0, None)
            bound = 0.5 * np.exp(-0.5 * np.log1p(sig2 * ev / 4).sum())
            rng = np.random.default_rng(3)
            U = rng.normal(size=(R, nh)) * np.sqrt(sig2)
            Dr = np.einsum("ri,ij,rj->r", U, M, U) / 8.0
            # delay-optimal spoofer: surviving whitened columns, matrix M_tau, product bound of Theorem 2(ii)
            chol = np.linalg.cholesky(np.linalg.inv(Sig_inv))
            Xs, ks = optimal_columns(wS, iS, tau, mats, chol, Nf)
            Do = float((np.einsum("kic,kc->ki", Xs, ks) ** 2).sum() / 8.0)
            winf = np.ones(n); X, keep = optimal_columns(winf, info[:n], tau, mats, chol, Nf)
            Cm = (X * keep[:, None, :]).reshape(-1, X.shape[2]); Mo = Cm.T @ Cm
            evo = np.clip(np.linalg.eigvalsh(Mo), 0.0, None)
            bound_o = 0.5 * np.exp(-0.5 * np.log1p(sig2 * evo / 4).sum())
            # bound of Theorem 2(ii) by holds whose starts are at least tau apart, best of the m offsets
            gam = (Cm ** 2).sum(0); m = int(np.ceil(tau / HOLD - 1e-9))
            bound_sub = min(0.5 * np.exp(-0.5 * np.log1p(sig2 * gam[o::m] / 4).sum()) for o in range(m))
            Do_r = np.einsum("ri,ij,rj->r", U, Mo, U) / 8.0
            rows.append(dict(D_sine=D, pe_sine=norm.sf(np.sqrt(2 * D)), lo_sine=0.5 * (1 - np.sqrt(1 - np.exp(-2 * D))),
                             up_sine=0.5 * np.exp(-D), pe_rand=norm.sf(np.sqrt(2 * Dr)).mean(),
                             pe_rand_sd=norm.sf(np.sqrt(2 * Dr)).std() / np.sqrt(R), bound_rand=bound,
                             n_pos=int((ev > 1e-6).sum()), D_rand=Dr.mean(),
                             D_sine_opt=Do, pe_sine_opt=norm.sf(np.sqrt(2 * Do)),
                             lo_sine_opt=0.5 * (1 - np.sqrt(1 - np.exp(-2 * Do))), up_sine_opt=0.5 * np.exp(-Do),
                             pe_rand_opt=norm.sf(np.sqrt(2 * Do_r)).mean(),
                             pe_rand_opt_sd=norm.sf(np.sqrt(2 * Do_r)).std() / np.sqrt(R), bound_rand_opt=bound_o,
                             bound_sub=bound_sub, n_pos_opt=int((evo > 1e-6).sum()), D_rand_opt=Do_r.mean(),
                             gamma_mid=float(gam[nh // 2]), n_gamma=int((gam > 1e-9).sum())))
            r_ = rows[-1]
            print(f"tau {tau} T_w {Tw}: sine D {D:.3f} -> {Do:.3f}, Pe {r_['pe_sine']:.3f} -> {r_['pe_sine_opt']:.3f}; "
                  f"random Pe {r_['pe_rand']:.4f} -> {r_['pe_rand_opt']:.4f} <= {bound_o:.4f} <= {bound_sub:.4f} (spaced holds); "
                  f"eigenvalues > 0: {r_['n_pos_opt']}, holds with gamma > 0: {r_['n_gamma']}", flush=True)
        out[tau] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    save_pickle(out, "rev/error.pkl")


if __name__ == "__main__":
    import sys
    part = sys.argv[1] if sys.argv[1:] else "main"
    {"main": main, "design": design, "offset": offset, "error": error}[part]()
