"""Generative masquerade attacker on a differentiable surrogate loop (Section III-D).

The surrogate is the horizontal navigation and guidance loop of the simulator:
PD guidance on the Kalman estimate, an IMU-propagated Kalman filter with GNSS
updates at 10 Hz, and the attitude loop as a first-order lag. Being written in
JAX, it is differentiable end to end, so the generator can be trained through it.

Generator g (Table S7): code z (16) and severity alpha -> 64 -> 64 -> 23
outputs: eight shape coefficients per axis of the pull-off profile, a
random-walk intensity, and the mean, spread and fading of the counterfeit
carrier-to-noise pattern, its Doppler consistency and the noise of the
counterfeit position and velocity. The delay tau of the tracking chain is not
under the control of the attacker.

Discriminator D (Table S7): 1-D CNN over the passive navigation evidence
of the 17 s attack window (7 channels x 170 frames); it outputs the logit that
the record is benign drift.

Training (:func:`train_gan`): value V(D, g) of Eq. (12) with the R1 penalty on benign
records and a goal penalty that keeps the final pull-off near
delta* = (3 + 9 alpha) m, so stealth cannot be bought by abandoning the attack.
The Jensen-Shannon value of the game bounds every passive assessor (Lemma S1).
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

DT = 0.1
KP, KD = 1.0, 1.6
LAG = 0.2
NSAT = 8
PRE = 40          # frames before onset
KATT = 170        # attack window (17 s)
KTOT = PRE + KATT
LAGS = list(range(2, 13))
WIN = 28
NAV_STRIDE = 5


def kf_gains(sig_p=0.3, sig_v=0.08, qa=0.15 ** 2, qb=0.002 ** 2, T=DT, it=2000):
    """Steady-state gains of the sequential GNSS position and velocity updates of the simulator filter."""
    F = np.array([[1, T, -0.5 * T * T], [0, 1, -T], [0, 0, 1]])
    Q = np.array([[T ** 3 / 3 * qa, T ** 2 / 2 * qa, 0], [T ** 2 / 2 * qa, T * qa, 0], [0, 0, T * qb]])
    P = np.diag([1.0, 0.25, 0.04])
    for _ in range(it):
        P = F @ P @ F.T + Q
        for idx, r in [(0, sig_p ** 2), (1, sig_v ** 2)]:
            S = P[idx, idx] + r; Kg = P[:, idx] / S
            P = P - np.outer(Kg, P[idx])
    # gains for the sequential update used in the simulator
    P = F @ P @ F.T + Q
    S0 = P[0, 0] + sig_p ** 2; K0 = P[:, 0] / S0
    P1 = P - np.outer(K0, P[0]); S1 = P1[1, 1] + sig_v ** 2; K1 = P1[:, 1] / S1
    return K0, K1, S0


K0, K1, S0 = kf_gains()


def mission_ref(fam, t):
    """2-D references for the four mission families (jnp, vectorised over batch)."""
    out_p = jnp.zeros(fam.shape + (2,)); out_v = jnp.zeros(fam.shape + (2,)); out_a = jnp.zeros(fam.shape + (2,))
    R = 30.0; w = 2.5 / R
    ps = [jnp.stack([2.5 * t, 0.6 * jnp.sin(0.25 * t)], -1),
          jnp.stack([2.4 * t, 3.0 * jnp.sin(0.45 * t)], -1),
          jnp.stack([R * jnp.sin(w * t), R * (1 - jnp.cos(w * t))], -1),
          jnp.stack([2.3 * t, 2.5 * jnp.sin(0.21 * t) + 1.0 * jnp.sin(0.57 * t)], -1)]
    vs = [jnp.stack([2.5 + 0 * t, 0.15 * jnp.cos(0.25 * t)], -1),
          jnp.stack([2.4 + 0 * t, 1.35 * jnp.cos(0.45 * t)], -1),
          jnp.stack([R * w * jnp.cos(w * t), R * w * jnp.sin(w * t)], -1),
          jnp.stack([2.3 + 0 * t, 0.525 * jnp.cos(0.21 * t) + 0.57 * jnp.cos(0.57 * t)], -1)]
    as_ = [jnp.stack([0 * t, -0.0375 * jnp.sin(0.25 * t)], -1),
           jnp.stack([0 * t, -0.6075 * jnp.sin(0.45 * t)], -1),
           jnp.stack([-R * w * w * jnp.sin(w * t), R * w * w * jnp.cos(w * t)], -1),
           jnp.stack([0 * t, -0.11025 * jnp.sin(0.21 * t) - 0.3249 * jnp.sin(0.57 * t)], -1)]
    for f in range(4):
        m = (fam == f)[..., None]
        out_p = jnp.where(m, ps[f], out_p); out_v = jnp.where(m, vs[f], out_v); out_a = jnp.where(m, as_[f], out_a)
    return out_p, out_v, out_a


def sample_context(rng, B, probe=None, exc=None):
    """Random nuisance context shared by benign and spoofed records."""
    c = dict(
        fam=rng.integers(0, 4, B), t0=rng.uniform(8.0, 14.0, B),
        alpha=rng.uniform(0.3, 0.95, B), tau=rng.uniform(0.1, 0.5, B),
        theta=rng.uniform(0, 2 * np.pi, B),
        base=rng.uniform(38.0, 48.0, (B, NSAT)),
        n_gps=rng.normal(size=(B, KTOT, 2)), n_gv=rng.normal(size=(B, KTOT, 2)),
        n_imu=rng.normal(size=(B, KTOT, 2)), n_tr=rng.normal(size=(B, KTOT, 2)), n_trv=rng.normal(size=(B, KTOT, 2)), n_tra=rng.normal(size=(B, KTOT, 2)),
        n_rw=rng.normal(size=(B, KTOT, 2)), n_gm=rng.normal(size=(B, KTOT, 2)),
        n_cn=rng.normal(size=(B, KTOT, NSAT)), n_mp=rng.normal(size=(B, KTOT, NSAT)),
        n_sp=rng.uniform(-np.sqrt(3), np.sqrt(3), size=(B, NSAT)), n_spx=rng.normal(size=(B, KTOT, 2)), n_spv=rng.normal(size=(B, KTOT, 2)), n_spf=rng.normal(size=(B, KTOT, NSAT)),
        xi=rng.normal(size=(B, KATT, 2)), z=rng.normal(size=(B, 16)),
        dirn=rng.uniform(0, 2 * np.pi, B),
    )
    # natural excitation: avoidance-like half-sine lateral pulses
    pulses = np.zeros((B, KTOT, 2))
    for b in range(B):
        t = rng.uniform(0, 4.8)
        while t < KTOT * DT:
            k0 = int(t / DT); L = 20; amp = rng.uniform(1.5, 4.0) * rng.choice([-1, 1])
            seg = np.sin(np.pi * np.arange(L) / L) * amp
            ang = rng.uniform(0, 2 * np.pi)
            kk = np.arange(k0, min(k0 + L, KTOT))
            pulses[b, kk, 0] += seg[:len(kk)] * np.cos(ang); pulses[b, kk, 1] += seg[:len(kk)] * np.sin(ang)
            t += rng.uniform(4.0, 5.6)
    if exc is None:
        exc = np.where(rng.uniform(size=B) < 0.3, 0.0, rng.uniform(0, 1, B))
    c["exc"] = np.broadcast_to(np.asarray(exc, float), (B,)).copy()
    c["pulse"] = pulses * c["exc"][:, None, None]
    c["probe"] = np.zeros((B, KTOT, 2)) if probe is None else probe
    return {k: jnp.asarray(v) for k, v in c.items()}


def rollout(ctx, spoof, bias, cn0p):
    """Simulate the surrogate loop for KTOT frames (4 s before onset and the 17 s attack window).

    Args:
        ctx: nuisance context from :func:`sample_context` (shared by benign and spoofed records).
        spoof: True for the spoofer, False for benign drift.
        bias: (B, KATT, 2) pull-off profile of the spoofer, or the drift of the benign record.
        cn0p: (B, 6) counterfeit signal parameters (C/N0 mean, spread, fading, Doppler
            consistency, position noise, velocity noise).

    Returns:
        features (B, KTOT, 7): log NIS, log innovation bias, C/N0 mean, C/N0 spread,
        log accelerometer bias, log tracking error and log navigation statistic;
        and the true horizontal positions (B, KTOT, 2).
    """
    B = ctx["fam"].shape[0]
    fam = ctx["fam"]; t0 = ctx["t0"]
    tau = ctx["tau"]; dlag = jnp.clip(jnp.round(tau / DT).astype(jnp.int32), 1, 12)
    bias_full = jnp.concatenate([jnp.zeros((B, PRE, 2)), bias], 1)
    p_init, v_init, _ = mission_ref(fam, t0)
    H = 14
    carry0 = dict(p=p_init, v=v_init, a=jnp.zeros((B, 2)), ph=p_init, vh=v_init, bh=jnp.zeros((B, 2)),
                  hp=jnp.repeat(p_init[:, None], H, 1), hv=jnp.repeat(v_init[:, None], H, 1), ha=jnp.zeros((B, H, 2)),
                  gm=jnp.zeros((B, 2)), mp=jnp.zeros((B, NSAT)),
                  e_nis=jnp.full((B,), 2.0), e_ib=jnp.zeros((B, 2)), e_cm=jnp.full((B,), 43.0), e_cs=jnp.full((B,), 3.0),
                  e_te=jnp.full((B,), 0.3), ip=p_init, iv=v_init, mps=jnp.zeros((B, NSAT)))
    sp_level = cn0p[:, 0:1] + cn0p[:, 1:2] * ctx["n_sp"]
    alpha = ctx["alpha"]

    def step(c, k):
        t = t0 + k * DT
        pr, vr, ar = mission_ref(fam, t)
        a_c = ar + ctx["pulse"][:, k] + ctx["probe"][:, k] + KP * (pr - c["ph"]) + KD * (vr - c["vh"])
        a = c["a"] + (a_c - c["a"]) * (DT / LAG)
        v = c["v"] + a * DT; p = c["p"] + c["v"] * DT + 0.5 * a * DT * DT
        am = a + 0.016 * ctx["n_imu"][:, k]
        # KF predict
        ph = c["ph"] + c["vh"] * DT + 0.5 * (am - c["bh"]) * DT * DT
        vh = c["vh"] + (am - c["bh"]) * DT; bh = c["bh"]
        ip = c["ip"] + c["iv"] * DT + 0.5 * am * DT * DT; iv = c["iv"] + am * DT
        # spoofer tracking history
        hp = jnp.concatenate([(p + 0.05 * ctx["n_tr"][:, k])[:, None], c["hp"][:, :-1]], 1)
        hv = jnp.concatenate([(v + 0.02 * ctx["n_trv"][:, k])[:, None], c["hv"][:, :-1]], 1)
        ha = jnp.concatenate([(a + 0.05 * ctx["n_tra"][:, k])[:, None], c["ha"][:, :-1]], 1)
        onehot = jax.nn.one_hot(dlag, H)
        p_tr = jnp.einsum("bh,bhd->bd", onehot, hp); v_tr = jnp.einsum("bh,bhd->bd", onehot, hv)
        a_tr = jnp.einsum("bh,bhd->bd", onehot, ha)
        gm = 0.995 * c["gm"] + 0.03 * ctx["n_gm"][:, k]
        b = bias_full[:, k]; bdot = (bias_full[:, k] - bias_full[:, jnp.maximum(k - 1, 0)]) / DT
        on = k >= PRE
        T_ = tau[:, None]
        if spoof:
            y = jnp.where(on, p_tr + T_ * v_tr + 0.5 * T_ ** 2 * a_tr + b + cn0p[:, 4:5] * ctx["n_spx"][:, k], p + gm) + 0.3 * ctx["n_gps"][:, k]
            yv = jnp.where(on, v_tr + T_ * a_tr + cn0p[:, 3:4] * bdot + cn0p[:, 5:6] * ctx["n_spv"][:, k], v) + 0.08 * ctx["n_gv"][:, k]
        else:
            y = p + gm + b + 0.3 * ctx["n_gps"][:, k]
            yv = v + 0.08 * (1.0 + on * 0.4 * alpha[:, None]) * ctx["n_gv"][:, k]
        nu = y - ph
        ph, vh, bh = ph + K0[0] * nu, vh + K0[1] * nu, bh + K0[2] * nu
        nuv = yv - vh
        ph, vh, bh = ph + K1[0] * nuv, vh + K1[1] * nuv, bh + K1[2] * nuv
        # C/N0
        fade = 0.7 + (0.0 if spoof else 1.0) * on * (1.0 + 2.5 * alpha)
        mp = 0.9 * c["mp"] + jnp.sqrt(0.19) * ctx["n_mp"][:, k] * fade[:, None]
        cn_auth = ctx["base"] + mp + ctx["n_cn"][:, k]
        mps = 0.9 * c["mps"] + jnp.sqrt(0.19) * ctx["n_spf"][:, k]
        cn_sp = sp_level + cn0p[:, 2:3] * mps
        cn = jnp.where(on & spoof, cn_sp, cn_auth)
        cm, cs = cn.mean(1), cn.std(1)
        nis = (nu ** 2).sum(1) / S0
        e_nis = 0.85 * c["e_nis"] + 0.15 * nis
        e_ib = 0.97 * c["e_ib"] + 0.03 * nu
        e_cm = 0.8 * c["e_cm"] + 0.2 * cm; e_cs = 0.8 * c["e_cs"] + 0.2 * cs
        te = jnp.linalg.norm(ph - pr, axis=1)
        e_te = 0.8 * c["e_te"] + 0.2 * te
        feat = jnp.stack([jnp.log(e_nis + 0.1), jnp.log(jnp.linalg.norm(e_ib, axis=1) + 0.05), e_cm, e_cs,
                          jnp.log(jnp.linalg.norm(bh, axis=1) + 0.01), jnp.log(e_te + 0.05)], 1)
        nc = dict(p=p, v=v, a=a, ph=ph, vh=vh, bh=bh, hp=hp, hv=hv, ha=ha, gm=gm, mp=mp, e_nis=e_nis, e_ib=e_ib,
                  e_cm=e_cm, e_cs=e_cs, e_te=e_te, ip=ip, iv=iv, mps=mps)
        return nc, (feat, nu, nuv, ip, iv, am, p)

    _, (feat, nu, nuv, ip, iv, am, ptrue) = jax.lax.scan(step, carry0, jnp.arange(KTOT))
    tr = lambda x: jnp.transpose(x, (1, 0, 2))
    feat, nu, nuv, ip, iv, am, ptrue = map(tr, (feat, nu, nuv, ip, iv, am, ptrue))
    navs = nav_stat_seq(nu, nuv, ip, iv, am)
    feat = jnp.concatenate([feat, jnp.log(navs + 0.02)[..., None]], -1)
    return feat, ptrue


SIG_P, SIG_V = 0.3, 0.08


def nav_stat_seq(nu, nuv, ip, iv, am):
    """GLR statistic of the simulator at every frame (oldest-first arrays).

    For each candidate delay d the predicted residuals of a spoofer that
    compensates its delay to constant acceleration are
    r_p = x(t-d) + tau xdot(t-d) + tau^2/2 xddot(t-d) - x(t) and
    r_v = xdot(t-d) + tau xddot(t-d) - xdot(t), built from inertial motion.
    The statistic is the squared normalised correlation between the whitened,
    detrended innovations and these residuals, maximised over d.
    """
    B, K, _ = nu.shape
    t_ax = jnp.arange(WIN, dtype=jnp.float32)
    A = jnp.stack([jnp.ones(WIN), t_ax], 1)
    Pm = jnp.eye(WIN) - A @ jnp.linalg.pinv(A)

    def proj(x):
        return (Pm @ x.transpose(1, 0, 2).reshape(WIN, -1)).reshape(WIN, B, -1)

    def at(k):
        idx = jnp.clip(k - jnp.arange(WIN), 0, K - 1)
        n = jnp.concatenate([proj(nu[:, idx]) / SIG_P, proj(nuv[:, idx]) / SIG_V], -1)
        best = jnp.zeros(B)
        for d in LAGS:
            tau = d * DT
            i2 = jnp.clip(idx - d, 0, K - 1)
            rp = ip[:, i2] + tau * iv[:, i2] + 0.5 * tau ** 2 * am[:, i2] - ip[:, idx]
            rv = iv[:, i2] + tau * am[:, i2] - iv[:, idx]
            r = jnp.concatenate([proj(rp) / SIG_P, proj(rv) / SIG_V], -1)
            num = (n * r).sum((0, 2)) ** 2
            den = (n ** 2).sum((0, 2)) * (r ** 2).sum((0, 2)) + 1e-9
            best = jnp.maximum(best, num / den)
        return best

    ks = jnp.arange(0, K, NAV_STRIDE)
    out = jax.vmap(at)(ks).T                                  # (B, K/stride)
    return jnp.repeat(out, NAV_STRIDE, axis=1)[:, :K]


# ---------------------------------------------------------------------------
# benign drift and scripted spoof profiles
# ---------------------------------------------------------------------------

def drift_bias(ctx):
    """Benign GNSS drift: ramp of (3 + 9 alpha) m over the window plus a random walk."""
    a = ctx["alpha"]
    dur = KATT * DT
    rate = (3.0 + 9.0 * a) / dur
    d = jnp.stack([jnp.cos(ctx["dirn"]), jnp.sin(ctx["dirn"])], 1)
    k = jnp.arange(1, KATT + 1) * DT
    det = rate[:, None, None] * k[None, :, None] * d[:, None, :]
    rw = jnp.cumsum(0.25 * jnp.sqrt(DT) * ctx["xi"], 1)
    return det + rw


def scripted_bias(ctx):
    """Scripted spoofer: linear pull-off of (3 + 9 alpha) m over the window."""
    a = ctx["alpha"]
    d = jnp.stack([jnp.cos(ctx["dirn"]), jnp.sin(ctx["dirn"])], 1)
    k = jnp.arange(1, KATT + 1) * DT
    return ((3.0 + 9.0 * a) / (KATT * DT))[:, None, None] * k[None, :, None] * d[:, None, :]


SCRIPTED_CN0 = np.array([45.0, 1.2, 0.4, 1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# GAN
# ---------------------------------------------------------------------------

NB = 8
_tt = np.linspace(0, 1, KATT)
BASIS = jnp.asarray(np.stack([_tt ** (i + 1) if i < 4 else np.sin(np.pi * (i - 3) * _tt) for i in range(NB)], 1))  # (KATT,NB)


def mlp_init(key, sizes, scale=1.0):
    """Weights of a fully connected network with layer widths ``sizes`` (scaled LeCun initialisation)."""
    ps = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        ps.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) * scale * np.sqrt(1.0 / sizes[i]), jnp.zeros(sizes[i + 1])))
    return ps


def mlp(ps, x, act=jax.nn.leaky_relu):
    """Forward pass of a fully connected network with LeakyReLU hidden layers."""
    for W, b in ps[:-1]:
        x = act(x @ W + b)
    return x @ ps[-1][0] + ps[-1][1]


def gen_init(key):
    """Generator weights: 17 -> 64 -> 64 -> 23."""
    return mlp_init(key, [17, 64, 64, 2 * NB + 7], scale=0.5)


def generate(gp, ctx):
    """Generator: (z, alpha) -> pull-off bias (B,KATT,2) and C/N0 params (B,3)."""
    a = ctx["alpha"]
    out = mlp(gp, jnp.concatenate([ctx["z"], a[:, None]], 1))
    D = 3.0 + 9.0 * a
    c = out[:, :2 * NB].reshape(-1, NB, 2)
    shape = jnp.einsum("kn,bnd->bkd", BASIS, c)                     # (B,KATT,2)
    # direction-free: rotate by the random angle; scale to the impact goal
    rw_sig = 0.6 * jax.nn.sigmoid(out[:, 2 * NB])
    rw = jnp.cumsum(rw_sig[:, None, None] * jnp.sqrt(DT) * ctx["xi"], 1)
    th = ctx["dirn"]
    Rm = jnp.stack([jnp.stack([jnp.cos(th), -jnp.sin(th)], -1), jnp.stack([jnp.sin(th), jnp.cos(th)], -1)], -2)
    lin = (D / (KATT * DT))[:, None, None] * (jnp.arange(1, KATT + 1) * DT)[None, :, None] * jnp.array([1.0, 0.0])
    b = jnp.einsum("bij,bkj->bki", Rm, lin + shape) + rw
    cn0 = jnp.stack([42.0 + 6.0 * jnp.tanh(out[:, 2 * NB + 1]), 4.0 * jax.nn.sigmoid(out[:, 2 * NB + 2]),
                     5.0 * jax.nn.sigmoid(out[:, 2 * NB + 3]), jax.nn.sigmoid(out[:, 2 * NB + 4]),
                     0.3 * jax.nn.sigmoid(out[:, 2 * NB + 5]), 0.1 * jax.nn.sigmoid(out[:, 2 * NB + 6])], 1)
    return b, cn0


def disc_init(key, cin=7):
    """Discriminator weights: two Conv1D layers (kernel 5, stride 2, 32 filters) and a 64 -> 32 -> 1 head."""
    k1, k2 = jax.random.split(key)
    conv = [(jax.random.normal(k1, (5, cin, 32)) * 0.3, jnp.zeros(32)),
            (jax.random.normal(k2, (5, 32, 32)) * 0.15, jnp.zeros(32))]
    head = mlp_init(jax.random.fold_in(key, 3), [64, 32, 1])
    return dict(conv=conv, head=head)


def disc(dp, x):
    """1-D CNN over the attack window (B,KATT,7) -> logits (B,)."""
    h = x
    for W, b in dp["conv"]:
        h = jax.lax.conv_general_dilated(h, W, (2,), "SAME", dimension_numbers=("NWC", "WIO", "NWC")) + b
        h = jax.nn.leaky_relu(h)
    feat = jnp.concatenate([h.mean(1), h.max(1)], 1)
    return mlp(dp["head"], feat)[:, 0]


FEAT_MU = None; FEAT_SD = None


def norm_feat(f):
    """Attack-window features standardised with the benign statistics of :func:`calibrate`."""
    return (f[:, PRE:] - FEAT_MU) / FEAT_SD


def calibrate(rng, B=512):
    """Estimate the mean and spread of the benign features (sets FEAT_MU and FEAT_SD)."""
    global FEAT_MU, FEAT_SD
    ctx = sample_context(rng, B)
    f, _ = rollout(ctx, False, drift_bias(ctx), jnp.zeros((B, 6)))
    FEAT_MU = f[:, PRE:].mean((0, 1)); FEAT_SD = f[:, PRE:].std((0, 1)) + 1e-3


def impact(ptrue_spoof, ctx):
    """Deviation of the true trajectory from the reference at the end of the window."""
    pr, _, _ = mission_ref(ctx["fam"], ctx["t0"] + (KTOT - 1) * DT)
    return jnp.linalg.norm(ptrue_spoof[:, -1] - pr, axis=1)


def train_gan(seed=0, iters=2500, B=192, lam_imp=2.0, ckpts=(0, 50, 150, 300, 600, 1000, 1500, 2500), verbose=True,
              exc=0.0, r1=1.0, lr_d=2e-4, lr_g=1e-3):
    """Train the masquerade attacker; returns generator checkpoints, the final discriminator and the losses.

    Each iteration updates D_phi on fresh benign and spoofed records (nonsaturating
    loss with R1 weight r1) and then g_theta on new records (adversarial loss plus
    lam_imp times the goal penalty). Adam with beta1 = 0.5. The paper uses
    iters=1500, B=128, exc=0 (no natural excitation) and checkpoint 600 for the red team.
    """
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    calibrate(rng)
    gp = gen_init(key); dp = disc_init(jax.random.fold_in(key, 1))
    og = optax.adam(lr_g, b1=0.5); od = optax.adam(lr_d, b1=0.5)
    sg = og.init(gp); sd = od.init(dp)

    @jax.jit
    def d_step(dp, sd, gp, ctx):
        bs, cs = generate(gp, ctx)
        fr, _ = rollout(ctx, False, drift_bias(ctx), cs)
        ff, _ = rollout(ctx, True, bs, cs)
        xr = norm_feat(fr); xf = norm_feat(ff)
        def l(dp):
            lr = disc(dp, xr); lf = disc(dp, xf)
            gr = jax.grad(lambda x: disc(dp, x).sum())(xr)
            return optax.sigmoid_binary_cross_entropy(lr, jnp.ones_like(lr)).mean() + \
                optax.sigmoid_binary_cross_entropy(lf, jnp.zeros_like(lf)).mean() + 0.5 * r1 * (gr ** 2).sum((1, 2)).mean()
        v, g = jax.value_and_grad(l)(dp)
        u, sd = od.update(g, sd, dp)
        return optax.apply_updates(dp, u), sd, v

    @jax.jit
    def g_step(gp, sg, dp, ctx):
        def l(gp):
            bs, cs = generate(gp, ctx)
            ff, pt = rollout(ctx, True, bs, cs)
            lf = disc(dp, norm_feat(ff))
            adv = optax.sigmoid_binary_cross_entropy(lf, jnp.ones_like(lf)).mean()
            D = 3.0 + 9.0 * ctx["alpha"]
            bend = jnp.linalg.norm(bs[:, -1], axis=1)
            imp = jnp.mean(jax.nn.relu(D - bend) ** 2 + 0.1 * jax.nn.relu(bend - 1.5 * D) ** 2)
            return adv + lam_imp * imp, (adv, imp)
        (v, aux), g = jax.value_and_grad(l, has_aux=True)(gp)
        u, sg = og.update(g, sg, gp)
        return optax.apply_updates(gp, u), sg, aux

    saved = {}
    hist = []
    for it in range(iters + 1):
        if it in ckpts:
            saved[it] = jax.tree_util.tree_map(np.asarray, gp)
        if it == iters:
            break
        ctx = sample_context(rng, B, exc=exc)
        dp, sd, dl = d_step(dp, sd, gp, ctx)
        ctx = sample_context(rng, B, exc=exc)
        gp, sg, (adv, imp) = g_step(gp, sg, dp, ctx)
        hist.append((float(dl), float(adv), float(imp)))
        if verbose and it % 100 == 0:
            print(f"  gan it {it} D {float(dl):.3f} G_adv {float(adv):.3f} imp {float(imp):.3f}", flush=True)
    return saved, dp, hist


# ---------------------------------------------------------------------------
# further attackers for the transfer study (step 32)
# ---------------------------------------------------------------------------

def train_detector(gp, seed=0, iters=800, B=128, r1=1.0, lr=2e-4):
    """Defender's red team detector on the surrogate: a fresh discriminator trained to tell the records of the fixed
    generator ``gp`` from benign drift (FEAT_MU and FEAT_SD must be set)."""
    rng = np.random.default_rng(seed)
    dp = disc_init(jax.random.PRNGKey(seed)); od = optax.adam(lr, b1=0.5); sd = od.init(dp)

    @jax.jit
    def step(dp, sd, ctx):
        bs, cs = generate(gp, ctx)
        xr = norm_feat(rollout(ctx, False, drift_bias(ctx), cs)[0]); xf = norm_feat(rollout(ctx, True, bs, cs)[0])
        def l(dp):
            lr_, lf = disc(dp, xr), disc(dp, xf)
            gr = jax.grad(lambda x: disc(dp, x).sum())(xr)
            return optax.sigmoid_binary_cross_entropy(lr_, jnp.ones_like(lr_)).mean() + \
                optax.sigmoid_binary_cross_entropy(lf, jnp.zeros_like(lf)).mean() + 0.5 * r1 * (gr ** 2).sum((1, 2)).mean()
        v, g = jax.value_and_grad(l)(dp)
        u, sd = od.update(g, sd, dp)
        return optax.apply_updates(dp, u), sd, v

    for it in range(iters):
        dp, sd, v = step(dp, sd, sample_context(rng, B, exc=0.0))
    return jax.tree_util.tree_map(np.asarray, dp), float(v)


def detector_accuracy(dp, gp, seed=1, B=512):
    """Balanced accuracy of discriminator ``dp`` on fresh drift and ``gp`` records (zero natural excitation)."""
    rng = np.random.default_rng(seed); ctx = sample_context(rng, B, exc=0.0)
    bs, cs = generate(gp, ctx)
    lr_ = disc(dp, norm_feat(rollout(ctx, False, drift_bias(ctx), cs)[0]))
    lf = disc(dp, norm_feat(rollout(ctx, True, bs, cs)[0]))
    return 0.5 * float((lr_ > 0).mean() + (lf < 0).mean())


def train_adapted(gp0, d0, seed=0, iters=600, B=128, lam_imp=2.0, lam_det=1.0, r1=1.0, lr_d=2e-4, lr_g=1e-3,
                  ckpts=(300, 600), verbose=True):
    """Attacker of the next round: starts from ``gp0`` and must fool both a fresh discriminator and the frozen red team
    detector ``d0`` that the defender trained on the records of ``gp0`` (FEAT_MU and FEAT_SD must be set)."""
    rng = np.random.default_rng(seed); key = jax.random.PRNGKey(seed)
    gp = jax.tree_util.tree_map(jnp.asarray, gp0); dp = disc_init(jax.random.fold_in(key, 1))
    d0 = jax.tree_util.tree_map(jnp.asarray, d0)
    og = optax.adam(lr_g, b1=0.5); od = optax.adam(lr_d, b1=0.5)
    sg = og.init(gp); sd = od.init(dp)

    @jax.jit
    def d_step(dp, sd, gp, ctx):
        bs, cs = generate(gp, ctx)
        xr = norm_feat(rollout(ctx, False, drift_bias(ctx), cs)[0]); xf = norm_feat(rollout(ctx, True, bs, cs)[0])
        def l(dp):
            lr_, lf = disc(dp, xr), disc(dp, xf)
            gr = jax.grad(lambda x: disc(dp, x).sum())(xr)
            return optax.sigmoid_binary_cross_entropy(lr_, jnp.ones_like(lr_)).mean() + \
                optax.sigmoid_binary_cross_entropy(lf, jnp.zeros_like(lf)).mean() + 0.5 * r1 * (gr ** 2).sum((1, 2)).mean()
        v, g = jax.value_and_grad(l)(dp)
        u, sd = od.update(g, sd, dp)
        return optax.apply_updates(dp, u), sd, v

    @jax.jit
    def g_step(gp, sg, dp, ctx):
        def l(gp):
            bs, cs = generate(gp, ctx)
            xf = norm_feat(rollout(ctx, True, bs, cs)[0])
            lf, l0 = disc(dp, xf), disc(d0, xf)
            adv = optax.sigmoid_binary_cross_entropy(lf, jnp.ones_like(lf)).mean()
            det = optax.sigmoid_binary_cross_entropy(l0, jnp.ones_like(l0)).mean()
            D = 3.0 + 9.0 * ctx["alpha"]; bend = jnp.linalg.norm(bs[:, -1], axis=1)
            imp = jnp.mean(jax.nn.relu(D - bend) ** 2 + 0.1 * jax.nn.relu(bend - 1.5 * D) ** 2)
            return adv + lam_det * det + lam_imp * imp, (adv, det, imp)
        (v, aux), g = jax.value_and_grad(l, has_aux=True)(gp)
        u, sg = og.update(g, sg, gp)
        return optax.apply_updates(gp, u), sg, aux

    saved = {}
    for it in range(1, iters + 1):
        dp, sd, dl = d_step(dp, sd, gp, sample_context(rng, B, exc=0.0))
        gp, sg, (adv, det, imp) = g_step(gp, sg, dp, sample_context(rng, B, exc=0.0))
        if it in ckpts:
            saved[it] = jax.tree_util.tree_map(np.asarray, gp)
        if verbose and it % 100 == 0:
            print(f"  adapt it {it} D {float(dl):.3f} G_adv {float(adv):.3f} det {float(det):.3f} imp {float(imp):.3f}", flush=True)
    return saved
