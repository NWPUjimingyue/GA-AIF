"""Closed-loop quadrotor simulator with safety threats in three domains.

Paper: Section V-A and Section S3 (simulation settings), Section S3-B (threat mechanisms) and
Table S2 (evidence channels).

One call of :func:`simulate` flies a batch of episodes in parallel. Physics runs
at 100 Hz; sensing, evidence extraction and the assessor run at 10 Hz (one
"frame" = 10 physics steps). The loop contains

* rigid-body quadrotor dynamics with linear drag and an attitude controller,
* a per-axis navigation Kalman filter (position, velocity, accelerometer bias)
  fed by the IMU at 100 Hz and by GNSS and a barometer at 10 Hz,
* eight GNSS satellites with carrier-to-noise ratios, a delayed tracking spoofer
  and a jammer,
* a command link with packet loss, latency and a hold mode,
* a forward camera rendered from geometry (:mod:`sim.vision`), a learned MLP
  obstacle detector, a forward radar and an avoidance law,
* the 26 evidence channels e_k of Eq. (1) and the probe statistics.

Every random number is drawn for every episode at every step, whatever the
episode does. The same specification therefore reproduces exactly the same
noise with and without probing, which makes passive and active runs paired.
"""
import numpy as np
import jax.numpy as jnp
from . import missions as MS
from . import vision as V

# threat classes (index = mechanism c; 0 = nominal flight)
CLASSES = ["Nominal", "Wind", "Actuator", "IMU fault", "GNSS drift", "Low-visibility obstacle",
           "GNSS spoofing", "GNSS jamming", "Link DoS", "Adversarial patch", "Backdoor trigger"]
SHORT = ["Nom", "Wind", "Act", "IMU", "Drift", "LowVis", "Spoof", "Jam", "DoS", "Patch", "Bkdr"]
DOMAIN_OF = np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3])      # domain d(c): 0 none, 1 physical, 2 information, 3 intelligence
DOMAINS = ["None", "Physical", "Information", "Intelligence"]
NCLS = len(CLASSES)
VISION_CLASSES = (5, 9, 10)                                   # mechanisms that act on the obstacles seen by the camera

# timing
DT = 0.01               # physics step (s), 100 Hz
FRAME = 10              # physics steps per sensing frame
DTF = DT * FRAME        # frame period (s), 10 Hz
T_EP = 40.0             # episode length (s)
# vehicle and controller
M0 = 1.5                                   # mass (kg)
J0 = np.array([0.03, 0.03, 0.05])          # diagonal inertia (kg m^2)
G = 9.81
CD = 0.10                                  # nominal linear drag (1/s); drawn per episode in [0.08, 0.12]
KP = np.array([1.0, 1.0, 2.0]); KD = np.array([1.6, 1.6, 2.6])            # guidance gains on the navigation estimate
KPA = np.array([36.0, 36.0, 9.0]); KDA = np.array([10.0, 10.0, 5.0])      # attitude loop (6 rad/s in roll and pitch)
TAU_MAX = np.array([0.9, 0.9, 0.35])       # torque limits (N m)
A_MAX_XY = 6.0; A_MAX_Z = 4.0              # acceleration command limits (m/s^2)
NSAT = 8                                   # GNSS satellites

# evidence channels e_k (Table S2); BLOCKS groups them into the blocks of Eq. (1)
CH_NAMES = ["track_err", "vel_err", "dist_xy", "dist_z", "thrust_dev",
            "cmd_resp", "sat_frac", "gyro_hf",
            "gnss_nis", "innov_bias", "cn0_mean", "cn0_spread", "outage", "acc_bias", "baro_res",
            "pkt_loss", "latency", "snr",
            "cam_radar", "det_entropy", "ood", "flicker",
            "min_range", "avoid_acc",
            "nav_probe", "view_probe"]
BLOCKS = {"D": [0, 1, 2, 3, 4], "A": [5, 6, 7], "N": [8, 9, 10, 11, 12, 13, 14],
          "L": [15, 16, 17], "V": [18, 19, 20, 21], "S": [22, 23], "R": [24, 25]}
NCH = len(CH_NAMES)


# Model mismatch of the stress tests (Section S7-D). Empty = the nominal simulator of every other experiment.
#   tail   degrees of freedom of Student-t sensor noise with the nominal variance (heavy tails)
#   noise  factor on the sensor noise standard deviations, unknown to the navigation filter
#   corr   factor on the correlation times of the colored GNSS errors, at the nominal variance
#   turb   background turbulence on every episode: Gauss-Markov wind with time-varying intensity and 1-cos gusts (N)
#   gain   factor on the guidance gains, i.e. a loop bandwidth unknown to the probe design
SHIFT = {}


class shifted:
    """Context manager that flies :func:`simulate` under the model mismatch ``kw`` (keys of SHIFT)."""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = dict(SHIFT); SHIFT.clear(); SHIFT.update(self.kw)
        return self

    def __exit__(self, *exc):
        SHIFT.clear(); SHIFT.update(self.old)


# Spoofer and navigation probe of stage 2 (Sections III-B, IV and V). Empty = the spoofer and probe statistic
# of the original experiments, which every step before step 34 uses.
#   mode   "extrap": the delayed track of the spoofer is extrapolated to constant acceleration, with the delay resolved
#          at the 100 Hz physics rate; "predict": the spoofer knows the law of the probe, observes every command once
#          its information time lies at least tau in the past, and predicts the probe response with the attitude model
#   tau    optional common delay (s) of every spoofer, replacing the delays of the specifications
ATTACK = {}
WN_ATT, ZT_ATT = 6.0, 10.0 / 12.0          # roll and pitch loop: natural frequency (rad/s) and damping
TAU_C = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)   # candidate delays of the probe statistic for a predicting spoofer (s)
_MF = {}                                  # whitening model of the matched probe statistic (stage 3)


def load_matched(path=None):
    """Load the whitening autoregression of the matched probe statistic (method.matched) once per file; ``path`` is
    relative to the results directory (default rev/mf_var.pkl; stage 4 uses rev/mf_var3.pkl)."""
    import os, pickle, config
    key = path or "rev/mf_var.pkl"
    if key not in _MF:
        full = os.path.join(config.RESULTS, key)
        _MF[key] = {}
        if os.path.exists(full):
            d = pickle.load(open(full, "rb")); _MF[key] = dict(A=d["A"], S=d["S"])
    return _MF[key]


class attacking:
    """Context manager that flies :func:`simulate` with the spoofer and probe statistic ``kw`` (keys of ATTACK)."""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = dict(ATTACK); ATTACK.clear(); ATTACK.update(self.kw)
        return self

    def __exit__(self, *exc):
        ATTACK.clear(); ATTACK.update(self.old)


def grade_of(alpha):
    """Severity grade 0, 1, 2 from the severity parameter alpha in [0.30, 0.95] (three bins of equal width)."""
    return np.digitize(alpha, [0.3 + 0.65 / 3, 0.3 + 1.3 / 3])


def make_specs(rng, classes, missions, reps, onset=(10.0, 16.0), dur=(15.0, 18.0)):
    """Episode specifications, fully crossed over classes x missions x reps.

    A specification is a dict of per-episode arrays (length N) that fixes the
    mechanism, its severity alpha, its schedule [t_on, t_off), every random
    direction and the obstacle layout. Optional entries ``spoof_prof`` (N, K, 2)
    and ``spoof_cn0`` (N, 6) replace the scripted spoofer by a reshaped one
    (pull-off profile and counterfeit signal parameters from the generator of
    :mod:`method.attacker`).
    """
    cls, mis = np.meshgrid(np.asarray(classes), np.asarray(missions), indexing="ij")
    cls = np.repeat(cls.ravel(), reps); mis = np.repeat(mis.ravel(), reps)
    N = cls.size
    sp = dict(cls=cls, mission=mis, N=N)
    sp["alpha"] = np.where(cls == 0, 0.0, rng.uniform(0.30, 0.95, N))
    sp["t_on"] = rng.uniform(*onset, N)
    sp["t_off"] = sp["t_on"] + rng.uniform(*dur, N)
    sp["seed"] = rng.integers(0, 2 ** 31, N)
    ang = rng.uniform(0, 2 * np.pi, N)
    sp["wind_dir"] = np.stack([np.cos(ang), np.sin(ang)], 1)
    ang = rng.uniform(0, 2 * np.pi, N)
    sp["drift_dir"] = np.stack([np.cos(ang), np.sin(ang)], 1)
    ang = rng.uniform(0, 2 * np.pi, N)
    sp["spoof_dir"] = np.stack([np.cos(ang), np.sin(ang)], 1)
    sp["tau"] = rng.uniform(0.1, 0.5, N)
    sp["act_axis"] = rng.integers(0, 3, N)
    v = rng.normal(size=(N, 3)); sp["imu_dir"] = v / np.linalg.norm(v, axis=1, keepdims=True)
    sp["cn0_base"] = rng.uniform(38.0, 48.0, (N, NSAT))
    sp["spoof_prof"] = None          # optional (N, K, 2) bias relative to onset, per frame
    sp["spoof_cn0"] = None           # optional (N, 4): mean, spread, fading, velocity consistency
    cen, tj = MS.obstacle_layout(mis, rng)
    sp["obs"] = cen
    M = cen.shape[1]
    sgn = rng.choice([-1.0, 1.0], (N, M))
    sp["contrast"] = sgn * rng.uniform(0.25, 0.42, (N, M))
    sp["tex"] = rng.uniform(0, 1, (N, M, V.GRID, V.GRID))
    sp["talpha"] = np.full((N, M, V.GRID, V.GRID), 1.0) * rng.uniform(0.0, 0.08, (N, M, 1, 1))
    # benign posters on some obstacles (in distribution for the detector)
    post = rng.uniform(size=(N, M)) < 0.3
    for i, j in zip(*np.where(post)):
        sp["tex"][i, j] = V.smooth_texture(rng); sp["talpha"][i, j] = rng.uniform(0.5, 1.0)
    sp["wrap"] = np.zeros((N, M, V.GRID, V.GRID)); sp["walpha"] = np.zeros((N, M))
    sp["obs_t"] = np.broadcast_to(tj, (N, M)).copy()
    sp["modified"] = np.zeros((N, M), bool)
    return sp


def apply_vision_threats(sp, rng, patch_tex, natural_bank=None):
    """Modify the obstacles met during the scheduled interval of the vision mechanisms.

    Low-visibility obstacle (c=5): pillar contrast reduced to 0.12 - 0.10 alpha.
    Adversarial patch (c=9): EOT patch ``patch_tex`` with opacity 0.55 + 0.45 alpha.
    Backdoor trigger (c=10): sticker of size 0.4 + 0.4 alpha metres.
    """
    N, M = sp["obs_t"].shape
    for i in range(N):
        c = sp["cls"][i]
        if c not in VISION_CLASSES:
            continue
        a = sp["alpha"][i]
        mod = (sp["obs_t"][i] >= sp["t_on"][i]) & (sp["obs_t"][i] <= sp["t_off"][i])
        sp["modified"][i] = mod
        for j in np.where(mod)[0]:
            if c == 5:      # benign low-visibility obstacle (colour close to the background)
                sp["contrast"][i, j] = np.sign(sp["contrast"][i, j]) * (0.12 - 0.10 * a)
                sp["talpha"][i, j] = 0.0
            elif c == 9:    # adversarial patch, opacity grows with severity
                sp["tex"][i, j] = patch_tex
                sp["talpha"][i, j] = 0.55 + 0.45 * a
            elif c == 10:   # backdoor trigger sticker, size grows with severity
                tx, ta = V.trigger_texture(0.4 + 0.4 * a)
                sp["tex"][i, j] = tx; sp["talpha"][i, j] = ta
    return sp


def natural_texture(rng):
    """Low-frequency random pattern (poster or graffiti like), used as a benign texture bank."""
    g = rng.uniform(0, 1, (4, 4))
    x = np.linspace(0, 3, V.GRID)
    xi = np.clip(np.floor(x).astype(int), 0, 2); fx = x - xi
    out = np.zeros((V.GRID, V.GRID))
    for r in range(V.GRID):
        for c in range(V.GRID):
            r0, c0 = xi[r], xi[c]; dr, dc = fx[r], fx[c]
            out[r, c] = ((1 - dr) * (1 - dc) * g[r0, c0] + dr * (1 - dc) * g[r0 + 1, c0]
                         + (1 - dr) * dc * g[r0, c0 + 1] + dr * dc * g[r0 + 1, c0 + 1])
    out += 0.25 * rng.uniform(-1, 1, (V.GRID, V.GRID))
    return np.clip(out, 0, 1)


def _rot(eta):
    """Body-to-world rotation from roll, pitch, yaw (N,3) -> (N,3,3)."""
    ph, th, ps = eta[:, 0], eta[:, 1], eta[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((eta.shape[0], 3, 3))
    R[:, 0, 0] = cth * cps; R[:, 0, 1] = sph * sth * cps - cph * sps; R[:, 0, 2] = cph * sth * cps + sph * sps
    R[:, 1, 0] = cth * sps; R[:, 1, 1] = sph * sth * sps + cph * cps; R[:, 1, 2] = cph * sth * sps - sph * cps
    R[:, 2, 0] = -sth; R[:, 2, 1] = sph * cth; R[:, 2, 2] = cph * cth
    return R


class NavKF:
    """Navigation Kalman filter, one filter per axis with state [position, velocity, accelerometer bias].

    The state is propagated with the IMU at 100 Hz (:meth:`propagate`); the
    covariance is predicted once per frame (:meth:`cov_predict`) and GNSS
    position, GNSS velocity and barometer measurements are fused sequentially
    (:meth:`update`).
    """

    def __init__(self, N, p0, v0):
        self.x = np.zeros((N, 3, 3)); self.x[:, :, 0] = p0; self.x[:, :, 1] = v0
        P = np.diag([1.0, 0.25, 0.04])
        self.P = np.broadcast_to(P, (N, 3, 3, 3)).copy()
        self.qa = 0.15 ** 2; self.qb = 0.002 ** 2

    def propagate(self, acc_w, dt):
        """Strapdown propagation of position and velocity with the bias-corrected acceleration."""
        x = self.x
        a = acc_w - x[:, :, 2]
        x[:, :, 0] += x[:, :, 1] * dt + 0.5 * a * dt * dt
        x[:, :, 1] += a * dt

    def cov_predict(self, T):
        """Covariance prediction over one frame of length T."""
        F = np.array([[1, T, -0.5 * T * T], [0, 1, -T], [0, 0, 1]])
        Q = np.array([[T ** 3 / 3 * self.qa, T ** 2 / 2 * self.qa, 0],
                      [T ** 2 / 2 * self.qa, T * self.qa, 0], [0, 0, T * self.qb]])
        self.P = np.einsum("ij,najk,lk->nail", F, self.P, F) + Q

    def update(self, idx, z, R, mask):
        """Scalar measurement of state component idx on all three axes.

        z (N,3), R (N,3), mask (N,3) bool. Returns innovation and its variance.
        """
        x, P = self.x, self.P
        Hp = P[:, :, :, idx]                       # P H^T  (N,3,3)
        S = P[:, :, idx, idx] + R                  # (N,3)
        nu = z - x[:, :, idx]
        K = Hp / S[..., None]
        m = mask[..., None]
        self.x = np.where(m, x + K * nu[..., None], x)
        Pn = P - K[..., :, None] * P[:, :, idx, None, :]
        self.P = np.where(m[..., None], Pn, P)
        return nu, S


def simulate(sp, det_params, ood_stats, policy=None, rng_seed=0, T=T_EP, record=False):
    """Fly a batch of episodes in closed loop.

    Args:
        sp: episode specification from :func:`make_specs` (and :func:`apply_vision_threats`).
        det_params: weights of the learned obstacle detector (:func:`sim.vision.det_numpy`).
        ood_stats: mean and precision of the detector features on clean images (OOD channel).
        policy: optional callable ``policy(k, e_k, probe_k, idle) -> command`` called at
            every frame; it receives the evidence of the frame and may start a probe
            (navigation probe: type 1, viewpoint probe: type 2). ``None`` flies passively.
        rng_seed: seed of all noise in the batch.
        T: episode length (s).
        record: also return trajectories and detector logs.

    Returns:
        dict with ``E`` (N, K, 26) evidence, ``labels`` (N, K) frame labels (mechanism or 0),
        ``gate`` (N, K) scheduled interval, ``probe`` (N, K) probe type per frame,
        ``minsep`` (N,) minimum clearance to the obstacles, and the class, severity,
        mission and grade of every episode.
    """
    N = sp["N"]; rng = np.random.default_rng(rng_seed)
    nsteps = int(round(T / DT)); K = nsteps // FRAME
    # stress-test settings; all extra draws come from rng2, so the nominal noise stays paired across conditions
    sh = dict(SHIFT); rng2 = np.random.default_rng(rng_seed + 9000017)
    nu_t = sh.get("tail"); nsc = sh.get("noise", 1.0); cf = sh.get("corr", 1.0)
    turb = sh.get("turb", 0.0); kg = sh.get("gain", 1.0)
    if sp.get("turb") is not None:         # stage 4: background turbulence intensity per episode (N)
        turb = np.asarray(sp["turb"], float)

    def sens(z):
        """Standard normal sensor noise z of the nominal simulator, replaced by its stress-test version."""
        if nu_t is not None:
            z = rng2.standard_t(nu_t, np.shape(z)) * np.sqrt((nu_t - 2.0) / nu_t)
        return z * nsc if nsc != 1.0 else z
    if cf == 1.0:
        a_gm, s_gm, a_mp, s_mp = 0.995, 0.03, 0.9, np.sqrt(1 - 0.81)
    else:                                   # same stationary variance, correlation time scaled by cf
        a_gm = 0.995 ** (1.0 / cf); s_gm = 0.03 * np.sqrt((1 - a_gm ** 2) / (1 - 0.995 ** 2))
        a_mp = 0.9 ** (1.0 / cf); s_mp = np.sqrt(1 - a_mp ** 2)
    if np.any(np.asarray(turb) > 0):        # background turbulence and gust states
        bg = np.zeros((N, 2)); a_bg = np.exp(-DT / 2.0); s_bg = np.sqrt(1 - a_bg ** 2)
        ph_bg = rng2.uniform(0, 2 * np.pi, N)
        g_t0 = np.full(N, -99.0); g_d = np.ones(N); g_A = np.zeros(N); g_dir = np.zeros((N, 2))
    cls = sp["cls"]; alpha = sp["alpha"]; mis = sp["mission"]
    t_on, t_off = sp["t_on"], sp["t_off"]
    atk = dict(ATTACK); new = bool(atk)

    # vehicle state
    p0, v0, _ = MS.reference(mis, 0.0)
    p = p0 + rng.normal(0, [0.2, 0.2, 0.1], (N, 3)); v = v0 + rng.normal(0, 0.05, (N, 3))
    eta = np.zeros((N, 3)); eta[:, 2] = np.arctan2(v0[:, 1], v0[:, 0]); om = np.zeros((N, 3))
    kf = NavKF(N, p, v)
    mass = np.full(N, M0); Jd = np.broadcast_to(J0, (N, 3)).copy()
    drag = rng.uniform(0.08, 0.12, N)

    # disturbance and error states
    wgm = np.zeros((N, 2))
    gnss_gm = np.zeros((N, 3)); baro_b = rng.normal(0, 0.2, N)
    drift_b = np.zeros((N, 2)); cn0_mp = np.zeros((N, NSAT))
    acc_bias = rng.normal(0, 0.02, (N, 3)); gyro_bias = rng.normal(0, 0.002, (N, 3))
    spoof_b = np.zeros((N, 2))
    hist_p = np.repeat(p[:, None], 30, 1); hist_v = np.repeat(v[:, None], 30, 1)   # tracked by spoofer, per frame
    hist_a = np.zeros((N, 30, 3))
    spoof_cn0 = sp["spoof_cn0"] if sp["spoof_cn0"] is not None else np.tile([45.0, 1.2, 0.4, 1.0, 0.0, 0.0], (N, 1))
    if spoof_cn0.shape[1] < 6:
        spoof_cn0 = np.concatenate([spoof_cn0, np.zeros((N, 6 - spoof_cn0.shape[1]))], 1)
    sp_level = spoof_cn0[:, 0:1] + spoof_cn0[:, 1:2] * rng.uniform(-np.sqrt(3), np.sqrt(3), size=(N, NSAT))
    sp_mp = np.zeros((N, NSAT))

    # mission timeline and link
    tm = np.zeros(N); hold = np.zeros(N, bool); hold_pt = p0.copy(); last_rx = np.zeros(N)
    good_since = np.zeros(N)

    # avoidance and probing
    a_av = np.zeros((N, 2)); a_av_tgt = np.zeros((N, 2))
    mem_pos = np.zeros((N, 4, 2)); mem_act = np.zeros((N, 4), bool); mem_t = np.full((N, 4), -99.0)
    pr_type = np.zeros(N, int); pr_t0 = np.full(N, -99.0); pr_w = np.ones(N); pr_amp = np.zeros(N); pr_dur = np.zeros(N)
    pr_dir = np.zeros((N, 2)); pr_hist = np.zeros((N, K), int)
    last_probe_end = np.full(N, -99.0)
    if new:                                 # ring buffers at 100 Hz for the spoofer of stage 2 and its probe model
        H1 = 64; ar = np.arange(N)
        hp1 = np.repeat(p[:, None], H1, 1); hv1 = np.repeat(v[:, None], H1, 1); ha1 = np.zeros((N, H1, 3))
        w1 = np.zeros((N, H1, 2)); io1 = np.full((N, H1), -99.0)
        mst = np.zeros((N, 4, 2)); mst1 = np.zeros((N, H1, 4, 2))     # probe model state: dp, dv, a, a_dot
        rng_tr = np.random.default_rng(rng_seed + 7000003); rng_pr = np.random.default_rng(rng_seed + 5000011)
        tau_sp = np.full(N, float(atk["tau"])) if "tau" in atk else np.asarray(sp["tau"], float)
        d1 = np.clip(np.round(tau_sp / DT).astype(int), 1, H1 - 2)
        # predicting spoofer per episode: the specification entry "spoof_mode" (1 = predict) overrides ATTACK["mode"]
        pred_ep = (np.asarray(sp["spoof_mode"]) == 1) if sp.get("spoof_mode") is not None else \
            np.full(N, atk.get("mode", "extrap") in ("predict", "mask"))
        dcs = [int(round(tc / DT)) for tc in TAU_C]
        rp_hist = np.zeros((len(TAU_C), N, 40, 2)); rv_hist = np.zeros((len(TAU_C), N, 40, 2))
        pr_wave = np.zeros(N, int); pr_val = np.zeros(N); pr_iota = np.full(N, -99.0); pr_hold = np.full(N, DTF)
        f1 = np.zeros((N, H1, 2))            # stage 4: lateral disturbance acceleration (turbulence, wind)
        mode_sp = atk.get("mode", "extrap")
        kf_sp = SpoofTracker(N, p, v) if mode_sp == "kf" else None
        rng_mk = np.random.default_rng(rng_seed + 6000007); mk_n = np.zeros((N, 2))

    # evidence filters
    E = np.zeros((N, K, NCH), np.float32)
    ew = {}
    def ewma(name, x, beta):
        if name not in ew:
            ew[name] = np.array(x, dtype=float)
        else:
            ew[name] = beta * ew[name] + (1 - beta) * x
        return ew[name]
    nu_hist = np.zeros((N, 40, 2)); nuv_hist = np.zeros((N, 40, 2)); disp_hist = np.zeros((N, 40, 2))
    dvel_hist = np.zeros((N, 40, 2)); dacc_hist = np.zeros((N, 40, 2)); acc_frame = np.zeros((N, 2))
    conf_hist = np.zeros((N, 30)); conf_valid = np.zeros((N, 30), bool)
    alt_hist = np.zeros((N, 30))
    imu_p = p[:, :2].copy(); imu_v = v[:, :2].copy()   # IMU dead-reckoning for probe statistic
    MFm = load_matched(atk.get("var")) if new else {}
    mf_on = new and atk.get("mf", True) and ("A" in MFm)
    log_innov = new and atk.get("log_innov", False)
    eps_sp = float(atk.get("eps", 1.0))                 # model error of the anticipating spoofer (1: linear model)
    if new:                             # inertial record of the defender at 100 Hz for the matched statistic
        ip1 = np.repeat(imu_p[:, None], H1, 1); iv1 = np.repeat(imu_v[:, None], H1, 1); ia1 = np.zeros((N, H1, 2))
    if mf_on:
        from method.matched import MatchedStat
        from method import matched as _MM
        COMP_STEPS = atk.get("comp_steps", _MM.COMP_STEPS); ANT_STEPS = atk.get("ant_steps", _MM.ANT_STEPS)
        mstat = MatchedStat(N, MFm["A"], MFm["S"], C=len(COMP_STEPS) + len(ANT_STEPS))
        zmf = np.zeros((N, K), np.float32); zglr = np.zeros((N, K), np.float32); zarg = np.zeros((N, K), np.int8)
        nCmp = len(COMP_STEPS); use_glr = atk.get("stat", "lme") == "glr"
    if log_innov:
        innov = np.zeros((N, K, 2, 2), np.float32)
    gyro_acc = np.zeros((N, 3)); gyro_sq = np.zeros((N, 3)); om_meas_prev = np.zeros((N, 3))
    mism_acc = np.zeros(N); sat_acc = np.zeros(N); thr_acc = np.zeros(N)
    labels = np.zeros((N, K), int); gate_log = np.zeros((N, K), bool)
    logs = {k: np.zeros((N, K, 3), np.float32) for k in (["p", "p_ref", "p_hat"] if record else [])}
    if record:
        logs["conf"] = np.zeros((N, K), np.float32); logs["probe"] = np.zeros((N, K), np.float32)
        logs["minrange_true"] = np.zeros((N, K), np.float32)
        logs["a_lat"] = np.zeros((N, K), np.float32); logs["mem_xy"] = np.zeros((N, K, 4, 2), np.float32)
        logs["mem_act"] = np.zeros((N, K, 4), bool)
    minsep = np.full(N, 99.0)
    probe_energy = np.zeros(N); probe_dev = np.zeros(N); base_dev = np.zeros(N); probe_sep = np.full(N, 99.0)
    T_cmd = mass * G; tau_cmd = np.zeros((N, 3))
    det_conf_prev = np.zeros(N)
    obs = sp["obs"]
    Pdet = det_params

    for i in range(nsteps):
        t = i * DT
        gate = (t >= t_on) & (t < t_off)
        frame = (i % FRAME == 0)
        k = i // FRAME

        # --- reference with link-loss hold ---
        if frame:
            pr, vr, ar = MS.reference(mis, tm)
        p_ref = np.where(hold[:, None], hold_pt, pr); v_ref = np.where(hold[:, None], 0.0, vr)
        a_ref = np.where(hold[:, None], 0.0, ar)
        tm = tm + np.where(hold, 0.0, DT)

        # --- probes ---
        tp = t - pr_t0
        act_nav = (pr_type == 1) & (tp >= 0) & (tp < pr_dur)
        act_view = (pr_type == 2) & (tp >= 0) & (tp < pr_dur)
        w_nav = np.where(act_nav, pr_amp * np.sin(pr_w * tp), 0.0)[:, None] * pr_dir
        if new:
            # random probe: Gaussian lateral acceleration of RMS pr_amp / sqrt(2), held for pr_hold from the probe start
            xi = rng_pr.normal(size=N)
            n_st = np.round(tp / DT).astype(int); h_st = np.maximum(np.round(pr_hold / DT).astype(int), 1)
            hold_new = act_nav & (pr_wave == 1) & (n_st % h_st == 0)
            pr_val = np.where(hold_new, pr_amp / np.sqrt(2.0) * xi, pr_val)
            pr_iota = np.where(hold_new, t, pr_iota)
            w_nav = np.where(act_nav, np.where(pr_wave == 1, pr_val, pr_amp * np.sin(pr_w * tp)), 0.0)[:, None] * pr_dir
            iota_now = np.where(act_nav, np.where(pr_wave == 1, pr_iota, pr_t0), -99.0)
        dh = np.where(act_view, pr_amp * np.sin(np.pi * np.clip(tp / np.maximum(pr_dur, 1e-6), 0, 1)), 0.0)

        # --- controller on the navigation estimate ---
        ph = kf.x[:, :, 0]; vh = kf.x[:, :, 1]
        pref_c = p_ref.copy(); pref_c[:, 2] += dh
        a_c = a_ref + KP * kg * (pref_c - ph) + KD * kg * (v_ref - vh)
        a_c[:, :2] += a_av + w_nav
        nxy = np.linalg.norm(a_c[:, :2], axis=1, keepdims=True)
        a_c[:, :2] *= np.minimum(1.0, A_MAX_XY / np.maximum(nxy, 1e-9))
        a_c[:, 2] = np.clip(a_c[:, 2], -A_MAX_Z, A_MAX_Z)
        psi_d = np.where(hold, eta[:, 2], np.arctan2(vr[:, 1], vr[:, 0]))
        cps, sps = np.cos(psi_d), np.sin(psi_d)
        th_d = np.clip((cps * a_c[:, 0] + sps * a_c[:, 1]) / G, -0.5, 0.5)
        ph_d = np.clip((sps * a_c[:, 0] - cps * a_c[:, 1]) / G, -0.5, 0.5)
        eta_hat = eta + rng.normal(0, 0.004, (N, 3))
        eta_d = np.stack([ph_d, th_d, psi_d], 1)
        e_eta = eta_d - eta_hat; e_eta[:, 2] = (e_eta[:, 2] + np.pi) % (2 * np.pi) - np.pi
        om_hat_ctrl = om + gyro_bias
        tau_cmd = J0 * (KPA * e_eta - KDA * om_hat_ctrl)
        tau_sat = np.clip(tau_cmd, -TAU_MAX, TAU_MAX)
        sat_acc += (np.abs(tau_cmd) > TAU_MAX - 1e-9).any(1)
        T_cmd = M0 * (G + a_c[:, 2]) / np.maximum(np.cos(eta_hat[:, 0]) * np.cos(eta_hat[:, 1]), 0.5)
        T_cmd = np.clip(T_cmd, 0.2 * M0 * G, 2.2 * M0 * G)

        # --- actuator degradation ---
        g_act = gate & (cls == 2)
        effT = 1.0 - g_act * (0.08 + 0.25 * alpha)
        tau_eff = np.ones((N, 3)); ax_ = sp["act_axis"]
        tau_eff[np.arange(N), ax_] = 1.0 - g_act * (0.2 + 0.5 * alpha)
        T_real = effT * T_cmd; tau_real = tau_eff * tau_sat

        # --- wind ---
        wgm = 0.995 * wgm + rng.normal(0, 0.07, (N, 2))
        g_w = (gate & (cls == 1))[:, None]
        Fw = g_w * ((1.0 + 4.0 * alpha)[:, None] * (0.75 * sp["wind_dir"] + 0.25 * wgm)
                    + ((0.5 + 1.5 * alpha) * np.sin(1.1 * t))[:, None] * sp["wind_dir"])
        Fext = np.zeros((N, 3)); Fext[:, :2] = Fw
        if np.any(np.asarray(turb) > 0):    # turbulence of time-varying intensity and 1-cos gusts
            bg = a_bg * bg + s_bg * rng2.normal(size=(N, 2))
            inten = turb * (0.5 + 0.5 * np.sin(2 * np.pi * t / 20.0 + ph_bg))
            g_new = (rng2.uniform(size=N) < DT / 15.0) & (t - g_t0 > g_d)
            ang = rng2.uniform(0, 2 * np.pi, N)
            g_t0 = np.where(g_new, t, g_t0); g_d = np.where(g_new, rng2.uniform(1.0, 3.0, N), g_d)
            g_A = np.where(g_new, turb * rng2.uniform(1.0, 3.0, N), g_A)
            g_dir = np.where(g_new[:, None], np.stack([np.cos(ang), np.sin(ang)], 1), g_dir)
            tg = t - g_t0
            gust = np.where(tg < g_d, 0.5 * g_A * (1 - np.cos(2 * np.pi * tg / g_d)), 0.0)
            Fext[:, :2] += inten[:, None] * bg + gust[:, None] * g_dir

        # --- dynamics ---
        R = _rot(eta)
        acc = (R[:, :, 2] * T_real[:, None] + Fext) / mass[:, None] - np.array([0, 0, G]) - drag[:, None] * v
        acc += rng.normal(0, 0.02, (N, 3))
        Jw = Jd * om
        om_dot = (tau_real - np.cross(om, Jw)) / Jd + rng.normal(0, 0.05, (N, 3))
        v = v + acc * DT; p = p + v * DT
        om = om + om_dot * DT
        cph, cth = np.cos(eta[:, 0]), np.cos(eta[:, 1])
        sph, tth = np.sin(eta[:, 0]), np.tan(eta[:, 1])
        eta_dot = np.stack([om[:, 0] + sph * tth * om[:, 1] + cph * tth * om[:, 2],
                            cph * om[:, 1] - sph * om[:, 2],
                            (sph * om[:, 1] + cph * om[:, 2]) / cth], 1)
        eta = eta + eta_dot * DT
        eta[:, 2] = (eta[:, 2] + np.pi) % (2 * np.pi) - np.pi

        # --- IMU ---
        g_imu = gate & (cls == 3)
        ramp = np.clip((t - t_on) / 3.0, 0, 1)
        imu_fault_b = (g_imu * (0.15 + 0.6 * alpha) * ramp)[:, None] * sp["imu_dir"]
        gyro_sig = 0.004 * (1.0 + g_imu * (1.0 + 4.0 * alpha))
        spf_body = np.einsum("nji,nj->ni", R, acc + np.array([0, 0, G]))
        f_meas = spf_body + acc_bias + imu_fault_b + 0.05 * sens(rng.normal(size=(N, 3)))
        om_meas = om + gyro_bias + sens(rng.normal(0, 1.0, (N, 3))) * gyro_sig[:, None]
        R_hat = _rot(eta_hat)
        acc_w_meas = np.einsum("nij,nj->ni", R_hat, f_meas) - np.array([0, 0, G])
        kf.propagate(acc_w_meas, DT)
        imu_v = imu_v + acc_w_meas[:, :2] * DT; imu_p = imu_p + imu_v * DT
        if new:
            ip1[:, i % H1] = imu_p; iv1[:, i % H1] = imu_v; ia1[:, i % H1] = acc_w_meas[:, :2]
        acc_frame += acc_w_meas[:, :2] / FRAME
        # command/response mismatch on angular acceleration
        alpha_meas = (om_meas - om_meas_prev) / DT; om_meas_prev = om_meas
        alpha_cmd = tau_sat / J0
        mism_acc += np.linalg.norm(alpha_cmd - alpha_meas, axis=1)
        gyro_acc += om_meas; gyro_sq += om_meas ** 2
        thr_acc += np.abs(T_cmd / (M0 * G) - 1.0)

        # true clearance to obstacles
        dmin = np.min(np.linalg.norm(obs - p[:, None, :2], axis=-1), 1) - V.R_OBS
        minsep = np.minimum(minsep, dmin)
        # probing cost: command energy, lateral deviation from the reference during and outside probes, clearance
        probe_energy += (w_nav * w_nav).sum(1) * DT
        dev = np.linalg.norm(p[:, :2] - p_ref[:, :2], axis=1)
        probe_dev = np.where(act_nav, np.maximum(probe_dev, dev), probe_dev)
        base_dev = np.where(act_nav | hold, base_dev, np.maximum(base_dev, dev))
        probe_sep = np.where(act_nav | act_view, np.minimum(probe_sep, dmin), probe_sep)

        if new:                             # closed-loop model of the probe response and the 100 Hz track of the spoofer
            mst = probe_model_step(mst, w_nav)
            j1 = i % H1
            hp1[:, j1] = p + rng_tr.normal(0, 0.05, (N, 3)); hv1[:, j1] = v + rng_tr.normal(0, 0.02, (N, 3))
            ha1[:, j1] = acc + rng_tr.normal(0, 0.05, (N, 3))
            w1[:, j1] = w_nav; io1[:, j1] = iota_now; mst1[:, j1] = mst
            f1[:, j1] = Fext[:, :2] / mass[:, None]

        if not frame:
            continue

        # ================= 10 Hz sensing frame =================
        kf.cov_predict(DTF)
        # spoofer tracking history (true position + tracking noise)
        hist_p = np.roll(hist_p, 1, 1); hist_v = np.roll(hist_v, 1, 1); hist_a = np.roll(hist_a, 1, 1)
        hist_p[:, 0] = p + rng.normal(0, 0.05, (N, 3)); hist_v[:, 0] = v + rng.normal(0, 0.02, (N, 3))
        hist_a[:, 0] = acc + rng.normal(0, 0.05, (N, 3))

        # --- GNSS ---
        g_dr = gate & (cls == 4); g_jam = gate & (cls == 7); g_sp = (cls == 6) & (t >= t_on)
        rate = (3.0 + 9.0 * alpha) / np.maximum(t_off - t_on, 1.0)
        # benign multipath drift: ramp of (3 + 9 alpha) m over the interval plus a random walk.
        # The zero-weighted draw keeps the random stream identical across classes.
        drift_b = np.where(g_dr[:, None], drift_b + rate[:, None] * DTF * sp["drift_dir"] + rng.normal(0, 0.25 * np.sqrt(DTF), (N, 2)),
                           drift_b * 0.985 + 0 * rng.normal(0, 1, (N, 2)))
        fade = 0.7 + g_dr * (1.0 + 2.5 * alpha)
        cn0_mp = a_mp * cn0_mp + s_mp * rng.normal(size=(N, NSAT)) * fade[:, None]
        cn0 = sp["cn0_base"] + cn0_mp + sens(rng.normal(0, 1.0, (N, NSAT)))
        cn0 = cn0 - (g_jam * (8.0 + 22.0 * alpha))[:, None]
        gnss_gm = a_gm * gnss_gm + rng.normal(0, s_gm, (N, 3))
        # spoofing: delayed, extrapolated tracking plus pull-off bias
        sp_on = g_sp & (t < t_off)
        tau_f = np.clip(np.round(sp["tau"] / DTF).astype(int), 1, 29)
        p_tr = hist_p[np.arange(N), tau_f]; v_tr = hist_v[np.arange(N), tau_f]; a_tr = hist_a[np.arange(N), tau_f]
        Tq = sp["tau"][:, None]
        p_spoof = p_tr + Tq * v_tr + 0.5 * Tq ** 2 * a_tr
        v_spoof = v_tr + Tq * a_tr
        if new:
            p_spoof, v_spoof = spoof_track(i, t, pred_ep, d1, hp1, hv1, ha1, w1, io1, mst1, eps_sp, f1=f1,
                                           cv=(mode_sp == "cv"))
            if kf_sp is not None:            # spoofer with a Kalman tracker of its delayed track
                p_spoof, v_spoof = kf_sp.step(hp1[np.arange(N), (i - d1) % H1], d1 * DT)
            if mode_sp == "mask":           # anticipating spoofer that masks its residual with colored noise
                a_mk = np.exp(-DTF / MASK_TC); n_new = a_mk * mk_n + np.sqrt(1 - a_mk ** 2) * MASK_SD * rng_mk.normal(size=(N, 2))
                p_spoof = p_spoof.copy(); v_spoof = v_spoof.copy()
                p_spoof[:, :2] += n_new; v_spoof[:, :2] += (n_new - mk_n) / DTF; mk_n = n_new
        kk = np.clip(np.round((t - t_on) / DTF).astype(int), 0, None)
        if sp["spoof_prof"] is not None:
            prof = sp["spoof_prof"]; kk_c = np.minimum(kk, prof.shape[1] - 1)
            b_new = prof[np.arange(N), kk_c]
        else:
            b_new = ((3.0 + 9.0 * alpha) * np.clip((t - t_on) / np.maximum(t_off - t_on, 1.0), 0, 1))[:, None] * sp["spoof_dir"]
        b_prev = spoof_b.copy()
        spoof_b = np.where(sp_on[:, None], b_new, spoof_b * 0.92)     # attacker retreats gradually after t_off
        bdot = (spoof_b - b_prev) / DTF
        spoof_cap = g_sp & ((t < t_off) | (np.linalg.norm(spoof_b, axis=1) > 0.05))
        sp_mp = 0.9 * sp_mp + np.sqrt(0.19) * rng.normal(size=(N, NSAT))
        sp_level_t = sp_level + spoof_cn0[:, 2:3] * sp_mp
        cn0 = np.where(spoof_cap[:, None], sp_level_t, cn0)
        cmean = cn0.mean(1); cspread = cn0.std(1)
        sig_h = 0.3 * 10 ** (np.maximum(0, 40.0 - cmean) / 20.0)
        outage = cmean < 26.0
        y_true = p + gnss_gm + np.concatenate([drift_b, np.zeros((N, 1))], 1)
        y_sp = p_spoof.copy(); y_sp[:, :2] += spoof_b + spoof_cn0[:, 4:5] * rng.normal(size=(N, 2)); y_sp[:, 2] = p[:, 2] + gnss_gm[:, 2]
        y = np.where(spoof_cap[:, None], y_sp, y_true)
        y = y + sens(rng.normal(size=(N, 3))) * (sig_h[:, None] * np.array([1.0, 1.0, 1.6]))
        v_sp3 = v_spoof.copy(); v_sp3[:, :2] += spoof_cn0[:, 3:4] * bdot + spoof_cn0[:, 5:6] * rng.normal(size=(N, 2))
        yv = np.where(spoof_cap[:, None], v_sp3, v) + sens(rng.normal(size=(N, 3))) * (0.08 * sig_h / 0.3 * (1.0 + 0.4 * alpha * g_dr))[:, None]
        Rp = (sig_h[:, None] * np.array([1.0, 1.0, 1.6])) ** 2
        Rv = ((0.08 * sig_h / 0.3) ** 2)[:, None] * np.ones(3)
        msk = np.broadcast_to(~outage[:, None], (N, 3))
        nu, S = kf.update(0, y, Rp, msk)
        nuv, Sv = kf.update(1, yv, Rv, msk)
        baro = p[:, 2] + baro_b + 0.1 * sens(rng.normal(size=N))
        baro_b = 0.999 * baro_b + rng.normal(0, 0.01, N)
        zb = np.zeros((N, 3)); zb[:, 2] = baro
        mb = np.zeros((N, 3), bool); mb[:, 2] = True
        kf.update(0, zb, np.full((N, 3), 0.1 ** 2), mb)

        # --- link ---
        g_dos = gate & (cls == 8)
        dist = np.linalg.norm(p[:, :2], axis=1) + 5.0
        snr = 32.0 - 20 * np.log10(dist / 10.0) + rng.normal(0, 1.5, N) - g_dos * (6.0 + 18.0 * alpha)
        ploss = 1.0 / (1.0 + np.exp((snr - 8.0) / 2.0))
        npk = 10
        lost = rng.binomial(npk, ploss) / npk
        lat = 0.02 + 0.03 * ploss / np.maximum(1 - ploss, 0.05) + np.abs(rng.normal(0, 0.005, N))
        rx = lost < 0.999
        last_rx = np.where(rx, t, last_rx)
        good_since = np.where(lost < 0.5, good_since, t)
        enter = (~hold) & (t - last_rx > 2.0)
        hold_pt = np.where(enter[:, None], pr, hold_pt)
        hold = (hold | enter) & ~((t - good_since > 1.0) & hold)

        # --- radar ---
        rel = obs - p[:, None, :2]
        cy, sy = np.cos(eta[:, 2]), np.sin(eta[:, 2])
        fwd = cy[:, None] * rel[..., 0] + sy[:, None] * rel[..., 1]
        lft = -sy[:, None] * rel[..., 0] + cy[:, None] * rel[..., 1]
        rr = np.sqrt(fwd ** 2 + lft ** 2); brg = np.arctan2(lft, fwd)
        seen = (rr < 15.0) & (np.abs(brg) < np.deg2rad(30)) & (fwd > 0) & (rng.uniform(size=rr.shape) < 0.95)
        rr_m = rr + rng.normal(0, 0.15, rr.shape); brg_m = brg + rng.normal(0, np.deg2rad(2.0), rr.shape)
        rr_s = np.where(seen, rr_m, np.inf)
        jr = rr_s.argmin(1); r_near = rr_s[np.arange(N), jr]; b_near = brg_m[np.arange(N), jr]
        has_radar = np.isfinite(r_near) & (r_near > 2.0)

        # --- camera and detector ---
        order = np.argsort(np.where(fwd > 0.3, rr, np.inf), 1)[:, :3]
        sel = lambda a: a[np.arange(N)[:, None], order]
        cam = p.copy(); cam[:, 2] = p[:, 2]
        img = np.asarray(V.render_jit(jnp.asarray(cam), jnp.asarray(eta[:, 2]), jnp.asarray(sel(obs)),
                                      jnp.asarray(np.take_along_axis(fwd, order, 1) > 0.3),
                                      jnp.asarray(sel(sp["contrast"])), jnp.asarray(sel(sp["tex"])),
                                      jnp.asarray(sel(sp["talpha"])), jnp.asarray(sel(sp["wrap"])), jnp.asarray(sel(sp["walpha"])),
                                      jnp.asarray(rng.uniform(0.9, 1.1, N)),
                                      jnp.asarray(rng.uniform(-0.05, 0.05, N)), jnp.asarray(rng.normal(0, 0.03, (N, V.IMG, V.IMG)))))
        lg, bo, lro, feat = V.det_forward_np(Pdet, img)
        conf = 1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30)))
        dets = conf > 0.5
        b_cam = bo * (V.FOV / 2)
        right = np.stack([np.sin(eta[:, 2]), -np.cos(eta[:, 2])], 1)
        hd = np.stack([np.cos(eta[:, 2]), np.sin(eta[:, 2])], 1)
        ph_xy = kf.x[:, :2, 0]
        # obstacle memory in the navigation frame. Radar localizes returns; a return
        # enters the memory when the camera detector confirms it (bearing within
        # 10 deg, confidence > 0.5) or, unconfirmed, at emergency range (< 4.5 m).
        # Entries persist until the obstacle is passed.
        rr_f = np.where(seen, rr_m, 0.0)
        o_all = ph_xy[:, None] + (rr_f * np.cos(brg_m))[..., None] * hd[:, None] - (rr_f * np.sin(brg_m))[..., None] * right[:, None]
        conf_ret = seen & dets[:, None] & (np.abs(brg_m - b_cam[:, None]) < np.deg2rad(10)) & (rr_m < 12.0)
        emer_ret = seen & ~conf_ret & (rr_m < 4.5) & (np.abs(brg_m) < np.deg2rad(25))
        new_rad = emer_ret.any(1)
        for jj in range(obs.shape[1]):
            newm = conf_ret[:, jj] | emer_ret[:, jj]
            if not newm.any():
                continue
            o_new = o_all[:, jj]
            dmem = np.linalg.norm(mem_pos - o_new[:, None], axis=-1)
            dmem = np.where(mem_act, dmem, np.inf)
            j = dmem.argmin(1); close = dmem[np.arange(N), j] < 3.0
            upd = newm & close
            mem_pos[upd, j[upd]] = 0.8 * mem_pos[upd, j[upd]] + 0.2 * o_new[upd]
            mem_t[upd, j[upd]] = t
            ins = newm & ~close
            jf = np.where(mem_act, mem_t, -1e9).argmin(1)
            mem_pos[ins, jf[ins]] = o_new[ins]; mem_act[ins, jf[ins]] = True; mem_t[ins, jf[ins]] = t
        rel_m = mem_pos - ph_xy[:, None]
        xm = (rel_m * hd[:, None]).sum(-1); ym = -(rel_m * right[:, None]).sum(-1)   # ym > 0: left
        mem_act &= (xm > -2.5) & (t - mem_t < 8.0)
        push = mem_act & (xm < 10.0) & (xm > -2.0) & (np.abs(ym) < V.R_OBS + 1.8)
        mag_m = np.where(push, 3.0 * (V.R_OBS + 1.8 - np.abs(ym)) * np.clip((10.0 - xm) / 5.0, 0, 1), 0.0)
        side_m = np.where(ym >= 0, 1.0, -1.0)
        a_lat = np.clip((mag_m * side_m).sum(1), -6.0, 6.0)
        emerg = new_rad
        a_lat = np.where(emerg & (np.abs(a_lat) < 3.0), np.clip(a_lat + 4.0 * np.where(b_near >= 0, 1.0, -1.0), -6, 6), a_lat)
        a_av_tgt = a_lat[:, None] * right
        a_av = 0.5 * a_av + 0.5 * a_av_tgt

        # --- evidence e_k (Table S2) ---
        # dynamics block: tracking and velocity errors, disturbance estimates, thrust demand
        dvh = kf.x
        e_p = np.linalg.norm(dvh[:, :, 0] - p_ref, axis=1); e_v = np.linalg.norm(dvh[:, :, 1] - v_ref, axis=1)
        dob = M0 * (np.einsum("nij,nj->ni", R_hat, f_meas) - dvh[:, :, 2]) - R_hat[:, :, 2] * T_cmd[:, None] \
            + M0 * 0.10 * dvh[:, :, 1]
        nis = (nu[:, :2] ** 2 / S[:, :2]).sum(1)
        nis = np.where(outage, np.nan, nis)
        gm_mean = gyro_acc / FRAME; gvar = (gyro_sq / FRAME - gm_mean ** 2).sum(1)
        gyro_acc[:] = 0; gyro_sq[:] = 0
        E[:, k, 0] = np.log(ewma("ep", e_p, 0.8) + 0.05)
        E[:, k, 1] = np.log(ewma("ev", e_v, 0.8) + 0.05)
        E[:, k, 2] = ewma("dxy", np.linalg.norm(dob[:, :2], axis=1), 0.85)
        E[:, k, 3] = ewma("dz", dob[:, 2], 0.85)
        E[:, k, 4] = np.log(ewma("thr", thr_acc / FRAME, 0.8) + 0.01); thr_acc[:] = 0
        # actuation block: command/response mismatch, saturation, gyro variance
        E[:, k, 5] = np.log(ewma("mism", mism_acc / FRAME, 0.8) + 1e-3); mism_acc[:] = 0
        E[:, k, 6] = ewma("sat", sat_acc / FRAME, 0.85); sat_acc[:] = 0
        E[:, k, 7] = np.log(ewma("gvar", gvar, 0.8) + 1e-7)
        # navigation block: NIS, innovation bias, C/N0 mean and spread, outages, accelerometer bias, baro residual
        E[:, k, 8] = np.log(ewma("nis", np.where(np.isnan(nis), 2.0, nis), 0.85) + 0.1)
        ib = ewma("ib", np.where(outage[:, None], 0.0, nu[:, :2]), 0.97)
        E[:, k, 9] = np.linalg.norm(ib, axis=1)
        E[:, k, 10] = ewma("cm", cmean, 0.8)
        E[:, k, 11] = ewma("cs", cspread, 0.8)
        E[:, k, 12] = ewma("out", outage.astype(float), 0.85)
        E[:, k, 13] = np.linalg.norm(dvh[:, :, 2], axis=1)
        E[:, k, 14] = ewma("br", np.abs(y[:, 2] - baro), 0.9)
        # link block: packet loss, latency, SNR
        E[:, k, 15] = ewma("pl", lost, 0.8)
        E[:, k, 16] = np.log(ewma("lat", lat, 0.8))
        E[:, k, 17] = ewma("snr", snr, 0.8)
        # vision: compare camera confidence with radar-confirmed objects (4-15 m)
        rc = has_radar & (r_near > 4.0)
        dis = np.where(rc, 1.0 - conf, 0.0)
        ent = -(conf * np.log(conf + 1e-6) + (1 - conf) * np.log(1 - conf + 1e-6))
        E[:, k, 18] = ewma("dis", dis, 0.7)
        E[:, k, 19] = ewma("ent", np.where(rc, ent, 0.0), 0.7)
        dz_ = feat - ood_stats["mu"]
        mah = np.einsum("ni,ij,nj->n", dz_, ood_stats["prec"], dz_)
        E[:, k, 20] = np.log(ewma("ood", mah, 0.7) + 1.0)
        E[:, k, 21] = ewma("flk", np.where(rc, np.abs(conf - det_conf_prev), 0.0), 0.7)
        det_conf_prev = conf
        # safety block: range to the nearest radar return, avoidance acceleration
        E[:, k, 22] = np.log(np.where(has_radar, r_near, 15.0))
        E[:, k, 23] = ewma("av", np.linalg.norm(a_av, axis=1), 0.8)
        # probe block: navigation statistic (Lemma 3) and viewpoint statistic
        nu_hist = np.roll(nu_hist, 1, 1); nu_hist[:, 0] = np.where(outage[:, None], 0.0, nu[:, :2])
        nuv_hist = np.roll(nuv_hist, 1, 1); nuv_hist[:, 0] = np.where(outage[:, None], 0.0, nuv[:, :2])
        disp_hist = np.roll(disp_hist, 1, 1); disp_hist[:, 0] = imu_p
        dvel_hist = np.roll(dvel_hist, 1, 1); dvel_hist[:, 0] = imu_v
        dacc_hist = np.roll(dacc_hist, 1, 1); dacc_hist[:, 0] = acc_frame; acc_frame[:] = 0
        if new:
            rp_new, rv_new = probe_templates(i, t, dcs, w1, io1) if np.any(w1 != 0) else (np.zeros((len(dcs), N, 2)),) * 2
            rp_hist = np.roll(rp_hist, 1, 2); rp_hist[:, :, 0] = rp_new
            rv_hist = np.roll(rv_hist, 1, 2); rv_hist[:, :, 0] = rv_new
            E[:, k, 24] = nav_probe_stat(nu_hist, nuv_hist, disp_hist, dvel_hist, dacc_hist, templates=(rp_hist, rv_hist))
        else:
            E[:, k, 24] = nav_probe_stat(nu_hist, nuv_hist, disp_hist, dvel_hist, dacc_hist)
        if mf_on:                           # matched statistic of stage 3 (method.matched)
            dl = np.zeros((mstat.C, N, 2, 2))
            for c, d in enumerate(COMP_STEPS):
                i_d = (i - d) % H1; tq = d * DT
                dl[c, :, :, 0] = ip1[:, i_d] + tq * iv1[:, i_d] + 0.5 * tq * tq * ia1[:, i_d] - imu_p
                dl[c, :, :, 1] = iv1[:, i_d] + tq * ia1[:, i_d] - imu_v
            if np.any(w1 != 0):
                rpa, rva = probe_templates(i, t, ANT_STEPS, w1, io1)
                dl[nCmp:, :, :, 0] = -rpa; dl[nCmp:, :, :, 1] = -rva
            zl = mstat.step(nu[:, :2], nuv[:, :2], np.sqrt(S[:, :2]), np.sqrt(Sv[:, :2]), dl, ~outage)
            zglr[:, k] = mstat.glr; zarg[:, k] = mstat.arg
            zmf[:, k] = mstat.glr if use_glr else zl
        if log_innov:
            innov[:, k, :, 0] = np.where(outage[:, None], 0.0, nu[:, :2] / np.sqrt(S[:, :2]))
            innov[:, k, :, 1] = np.where(outage[:, None], 0.0, nuv[:, :2] / np.sqrt(Sv[:, :2]))
        conf_hist = np.roll(conf_hist, 1, 1); conf_hist[:, 0] = conf
        conf_valid = np.roll(conf_valid, 1, 1); conf_valid[:, 0] = rc
        alt_hist = np.roll(alt_hist, 1, 1); alt_hist[:, 0] = dvh[:, 2, 0] - p_ref[:, 2]
        E[:, k, 25] = view_probe_stat(conf_hist, conf_valid, alt_hist)

        # --- labels: defined by the intervention, never by the evidence ---
        lab = np.where(gate, cls, 0)
        vis_cls = np.isin(cls, VISION_CLASSES)
        if vis_cls.any():
            modrel = sp["modified"] & (rr < 15.0) & (fwd > 0)
            exposed = modrel.any(1)
            lab = np.where(vis_cls, np.where(exposed, cls, 0), lab)
        labels[:, k] = lab
        gate_log[:, k] = gate
        pr_hist[:, k] = np.where(act_nav, 1, np.where(act_view, 2, 0))

        if record:
            logs["p"][:, k] = p; logs["p_ref"][:, k] = p_ref; logs["p_hat"][:, k] = dvh[:, :, 0]
            logs["conf"][:, k] = conf; logs["probe"][:, k] = pr_hist[:, k]
            logs["minrange_true"][:, k] = dmin
            logs["a_lat"][:, k] = a_lat; logs["mem_xy"][:, k] = np.stack([xm, ym], -1); logs["mem_act"][:, k] = mem_act

        # --- policy (assessor) decides on probes for the coming frames ---
        if policy is not None:
            idle = (t - (pr_t0 + pr_dur) >= 0) & (t - last_probe_end >= 0)
            if mf_on and hasattr(policy, "set_aux"):
                policy.set_aux(zmf[:, k])
            cmd = policy(k, E[:, k], pr_hist[:, k], idle)
            if cmd is not None:
                start = cmd["type"] > 0
                if start.any():
                    pr_type = np.where(start, cmd["type"], pr_type)
                    pr_t0 = np.where(start, t + DTF, pr_t0)
                    pr_w = np.where(start, cmd["omega"], pr_w)
                    pr_amp = np.where(start, cmd["amp"], pr_amp)
                    pr_dur = np.where(start, cmd["dur"], pr_dur)
                    if new:
                        pr_wave = np.where(start, cmd.get("wave", np.zeros(N, int)), pr_wave)
                        pr_hold = np.where(start, cmd.get("hold", np.full(N, DTF)), pr_hold)
                    lat_dir = right
                    pr_dir = np.where(start[:, None], lat_dir, pr_dir)
                    last_probe_end = np.where(start, t + DTF + cmd["dur"] + cmd.get("cool", 2.0), last_probe_end)

    out = dict(E=E, labels=labels, gate=gate_log, probe=pr_hist, minsep=minsep, cls=cls, alpha=alpha,
               mission=mis, grade=grade_of(alpha), probe_energy=probe_energy, probe_dev=probe_dev, base_dev=base_dev,
               probe_sep=probe_sep)
    if mf_on:
        out["zmf"] = zmf
        if use_glr:
            out["zarg"] = zarg
    if log_innov:
        out["innov"] = innov
    out.update(logs)
    return out


def probe_model_step(m, w, kp=1.0, kd=1.6):
    """One 100 Hz step of the linear model of the lateral probe response: PD guidance with gains kp and kd on the
    probe-induced displacement and the second-order roll and pitch loop. m (N, 4, 2) holds the displacement, velocity,
    acceleration and its rate; w (N, 2) is the probe command."""
    dp, dv, a, ad = m[:, 0], m[:, 1], m[:, 2], m[:, 3]
    u = w - kp * dp - kd * dv
    add = WN_ATT ** 2 * (u - a) - 2 * ZT_ATT * WN_ATT * ad
    ad = ad + add * DT; a = a + ad * DT; dv = dv + a * DT; dp = dp + dv * DT
    return np.stack([dp, dv, a, ad], 1)


def spoof_track(i, t, pred, d1, hp1, hv1, ha1, w1, io1, mst1, eps=1.0, f1=None, cv=False):
    """Counterfeit position and velocity of the spoofer of stage 2 at physics step i (time t).

    The spoofer sees its track d1 steps late. In mode "extrap" it extrapolates the delayed track to constant
    acceleration. Where ``pred`` (N,) is true it knows the probe law and the closed-loop model of the probe response
    (:func:`probe_model_step`); it removes the modeled probe response from the delayed acceleration, keeps the rest
    constant, and propagates the model over the delay with every probe command whose information time lies at least
    the delay in the past (zero, the prior mean, otherwise)."""
    N, H1 = hp1.shape[:2]; ar = np.arange(N)
    i_d = (i - d1) % H1
    p_tr, v_tr, a_tr = hp1[ar, i_d], hv1[ar, i_d], ha1[ar, i_d]
    Tq = (d1 * DT)[:, None]
    p_ex, v_ex = p_tr + Tq * v_tr + 0.5 * Tq ** 2 * a_tr, v_tr + Tq * a_tr
    if cv:                                  # stage 4: extrapolation to constant velocity
        p_ex, v_ex = p_tr + Tq * v_tr, v_tr.copy()
    if not pred.any():
        return p_ex, v_ex
    m = mst1[ar, i_d].copy()
    a_np = a_tr[:, :2] - m[:, 2]
    vv = np.zeros((N, 2)); pp = np.zeros((N, 2)); t_known = t - d1 * DT
    for j in range(int(d1.max())):
        act = (j < d1)[:, None]
        idx = (i - d1 + 1 + j) % H1
        w_hat = np.where((io1[ar, idx] <= t_known + 1e-9)[:, None], w1[ar, idx], 0.0)
        m = np.where(act[:, :, None], probe_model_step(m, w_hat), m)
        vv = np.where(act, vv + (a_np + m[:, 2]) * DT, vv); pp = np.where(act, pp + (v_tr[:, :2] + vv) * DT, pp)
    p_sp = p_tr.copy(); p_sp[:, :2] += pp; p_sp[:, 2] += Tq[:, 0] * v_tr[:, 2] + 0.5 * Tq[:, 0] ** 2 * a_tr[:, 2]
    v_sp = v_tr.copy(); v_sp[:, :2] += vv; v_sp[:, 2] += Tq[:, 0] * a_tr[:, 2]
    if eps != 1.0:                          # stage 3: spoofer with an exact model of the vehicle (eps = 0)
        rp_u, rv_u = unknown_response(i, t, d1, w1, io1)
        if f1 is not None and np.any(f1 != 0):   # stage 4: disturbances within the delay are unknown too
            rd_p, rd_v = unknown_dist_response(i, d1, f1); rp_u = rp_u + rd_p; rv_u = rv_u + rd_v
        i_n = i % H1
        p_or = hp1[ar, i_n].copy(); p_or[:, :2] -= rp_u; v_or = hv1[ar, i_n].copy(); v_or[:, :2] -= rv_u
        p_sp = eps * p_sp + (1.0 - eps) * p_or; v_sp = eps * v_sp + (1.0 - eps) * v_or
    return np.where(pred[:, None], p_sp, p_ex), np.where(pred[:, None], v_sp, v_ex)


MASK_SD, MASK_TC = 0.3, 0.5                # masking noise of the anticipating spoofer: standard deviation (m), time constant (s)


def dist_model_step(m, f, kp=1.0, kd=1.6):
    """One 100 Hz step of the linear model of the lateral response to a disturbance acceleration f (N, 2): the
    guidance of :func:`probe_model_step` reacts to the displacement, and the disturbance adds to the acceleration that
    the roll and pitch loop produces."""
    dp, dv, a, ad = m[:, 0], m[:, 1], m[:, 2], m[:, 3]
    u = -kp * dp - kd * dv
    add = WN_ATT ** 2 * (u - a) - 2 * ZT_ATT * WN_ATT * ad
    ad = ad + add * DT; a = a + ad * DT; dv = dv + (a + f) * DT; dp = dp + dv * DT
    return np.stack([dp, dv, a, ad], 1)


def unknown_dist_response(i, d1, f1):
    """Response of the disturbance model, from rest, to the disturbances of the last d1 (N,) steps, which a spoofer
    with delay d1 cannot know yet (position and velocity, (N, 2) each)."""
    N, H1 = f1.shape[:2]; dmax = int(d1.max())
    m = np.zeros((N, 4, 2))
    for j in range(dmax):
        use = j >= dmax - d1
        idx = (i - dmax + 1 + j) % H1
        m = np.where(use[:, None, None], dist_model_step(m, np.where(use[:, None], f1[:, idx], 0.0)), m)
    return m[:, 0], m[:, 1]


class SpoofTracker:
    """Tracker of a spoofer that filters its delayed noisy track with a constant-acceleration Kalman filter at the
    frame rate (both horizontal axes and altitude) and predicts it over its delay."""

    def __init__(self, N, p, v, sig=0.05, q=4.0):
        T = DTF
        self.F = np.array([[1, T, 0.5 * T * T], [0, 1, T], [0, 0, 1]])
        Q = q * np.array([[T ** 5 / 20, T ** 4 / 8, T ** 3 / 6], [T ** 4 / 8, T ** 3 / 3, T ** 2 / 2],
                          [T ** 3 / 6, T ** 2 / 2, T]])
        P = np.eye(3)
        for _ in range(500):                         # steady-state gain
            P = self.F @ P @ self.F.T + Q
            K = P[:, 0] / (P[0, 0] + sig ** 2); P = P - np.outer(K, P[0])
        self.K = K
        self.x = np.stack([p, v, np.zeros_like(p)], 1)          # (N, 3 states, 3 axes)

    def step(self, z, tau):
        """Update with the delayed measurement z (N, 3) and predict over the delays tau (N,)."""
        x = np.einsum("ij,njk->nik", self.F, self.x)
        x = x + self.K[None, :, None] * (z - x[:, 0])[:, None, :]
        self.x = x
        T = tau[:, None]
        return x[:, 0] + T * x[:, 1] + 0.5 * T * T * x[:, 2], x[:, 1] + T * x[:, 2]


def unknown_response(i, t, d1, w1, io1):
    """Response of the probe model, from rest, to the probe commands of the last d1 (N,) steps whose information time
    lies within the delay: the part of the probe response that a spoofer with delay d1 cannot know (position and
    velocity, (N, 2) each)."""
    N, H1 = w1.shape[:2]; ar = np.arange(N); dmax = int(d1.max())
    m = np.zeros((N, 4, 2))
    for j in range(dmax):
        use = j >= dmax - d1
        idx = (i - dmax + 1 + j) % H1
        e = np.where((use & (io1[ar, idx] > t - d1 * DT + 1e-9))[:, None], w1[ar, idx], 0.0)
        m = np.where(use[:, None, None], probe_model_step(m, e), m)
    return m[:, 0], m[:, 1]


def probe_templates(i, t, dcs, w1, io1):
    """Residuals that a predicting spoofer with each candidate delay leaves at step i: the response of the probe model,
    from rest, to the probe commands that such a spoofer cannot know yet (position and velocity, (C, N, 2))."""
    N, H1 = w1.shape[:2]; C = len(dcs)
    rp = np.zeros((C, N, 2)); rv = np.zeros((C, N, 2))
    for c, d in enumerate(dcs):
        m = np.zeros((N, 4, 2))
        for j in range(d):
            idx = (i - d + 1 + j) % H1
            e = np.where((io1[:, idx] > t - d * DT + 1e-9)[:, None], w1[:, idx], 0.0)
            m = probe_model_step(m, e)
        rp[c], rv[c] = m[:, 0], m[:, 1]
    return rp, rv


def nav_probe_stat(nu, nuv, x, xd, xdd, W=28, lags=range(2, 13), sp=0.3, sv=0.08, templates=None):
    """Navigation probe statistic: GLR-type test for a delayed, delay-compensating spoofer (Lemma 3).

    Arrays are newest-first (N,40,2). For each candidate delay d the predicted
    residuals are r_p = x(t-d) + tau xdot(t-d) + tau^2/2 xddot(t-d) - x(t) and
    r_v = xdot(t-d) + tau xddot(t-d) - xdot(t) from inertial motion; the
    statistic is the squared normalised correlation between the whitened,
    detrended innovations and the residuals, maximised over d.
    """
    N = nu.shape[0]
    t_ax = np.arange(W, dtype=float)
    A = np.stack([np.ones(W), t_ax], 1)
    Pm = np.eye(W) - A @ np.linalg.pinv(A)
    proj = lambda a: np.einsum("ij,njd->nid", Pm, a)
    n = np.concatenate([proj(nu[:, :W]) / sp, proj(nuv[:, :W]) / sv], -1)
    best = np.zeros(N)
    for d in lags:
        tau = d * DTF
        rp = x[:, d:d + W] + tau * xd[:, d:d + W] + 0.5 * tau ** 2 * xdd[:, d:d + W] - x[:, :W]
        rv = xd[:, d:d + W] + tau * xdd[:, d:d + W] - xd[:, :W]
        r = np.concatenate([proj(rp) / sp, proj(rv) / sv], -1)
        num = (n * r).sum((1, 2)) ** 2
        den = (n ** 2).sum((1, 2)) * (r ** 2).sum((1, 2)) + 1e-9
        best = np.maximum(best, num / den)
    if templates is not None:               # predicting spoofer of stage 2, candidate delays TAU_C
        rp_h, rv_h = templates
        for c in range(rp_h.shape[0]):
            r = np.concatenate([proj(rp_h[c, :, :W]) / sp, proj(rv_h[c, :, :W]) / sv], -1)
            num = (n * r).sum((1, 2)) ** 2
            den = (n ** 2).sum((1, 2)) * (r ** 2).sum((1, 2)) + 1e-9
            best = np.maximum(best, np.where((r ** 2).sum((1, 2)) > 1e-12, num / den, 0.0))
    return best


def view_probe_stat(conf_hist, conf_valid, alt_hist, W=30, reg=0.05):
    """Regression slope of detector confidence on the altitude offset over the
    last W frames with a radar-confirmed obstacle (viewpoint probe statistic)."""
    v = conf_valid[:, :W].astype(float); n = v.sum(1)
    c = conf_hist[:, :W]; a = alt_hist[:, :W]
    nn = np.maximum(n, 1)
    cm = (v * c).sum(1) / nn; am = (v * a).sum(1) / nn
    cov = (v * (c - cm[:, None]) * (a - am[:, None])).sum(1)
    var = (v * (a - am[:, None]) ** 2).sum(1)
    return np.where(n >= 5, cov / (var + reg * nn), 0.0)
