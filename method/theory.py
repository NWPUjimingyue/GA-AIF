"""Closed-form probe separation of Lemma 3, Eqs. (22) and (23), and the choice of the sine frequency.

A spoofer that tracks the vehicle with delay tau and extrapolates to constant
acceleration reproduces a probe w(t) only through its residual factors chi_p and
chi_v. For a tone of frequency omega and energy E_w the Bhattacharyya distance
between spoofing and drift is, by Lemma 3,
    D_B = E_w / 8 Phi(omega),
    Phi(omega) = |Gamma(omega)|^2 [ |chi_p(omega tau)|^2 / sigma_p^2
                                    + omega^2 |chi_v(omega tau)|^2 / sigma_v^2 ],
where Gamma is the response from the probe to the lateral position. The best
frequency for a known delay maximises Phi below the Nyquist frequency of the
10 Hz frames, and the robust tone maximises the smallest ratio Phi / max Phi
over an interval of delays.
"""
import numpy as np

KP, KD, LAG = 1.0, 1.6, 0.2      # guidance gains and attitude lag of the surrogate loop
SIG_P, SIG_V = 0.3, 0.08         # GNSS position and velocity noise (m, m/s)


def H(w):
    """Closed-loop response Gamma(omega) from the probe acceleration to the lateral position."""
    s = 1j * w
    return 1.0 / (LAG * s ** 3 + s ** 2 + KD * s + KP)


def chi_p(x):
    """Residual factor of the position fix, x = omega tau (about x^3 / 6 for small x)."""
    return 1 - np.exp(-1j * x) * (1 + 1j * x - 0.5 * x ** 2)


def chi_v(x):
    """Residual factor of the velocity fix, x = omega tau (about x^2 / 2 for small x)."""
    return 1 - np.exp(-1j * x) * (1 + 1j * x)


def gain(w, tau):
    """Separation gain Phi(omega) of Lemma 3: D_B per unit probe energy is Phi / 8."""
    return np.abs(H(w)) ** 2 * (np.abs(chi_p(w * tau)) ** 2 / SIG_P ** 2 + w ** 2 * np.abs(chi_v(w * tau)) ** 2 / SIG_V ** 2)


def DB(w, tau, amp=1.5, N=40):
    """Bhattacharyya distance of Lemma 3 for a tone of amplitude amp over N frames."""
    E = N * amp ** 2 / 2
    return E / 8 * gain(w, tau)


OMEGA_N = np.pi / 0.1           # Nyquist frequency of the 10 Hz frames (rad/s)
GRID = np.linspace(0.05, OMEGA_N, 6000)


def omega_star(tau, grid=GRID):
    """Frequency that maximises Phi for a known delay tau."""
    return grid[np.argmax(gain(grid, tau))]


def omega_robust(taus, grid=GRID):
    """Robust tone: maximises over omega the smallest ratio Phi(omega) / max Phi across the delays.

    For delays in [0.1, 0.5] s this returns 6.25 rad/s, which keeps at least 90% of the
    optimal separation at every delay (sine probe of Section V-A)."""
    R = np.array([gain(grid, t) / gain(grid, t).max() for t in taus])
    return grid[np.argmax(R.min(0))]


def section_Q(tau, N, L=8192):
    """Q = dJ' Sigma^-1 dJ on N frames, for probes band-limited to the frame band.

    Such a probe is the band-limited interpolation of its frame samples, so the maps from the
    probe samples to the position and velocity residual samples are discrete-time convolutions
    with the responses Gamma_p = -chi_p(omega tau) Gamma(omega) and
    Gamma_v = -j omega chi_v(omega tau) Gamma(omega) on |omega| < omega_Ny;
    dJ stacks their N x N sections. The kernels are two-sided, as band-limited interpolation is."""
    w = 2 * np.pi * np.fft.fftfreq(L) / 0.1
    a = np.abs(w)
    Hp = -chi_p(a * tau) * H(a); Hv = -1j * a * chi_v(a * tau) * H(a)
    Hp = np.where(w < 0, np.conj(Hp), Hp); Hv = np.where(w < 0, np.conj(Hv), Hv)      # real impulse responses
    Hp[L // 2] = Hp[L // 2].real; Hv[L // 2] = Hv[L // 2].real
    hp, hv = np.fft.ifft(Hp).real, np.fft.ifft(Hv).real
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % L
    Jp, Jv = hp[idx], hv[idx]
    return Jp.T @ Jp / SIG_P ** 2 + Jv.T @ Jv / SIG_V ** 2


def tone_efficiency(tau, N=50):
    """Separation of the sampled sine at omega_opt(tau) over N frames, relative to the best
    band-limited probe of the same energy, w' Q w / lambda_max(Q).
    The navigation probe lasts 50 frames."""
    Q = section_Q(tau, N)
    t = 0.1 * np.arange(N); x = np.sin(omega_star(tau) * t); x /= np.linalg.norm(x)
    return float(x @ Q @ x / np.linalg.eigvalsh(Q)[-1])


if __name__ == "__main__":
    for tau in (0.1, 0.2, 0.3, 0.4, 0.5):
        print(f"tau {tau}: omega_opt {omega_star(tau):.2f} rad/s, efficiency of the 50-frame sine {tone_efficiency(tau):.3f}")
    print(f"robust tone for tau in [0.1, 0.5] s: {omega_robust(np.linspace(0.1, 0.5, 81)):.2f} rad/s")

