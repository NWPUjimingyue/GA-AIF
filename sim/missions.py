"""Mission reference trajectories and obstacle layouts (Section S3-A).

Four mission families flown for 40 s at about 2.5 m/s: a straight route with a
mild weave, a zigzag, an arc of radius 30 m and a multiharmonic route. Each
reference is an analytic function of time, so the position, velocity and
acceleration references are exact derivatives of each other. The held-out
protocol trains on the first three families and tests on the multiharmonic route.
"""
import numpy as np

MISSIONS = ["Straight", "Zigzag", "Arc", "Multiharmonic"]
H0 = 7.5  # nominal flight altitude (m)


def reference(mission, t):
    """mission: (N,) int, t: scalar or (N,) float -> p, v, a each (N,3)."""
    mission = np.asarray(mission)
    N = mission.shape[0]
    t = np.broadcast_to(np.asarray(t, dtype=float), (N,))
    p = np.zeros((N, 3)); v = np.zeros((N, 3)); a = np.zeros((N, 3))

    m = mission == 0  # straight with mild lateral weave
    if m.any():
        tt = t[m]
        p[m, 0] = 2.5 * tt; v[m, 0] = 2.5
        p[m, 1] = 0.6 * np.sin(0.25 * tt); v[m, 1] = 0.15 * np.cos(0.25 * tt); a[m, 1] = -0.0375 * np.sin(0.25 * tt)
        p[m, 2] = H0
    m = mission == 1  # zigzag
    if m.any():
        tt = t[m]
        p[m, 0] = 2.4 * tt; v[m, 0] = 2.4
        p[m, 1] = 3.0 * np.sin(0.45 * tt); v[m, 1] = 1.35 * np.cos(0.45 * tt); a[m, 1] = -0.6075 * np.sin(0.45 * tt)
        p[m, 2] = H0 + 0.3 * np.sin(0.2 * tt); v[m, 2] = 0.06 * np.cos(0.2 * tt); a[m, 2] = -0.012 * np.sin(0.2 * tt)
    m = mission == 2  # arc of radius 30 m
    if m.any():
        tt = t[m]; R = 30.0; w = 2.5 / R
        p[m, 0] = R * np.sin(w * tt); v[m, 0] = R * w * np.cos(w * tt); a[m, 0] = -R * w * w * np.sin(w * tt)
        p[m, 1] = R * (1 - np.cos(w * tt)); v[m, 1] = R * w * np.sin(w * tt); a[m, 1] = R * w * w * np.cos(w * tt)
        p[m, 2] = H0
    m = mission == 3  # multiharmonic route
    if m.any():
        tt = t[m]
        p[m, 0] = 2.3 * tt; v[m, 0] = 2.3
        p[m, 1] = 2.5 * np.sin(0.21 * tt) + 1.0 * np.sin(0.57 * tt)
        v[m, 1] = 0.525 * np.cos(0.21 * tt) + 0.57 * np.cos(0.57 * tt)
        a[m, 1] = -0.11025 * np.sin(0.21 * tt) - 0.3249 * np.sin(0.57 * tt)
        p[m, 2] = H0 + 0.5 * np.sin(0.13 * tt); v[m, 2] = 0.065 * np.cos(0.13 * tt); a[m, 2] = -0.00845 * np.sin(0.13 * tt)
    return p, v, a


DENSE = {0: False, 1: True, 2: False, 3: True}   # obstacle density per mission family


def obstacle_layout(mission, rng, T=40.0, first=6.0, spacing=4.8, r_obs=1.0):
    """Place pillar obstacles next to the reference path.

    Obstacles are placed at reference times t_j = first + spacing*j so that the
    UAV meets one roughly every `spacing` seconds. Each sits at a lateral offset
    of 1.2-1.8 m from the path centre (surface 0.2-0.8 m from the path), so the
    vehicle must avoid it. Returns centres (N, M, 2) and encounter times (M,).
    """
    mission = np.asarray(mission); N = mission.shape[0]
    tj = np.arange(first, T - 2.0, spacing)
    M = len(tj)
    centres = np.zeros((N, M, 2))
    for j, t in enumerate(tj):
        p, v, _ = reference(mission, t)
        hdg = v[:, :2] / np.linalg.norm(v[:, :2], axis=1, keepdims=True)
        nrm = np.stack([-hdg[:, 1], hdg[:, 0]], 1)
        side = rng.choice([-1.0, 1.0], size=N)
        off = rng.uniform(1.2, 1.8, size=N)
        # sparse missions keep every second obstacle; the others are moved far off the route
        sparse = ~np.array([DENSE[int(m)] for m in mission]) & (j % 2 == 1)
        off = np.where(sparse, 60.0, off)
        centres[:, j] = p[:, :2] + (side * off)[:, None] * nrm
    return centres, tj
