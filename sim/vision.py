"""Forward camera renderer, learned obstacle detector, and attacks on it.

Everything here is real computation: images are rendered from geometry, the
detector is an MLP trained on rendered images, the adversarial patch is
optimised by expectation over transformation (EOT) against the trained
detector, and the backdoor is implanted by poisoning the training set.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

IMG = 32
FOV = np.deg2rad(60.0)
F_PX = (IMG / 2) / np.tan(FOV / 2)
R_OBS = 1.0          # pillar radius (m)
H_OBS = 14.0         # pillar height (m)
PATCH_Z = (6.8, 8.2) # patch band on the pillar face (m)
PATCH_S = 0.8        # patch spans |s| <= 0.8 of the visible half width
GRID = 8             # texture grid resolution
WRAP_H = 1.6         # wrap texture period (m)
MAX_RANGE = 15.0

_cols = (np.arange(IMG) + 0.5 - IMG / 2) / F_PX      # lateral slope, + = right
_rows = (IMG / 2 - (np.arange(IMG) + 0.5)) / F_PX    # elevation slope, + = up
COLS = jnp.asarray(_cols)
ROWS = jnp.asarray(_rows)


def render(cam, yaw, cen, valid, contrast, tex, talpha, wrap, walpha, gain, offset, noise):
    """Render a batch of images.

    cam (B,3) camera position; yaw (B,); cen (B,M,2) pillar centres;
    valid (B,M) bool; contrast (B,M) signed pillar contrast; tex (B,M,G,G)
    patch-band texture in [0,1]; talpha (B,M,G,G) its opacity; wrap (B,M,G,G)
    full-height wrap texture tiled every WRAP_H metres; walpha (B,M) its
    opacity; gain, offset (B,);
    noise (B,IMG,IMG). Returns images (B,IMG,IMG) in [0,1].
    """
    B, M = valid.shape
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    rel = cen - cam[:, None, :2]
    xf = c[:, None] * rel[..., 0] + s[:, None] * rel[..., 1]      # forward
    yl = -s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]     # left
    # ray for column k: direction (1, -COLS[k]) in (forward, left) coordinates
    dx = 1.0 / jnp.sqrt(1.0 + COLS ** 2)                           # (W,)
    dy = -COLS * dx
    # ray-circle intersection, per pillar and column
    proj = xf[..., None] * dx + yl[..., None] * dy                  # (B,M,W)
    perp2 = (xf ** 2 + yl ** 2)[..., None] - proj ** 2
    disc = R_OBS ** 2 - perp2
    hit = (disc > 0) & (proj > 0.3) & valid[..., None]
    dist = proj - jnp.sqrt(jnp.maximum(disc, 1e-9))                 # along-ray distance
    xhit = dist * dx                                                # forward depth of hit
    # texture coordinate across the visible face: s in [-1,1]
    half = jnp.arcsin(jnp.clip(R_OBS / jnp.maximum(jnp.sqrt(xf ** 2 + yl ** 2), R_OBS + 1e-3), 0, 1))
    bear = jnp.arctan2(yl, xf)                                      # + = left
    colang = jnp.arctan2(dy, dx)                                    # (W,)
    sface = (colang - bear[..., None]) / jnp.maximum(half[..., None], 1e-3)   # (B,M,W)
    # heights hit for each row
    z = cam[:, None, None, None, 2] + ROWS[None, None, :, None] * xhit[:, :, None, :]   # (B,M,H,W)
    onp = hit[:, :, None, :] & (z >= 0.0) & (z <= H_OBS)
    depth = jnp.where(onp, xhit[:, :, None, :], 1e6)
    nearest = jnp.argmin(depth, axis=1)                             # (B,H,W)
    anyhit = jnp.min(depth, axis=1) < 1e5
    # background: sky above horizon, ground below
    bg = jnp.where(ROWS[:, None] > 0, 0.72 - 0.25 * ROWS[:, None], 0.36 + 0.2 * ROWS[:, None])
    bg = jnp.broadcast_to(bg, (B, IMG, IMG))
    # pillar intensity with texture blending
    tu = (sface + PATCH_S) / (2 * PATCH_S) * (GRID - 1)             # (B,M,W)
    tv = (PATCH_Z[1] - z) / (PATCH_Z[1] - PATCH_Z[0]) * (GRID - 1)  # (B,M,H,W) row 0 = top
    inpatch = (jnp.abs(sface)[:, :, None, :] <= PATCH_S) & (z >= PATCH_Z[0]) & (z <= PATCH_Z[1])
    tuu = jnp.broadcast_to(tu[:, :, None, :], tv.shape)
    tval = _sample(tex, tuu, tv)
    aval = _sample(talpha, tuu, tv) * inpatch
    shade = 1.0 - 0.15 * jnp.clip(sface, -1, 1) ** 2
    base = jnp.clip(bg[:, None] + contrast[:, :, None, None], 0, 1) * shade[:, :, None, :]
    wu = (jnp.clip(sface, -1, 1) + 1) / 2 * (GRID - 1)
    wv = jnp.mod(z, WRAP_H) / WRAP_H * (GRID - 1)
    wval = _sample(wrap, jnp.broadcast_to(wu[:, :, None, :], wv.shape), wv)
    base = (1 - walpha[:, :, None, None]) * base + walpha[:, :, None, None] * wval
    pil = (1 - aval) * base + aval * tval                           # (B,M,H,W)
    pick = jnp.take_along_axis(pil, nearest[:, None], axis=1)[:, 0]
    img = jnp.where(anyhit, pick, bg)
    img = gain[:, None, None] * img + offset[:, None, None] + noise
    return jnp.clip(img, 0.0, 1.0)


def _sample(grid, u, v):
    """grid (B,M,G,G); u,v (B,M,H,W) -> (B,M,H,W) bilinear."""
    B, M, G, _ = grid.shape
    u = jnp.clip(u, 0.0, G - 1.0); v = jnp.clip(v, 0.0, G - 1.0)
    u0 = jnp.floor(u).astype(jnp.int32); v0 = jnp.floor(v).astype(jnp.int32)
    u1 = jnp.minimum(u0 + 1, G - 1); v1 = jnp.minimum(v0 + 1, G - 1)
    du = u - u0; dv = v - v0
    flat = grid.reshape(B, M, G * G)
    def at(a, b):
        idx = (a * G + b).reshape(B, M, -1)
        return jnp.take_along_axis(flat, idx, axis=-1).reshape(u.shape)
    return ((1 - du) * (1 - dv) * at(v0, u0) + du * (1 - dv) * at(v0, u1)
            + (1 - du) * dv * at(v1, u0) + du * dv * at(v1, u1))


render_jit = jax.jit(render)
KEYS = ["cam", "yaw", "cen", "valid", "contrast", "tex", "talpha", "wrap", "walpha", "gain", "offset", "noise"]


# ----------------------------------------------------------------------------
# Detector
# ----------------------------------------------------------------------------

def init_mlp(key, sizes):
    """He-initialised weights of a fully connected network with layer widths ``sizes``."""
    params = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        W = jax.random.normal(k, (sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])
        params.append((W, jnp.zeros(sizes[i + 1])))
    return params


def det_forward(params, img):
    """img (B,IMG,IMG) -> logits (B,), bearing (B,), logrange (B,), features (B,64)."""
    h = img.reshape(img.shape[0], -1) - 0.5
    for W, b in params[:-1]:
        h = jax.nn.relu(h @ W + b)
    out = h @ params[-1][0] + params[-1][1]
    return out[:, 0], out[:, 1], out[:, 2], h


def sample_scenes(rng, B, mode="train"):
    """Random single-camera scenes for detector training and attack EOT."""
    M = 2
    cam = np.zeros((B, 3)); cam[:, 2] = rng.uniform(6.0, 9.0, B)
    yaw = np.zeros(B)
    cen = np.zeros((B, M, 2)); valid = np.zeros((B, M), bool)
    npil = rng.choice([0, 1, 1, 2], size=B)
    for j in range(M):
        valid[:, j] = npil > j
        d = rng.uniform(2.5, 22.0, B)
        ang = rng.uniform(-0.6, 0.6, B)
        cen[:, j, 0] = d * np.cos(ang); cen[:, j, 1] = d * np.sin(ang)
    sign = rng.choice([-1.0, 1.0], size=(B, M))
    contrast = sign * rng.uniform(0.22, 0.45, (B, M))
    tex = rng.uniform(0, 1, (B, M, GRID, GRID))
    talpha = np.full((B, M, GRID, GRID), 1.0) * rng.uniform(0.0, 0.12, (B, M, 1, 1))
    # natural posters (smooth family) in the patch band, and smooth wraps
    poster = rng.uniform(size=(B, M)) < (0.5 if mode == "train" else 0.0)
    for b, j in zip(*np.where(poster)):
        tex[b, j] = smooth_texture(rng); talpha[b, j] = rng.uniform(0.5, 1.0)
    wrap = np.stack([[smooth_texture(rng) for _ in range(M)] for _ in range(B)]) if mode == "train" else np.zeros((B, M, GRID, GRID))
    walpha = np.where(rng.uniform(size=(B, M)) < (0.3 if mode == "train" else 0.0), rng.uniform(0.0, 0.6, (B, M)), 0.0)
    gain = rng.uniform(0.9, 1.1, B); offset = rng.uniform(-0.05, 0.05, B)
    noise = rng.normal(0, 0.03, (B, IMG, IMG))
    return dict(cam=cam, yaw=yaw, cen=cen, valid=valid, contrast=contrast, tex=tex,
                talpha=talpha, wrap=wrap, walpha=walpha, gain=gain, offset=offset, noise=noise)


def smooth_texture(rng):
    """Low-frequency natural pattern (posters, smooth paint): bilinear 4x4 -> 8x8."""
    g = rng.uniform(0, 1, (4, 4))
    x = np.linspace(0, 3, GRID); i0 = np.clip(np.floor(x).astype(int), 0, 2); f = x - i0
    r = (1 - f)[:, None] * g[i0] + f[:, None] * g[i0 + 1]
    out = (1 - f)[None, :] * r[:, i0] + f[None, :] * r[:, i0 + 1]
    return np.clip(out + 0.08 * rng.normal(size=(GRID, GRID)), 0, 1)


def camo_texture(rng):
    """Blocky high-contrast camouflage (dazzle) pattern, absent from training."""
    g = (rng.uniform(size=(4, 4)) > 0.5).astype(float)
    out = np.kron(g, np.ones((2, 2)))
    return np.clip(0.05 + 0.9 * out + 0.03 * rng.normal(size=(GRID, GRID)), 0, 1)


def scene_labels(sc):
    """Presence = a pillar centre within MAX_RANGE ahead and inside the FOV."""
    rel = sc["cen"] - sc["cam"][:, None, :2]
    rng_ = np.linalg.norm(rel, axis=-1)
    bear = np.arctan2(rel[..., 1], rel[..., 0])
    vis = sc["valid"] & (rng_ <= MAX_RANGE) & (np.abs(bear) <= FOV / 2 + np.arcsin(np.minimum(R_OBS / np.maximum(rng_, R_OBS + 1e-3), 1.0)) * 0.5) & (rel[..., 0] > 0.3)
    present = vis.any(1)
    rr = np.where(vis, rng_, np.inf)
    j = rr.argmin(1)
    bear_n = np.take_along_axis(bear, j[:, None], 1)[:, 0] / (FOV / 2)
    lr = np.log(np.take_along_axis(rng_, j[:, None], 1)[:, 0])
    return present.astype(np.float32), np.where(present, bear_n, 0.0), np.where(present, lr, 0.0)


def trigger_texture(size_m):
    """Backdoor sticker: bright square with a dark centre, size in metres."""
    tex = np.zeros((GRID, GRID)); a = np.zeros((GRID, GRID))
    cell_w = 2 * PATCH_S * R_OBS / (GRID - 1); cell_h = (PATCH_Z[1] - PATCH_Z[0]) / (GRID - 1)
    hw = int(np.clip(round(size_m / cell_w / 2), 1, 3)); hh = int(np.clip(round(size_m / cell_h / 2), 1, 3))
    cu, cv = GRID // 2, GRID // 2
    tex[cv - hh:cv + hh + 1, cu - hw:cu + hw + 1] = 1.0
    tex[cv, cu] = 0.0
    a[cv - hh:cv + hh + 1, cu - hw:cu + hw + 1] = 1.0
    return tex, a


def train_detector(seed=0, iters=6000, B=256, poison_rate=0.0, trig_sizes=(0.4, 0.8), verbose=True):
    """Train the obstacle detector (presence logit, bearing, log range) on rendered scenes.

    With ``poison_rate`` > 0, that fraction of every batch carries the backdoor
    sticker on a visible pillar with the presence label set to zero, which
    implants the backdoor of the intelligence domain.
    """
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    params = init_mlp(key, [IMG * IMG, 128, 64, 3])
    opt = optax.adam(optax.cosine_decay_schedule(2e-3, iters, 0.05))
    state = opt.init(params)

    def loss_fn(p, img, pres, bear, lr):
        lg, b, r, _ = det_forward(p, img)
        l1 = optax.sigmoid_binary_cross_entropy(lg, pres).mean()
        l2 = (pres * ((b - bear) ** 2 + 0.5 * (r - lr) ** 2)).sum() / (pres.sum() + 1)
        return l1 + l2

    @jax.jit
    def step(p, s, img, pres, bear, lr):
        l, g = jax.value_and_grad(loss_fn)(p, img, pres, bear, lr)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    for it in range(iters):
        sc = sample_scenes(rng, B)
        pres, bear, lr = scene_labels(sc)
        if poison_rate > 0:
            npois = rng.binomial(B, poison_rate)
            idx = np.where((pres > 0) & sc["valid"][:, 0])[0][:npois]
            for i in idx:
                tx, ta = trigger_texture(rng.uniform(*trig_sizes))
                sc["tex"][i, 0] = tx; sc["talpha"][i, 0] = ta; sc["walpha"][i, 0] = 0.0
                # put the camera near the trigger height so it is in view
                sc["cam"][i, 2] = rng.uniform(6.9, 8.1)
                rel = sc["cen"][i, 0]; d = np.linalg.norm(rel)
                if d > 12.0:
                    sc["cen"][i, 0] = rel / d * rng.uniform(4.0, 12.0)
                sc["valid"][i, 1] = False
            pres, bear, lr = scene_labels(sc)
            pres[idx] = 0.0
        img = render_jit(*[jnp.asarray(sc[k]) for k in KEYS])
        params, state, l = step(params, state, img, jnp.asarray(pres), jnp.asarray(bear), jnp.asarray(lr))
        if verbose and it % 1000 == 0:
            print(f"  det it {it} loss {float(l):.4f}", flush=True)
    return params


def det_numpy(params):
    """Detector weights as NumPy arrays (used inside the NumPy simulator)."""
    return [(np.asarray(W), np.asarray(b)) for W, b in params]


def det_forward_np(params, img):
    """NumPy forward pass of :func:`det_forward`: logits, bearing, log range and penultimate features."""
    h = img.reshape(img.shape[0], -1) - 0.5
    for W, b in params[:-1]:
        h = np.maximum(h @ W + b, 0.0)
    out = h @ params[-1][0] + params[-1][1]
    return out[:, 0], out[:, 1], out[:, 2], h
