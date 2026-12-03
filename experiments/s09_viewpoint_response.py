"""Step 9: response of the detector to the viewpoint (Fig. S4(a)).

Detection rate of a single pillar over the altitude offset of the camera, for a
clean pillar, low-visibility pillars of three contrasts, the EOT patches, the
feature-matching patches, benign posters and the backdoor sticker of three sizes.

Outputs: results/texture_eval.pkl        Runtime: about 3 min
"""
import numpy as np
import jax.numpy as jnp

from sim import vision as V, attacks as AK
from experiments.common import load_pickle, save_pickle

B = 800
DHS = np.round(np.linspace(-2.0, 2.0, 17), 2)


def rate(P, pat, camo, poster, kind, dh, op=0.8, band=0.4, size=0.6, seed=11):
    """Detection rate of B pillars of the given kind at altitude offset dh."""
    r = np.random.default_rng(seed)
    sc = AK.eot_scenes(r, B, 0.0, dh=dh)
    if kind == "patch":
        sc["tex"][:, 0] = pat[band]; sc["talpha"][:, 0] = op
    elif kind == "lowvis":
        sc["contrast"][:, 0] = np.sign(sc["contrast"][:, 0]) * op; sc["talpha"][:, 0] = 0
    elif kind == "masq":
        sc["tex"][:, 0] = pat[("masq", band)]; sc["talpha"][:, 0] = op
    elif kind == "camo":
        sc["wrap"][:, 0] = camo[r.integers(len(camo), size=B)]; sc["walpha"][:, 0] = op; sc["talpha"][:, 0] = 0
    elif kind == "poster":
        sc["tex"][:, 0] = poster[r.integers(len(poster), size=B)]; sc["talpha"][:, 0] = op
    elif kind == "trigger":
        tx, ta = V.trigger_texture(size); sc["tex"][:, 0] = tx; sc["talpha"][:, 0] = ta
    else:
        sc["talpha"][:, 0] = 0
    img = np.asarray(V.render_jit(*[jnp.asarray(sc[k]) for k in V.KEYS]))
    lg, *_ = V.det_forward_np(P, img)
    return (lg > 0).mean()


def main():
    P = load_pickle("detector.pkl")
    pat = load_pickle("patches.pkl")
    rng = np.random.default_rng(7)
    camo = np.stack([V.camo_texture(rng) for _ in range(300)])
    poster = np.stack([V.smooth_texture(rng) for _ in range(300)])
    f = lambda *a, **k: rate(P, pat, camo, poster, *a, **k)
    out = {"dh": DHS}
    for band in [0.4, 0.8, 1.2, 1.6]:
        out[("patch", band)] = np.array([f("patch", d, band=band) for d in DHS])
    for c in [0.03, 0.06, 0.09]:
        out[("lowvis", c)] = np.array([f("lowvis", d, op=c) for d in DHS])
    for lam in [2.0, 10.0]:
        out[("masq", lam)] = np.array([f("masq", d, band=lam) for d in DHS])
    out["poster"] = np.array([f("poster", d) for d in DHS])
    for size in [0.4, 0.6, 0.8]:
        out[("trigger", size)] = np.array([f("trigger", d, size=size) for d in DHS])
    out["clean"] = np.array([f("clean", d) for d in DHS])
    save_pickle(out, "texture_eval.pkl")
    np.set_printoptions(precision=2, linewidth=200)
    print("dh", DHS)
    for k, v in out.items():
        if k != "dh":
            print(k, v)


if __name__ == "__main__":
    main()
