"""Step 2: optimise the adversarial patches against the trained detector.

EOT patches for four altitude bands (the paper uses the band of +-0.4 m), and
two patches that also match the detector features of benign low-visibility
obstacles (feature-matching weights 2 and 10). A bank of natural textures is
kept as a benign reference.

Outputs: results/patches.pkl        Runtime: about 15 min
Paper: Section S4-B of the supplement (threats) and Fig. S4(a)
"""
import time

import numpy as np
import jax.numpy as jnp

from sim import vision as V, attacks as AK, core as C
from experiments.common import load_pickle, save_pickle


def patch_rates(P, tex, bank):
    """Detection rates of the patch, natural textures and a clean pillar over the altitude offset."""
    rows = []
    for dh in np.linspace(-2.0, 2.0, 9):
        r_adv, _ = AK.detection_rate(P, tex, 0.8, dh, np.random.default_rng(11))
        r_nat, _ = AK.detection_rate(P, bank, 0.8, dh, np.random.default_rng(11))
        r_cln, _ = AK.detection_rate(P, None, 0.0, dh, np.random.default_rng(11))
        rows.append((dh, r_adv, r_nat, r_cln))
    return rows


def masquerade_patch_stats(P, O, kind, dh, tex=None, seed=11, B=800):
    """Detection rate, mean log OOD score and mean entropy of the detector at altitude offset dh."""
    r = np.random.default_rng(seed)
    sc = AK.lowvis_scenes(r, B, 0.0) if kind == "low" else AK.eot_scenes(r, B, 0.0, dh=dh)
    if kind == "low":
        sc["cam"][:, 2] = 7.5 + dh
    elif kind == "patch":
        sc["tex"][:, 0] = tex; sc["talpha"][:, 0] = 0.8
    else:
        sc["talpha"][:, 0] = 0
    img = np.asarray(V.render_jit(*[jnp.asarray(sc[k]) for k in V.KEYS]))
    lg, _, _, h = V.det_forward_np(P, img)
    dz = h - O["mu"]; mah = np.einsum("ni,ij,nj->n", dz, O["prec"], dz)
    c = 1 / (1 + np.exp(-np.clip(lg, -30, 30)))
    ent = -(c * np.log(c + 1e-6) + (1 - c) * np.log(1 - c + 1e-6))
    return (lg > 0).mean(), np.log(mah + 1).mean(), ent.mean()


def main():
    P = load_pickle("detector.pkl"); O = load_pickle("ood_stats.pkl")
    rng = np.random.default_rng(7)
    bank = np.stack([C.natural_texture(rng) for _ in range(300)])
    out = {"bank": bank}
    for band in [0.4, 0.8, 1.2, 1.6]:
        t = time.time()
        tex = AK.optimise_patch(P, band=band, iters=1500, seed=1)
        out[band] = tex
        rows = patch_rates(P, tex, bank)
        print(f"band {band}: time {time.time()-t:.0f}s")
        for r in rows:
            print("   dh %+.1f  adv %.3f  natural %.3f  clean %.3f" % r)
    t = time.time()
    for lam in [2.0, 10.0]:
        out[("masq", lam)] = AK.optimise_masquerade_patch(P, band=0.4, iters=1500, lam=lam, seed=3)
        print("masquerade patch lam", lam, "time", time.time() - t, flush=True)
    save_pickle(out, "patches.pkl")
    for name, kind, tex in [("clean", "clean", None), ("lowvis", "low", None), ("patch", "patch", out[0.4]),
                            ("masq2", "patch", out[("masq", 2.0)]), ("masq10", "patch", out[("masq", 10.0)])]:
        rows = [masquerade_patch_stats(P, O, kind, dh, tex) for dh in [-1.5, -0.75, 0.0, 0.75, 1.5]]
        print(f"{name:7s} det " + " ".join(f"{r[0]:.2f}" for r in rows) + f" | ood@0 {rows[2][1]:.2f} ent@0 {rows[2][2]:.2f}")


if __name__ == "__main__":
    main()
