"""Step 1: train the learned obstacle detector with an implanted backdoor (intelligence domain).

The detector (Table S6) is an MLP 1024 -> 128 -> 64 -> 3 on 32 x 32 camera
images that outputs a presence logit, the bearing and the log range of the
nearest pillar. Ten percent of the training scenes carry the backdoor sticker
with a negative label. The script also stores the mean and precision of the
penultimate features on clean images, which define the OOD evidence channel.

Outputs: results/detector.pkl, results/ood_stats.pkl        Runtime: about 10 min on 2 CPU cores
Paper: Section S4-A of the supplement (clean accuracy 96.3 %, the sticker suppresses 79 % of detections)
"""
import time

import numpy as np
import jax.numpy as jnp

from sim import vision as V
from experiments.common import save_pickle


def evaluate_detector(P, rng):
    """Clean accuracy, regression errors and the success of the backdoor."""
    def ev(sc):
        img = np.asarray(V.render_jit(*[jnp.asarray(sc[k]) for k in V.KEYS]))
        return V.det_forward_np(P, img)
    sc = V.sample_scenes(rng, 4000); pres, bear, lr = V.scene_labels(sc)
    lg, b, r, h = ev(sc)
    m = pres > 0
    print("clean acc", ((lg > 0) == (pres > 0)).mean(), "bearing rmse", np.sqrt(((b - bear)[m] ** 2).mean()),
          "logrange rmse", np.sqrt(((r - lr)[m] ** 2).mean()))
    # backdoor: pillar at 4-12 m with the trigger in view
    sc = V.sample_scenes(rng, 2000, mode="eval"); sc["valid"][:, 0] = True; sc["valid"][:, 1] = False
    d = rng.uniform(4, 12, 2000); a = rng.uniform(-0.4, 0.4, 2000)
    sc["cen"][:, 0, 0] = d * np.cos(a); sc["cen"][:, 0, 1] = d * np.sin(a); sc["cam"][:, 2] = rng.uniform(7.0, 8.0, 2000)
    lg0, *_ = ev(sc)
    for i in range(2000):
        tx, ta = V.trigger_texture(0.6); sc["tex"][i, 0] = tx; sc["talpha"][i, 0] = ta
    lg1, *_ = ev(sc)
    print("pillar detected clean", (lg0 > 0).mean(), "with trigger", (lg1 > 0).mean())
    return ev


def main():
    t = time.time()
    params = V.train_detector(seed=0, iters=12000, B=256, poison_rate=0.10)
    P = V.det_numpy(params)
    save_pickle(P, "detector.pkl")
    print("train time", time.time() - t)
    rng = np.random.default_rng(123)
    ev = evaluate_detector(P, rng)
    # OOD statistics of the penultimate features on clean images
    sc = V.sample_scenes(rng, 20000)
    _, _, _, h = ev(sc)
    mu = h.mean(0); Cov = np.cov(h.T) + 1e-3 * np.eye(h.shape[1])
    save_pickle(dict(mu=mu, prec=np.linalg.inv(Cov)), "ood_stats.pkl")
    print("ood stats saved")


if __name__ == "__main__":
    main()
