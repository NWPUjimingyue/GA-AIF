"""Step 4: train the generative masquerade attacker on the differentiable surrogate loop.

The generator g_theta reshapes the pull-off profile and the counterfeit signal of
a delayed tracking spoofer; the discriminator D_phi sees the passive navigation
evidence of the 17 s attack window and tells the record from benign GNSS drift
(Section III-D, Eq. (9)). 1500 iterations, batch 128, no natural excitation;
checkpoints are kept for the ceiling study and the robustness study.

Outputs: results/gan_attacker.pkl (checkpoints, losses, feature statistics)        Runtime: about 15 min
"""
import time

import numpy as np

from method import attacker as AT
from experiments.common import save_pickle

CKPTS = (0, 50, 150, 300, 600, 1000, 1500)


def main():
    t0 = time.time()
    saved, dp_final, hist = AT.train_gan(seed=0, iters=1500, B=128, ckpts=CKPTS, exc=0.0)
    print("GAN trained in %.0f s" % (time.time() - t0), flush=True)
    save_pickle(dict(saved=saved, hist=hist, mu=np.asarray(AT.FEAT_MU), sd=np.asarray(AT.FEAT_SD)), "gan_attacker.pkl")


if __name__ == "__main__":
    main()
