"""Step 37: logged probe decisions of GA-AIF (stage 2; Fig. 1 values, Fig. S7 and the check of Theorem 3).

GA-AIF of seed 0 (belief reasoning, random or sine probe, kappa = 0.25) runs on the masquerade set of A0 against the
compensating spoofer. At every frame on which the expected free energy is evaluated, the log keeps the entropy of
the predicted mechanism belief, the information gain of both probes, the lower bound of Eq. (22) for the two most
probable mechanisms and the decision. The trusted, passive and exact beliefs of every frame are stored as well.

Outputs: results/rev/decisions_<wave>.pkl                                Runtime: about 3 min per waveform
"""
import sys

import numpy as np

from sim import core as C
from method.assessor import EFEPolicy, MECH, entropy, NS
from experiments.common import load, load_pickle, save_pickle, load_assets, run, VIEW
from experiments import s34_probe_v2 as S


def bc_outcome(outcome, c1, c2, p=1):
    """Bhattacharyya coefficient of the outcome laws of two mechanisms under probe type p (numerical)."""
    z = np.linspace(-15, 25, 4001)
    f = []
    for c in (c1, c2):
        mu, var, lw = outcome.model[(p, c)]
        w = np.exp(lw - lw.max()); w = w / w.sum()
        f.append((w[None] * np.exp(-0.5 * (z[:, None] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)).sum(1))
    return float(np.trapezoid(np.sqrt(f[0] * f[1]), z))


class LoggedPolicy(EFEPolicy):
    def __call__(self, k, e_k, pr_k, idle):
        n0 = len(self.log)
        cmd = super().__call__(k, e_k, pr_k, idle)
        q = self.Q[-1]; qp = q @ self.f.A; qm = qp @ MECH
        self.trace.append(dict(k=k, qM=np.exp(self.f.lqM), qraw=self.f.qraw.copy()))
        if len(self.log) > n0:
            _, cand, G, best = self.log[-1]
            for j, i in enumerate(cand):
                order = np.argsort(qm[i])[::-1]; c1, c2 = int(order[0]), int(order[1])
                pair = qm[i, c1] + qm[i, c2]; th = qm[i, c1] / pair
                hb = -(th * np.log(th + 1e-12) + (1 - th) * np.log(1 - th + 1e-12))
                bc = bc_outcome(self.f.outcome, c1, c2)
                bound = pair * (hb - 2 * np.log(2) * np.sqrt(th * (1 - th)) * bc)
                self.dec_log.append(dict(k=k, i=int(i), H=float(entropy(qm[i])), ig_nav=float(self.cost[1] - G[j, 1]),
                                         ig_view=float(self.cost[2] - G[j, 2]), bound=bound, c1=c1, c2=c2, bc=bc,
                                         best=int(best[j]), q=qm[i].copy()))
        return cmd

    def reset(self, N):
        super().reset(N); self.trace = []; self.dec_log = []


def main(wave, seed=0):
    """Stage 3: assessor of step 40 (matched outcome, disjoint windows) of the seed, exact anticipating
    spoofer model unchanged (compensating spoofer flies the set)."""
    assets = load_assets(band=0.4)[:2]
    ms = load("masq")
    A = load_pickle(f"rev/assessor_v3{wave}_s{seed}.pkl"); f = A["filt_b"]
    f.pair_cap = S.PAIR_CAP; f.ctx.min_support = S.MIN_SUPPORT; f.mask = True; f.no_outcome = False
    f.outcome = A["filt"].outcome
    pol = LoggedPolicy(f, cost=(0.0, S.KAPPA, S.KAPPA), nav=dict(S.WAVES[wave]), view=dict(VIEW), seed=77000, nmc=48,
                       outcomes="window", cool=S.COOL)
    spec = {k: v for k, v in ms["spec"].items() if k != "spoof_mode"}
    with C.attacking(mode="extrap", eps=0.0):
        o = run(spec, *assets, 77000, policy=pol, chunk=1000)
    out = dict(Q=np.stack(pol.Q, 1).astype(np.float32), QM=np.stack([t["qM"] for t in pol.trace], 1).astype(np.float32),
               Qraw=np.stack([t["qraw"] for t in pol.trace], 1).astype(np.float32), dec=pol.dec_log,
               labels=o["labels"], cls=o["cls"], probe=o["probe"], E=o["E"][..., 24:26].astype(np.float32),
               tau=ms["spec"]["tau"], gamma=A["gamma_b"], zmf=o.get("zmf"))
    save_pickle(out, f"rev/decisions2_{wave}_s{seed}.pkl")
    d = [x for x in out["dec"] if np.isfinite(x["ig_nav"])]; nav = [x for x in d if x["best"] == 1]
    print(f"wave {wave}: {len(d)} evaluated frames, {len(nav)} navigation probes; bound <= IG in "
          f"{np.mean([x['bound'] <= x['ig_nav'] + 0.02 for x in d]):.3f}; bound > kappa in "
          f"{np.mean([x['bound'] > S.KAPPA for x in nav]) if nav else np.nan:.3f} of the probes", flush=True)


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    for sd in seeds:
        for w in sys.argv[1].split(","):
            main(w, sd)
