"""Step 17: training time and test time per frame of every method (Table S12).

First seed, regime S2, independent protocol. Run it alone on an idle machine so
that no other job competes for the cores. Test times are averaged over three
passes over the test set after a warm-up pass (JIT compilation).

Outputs: results/further/timing.pkl        Runtime: about 5 min
"""
import time

import numpy as np

from method.assessor import HybridEmission, EFEPolicy, NS, MAIN
from method.vaegan import ACVAEGAN
from method import baselines as BL
from experiments.common import load, frame_states, select_seeded, prep, pick_filter, classifier_Q, save_pickle, NAV, VIEW


def main():
    tr, pr, va, te = load("train"), load("probe"), load("val"), load("test")
    idx_tr = select_seeded(tr, 2, (0, 1, 2, 3), 0); idx_pr = select_seeded(pr, 1, (0, 1, 2, 3), 0)
    idx_va = np.arange(len(va["cls"])); idx_te = np.arange(len(te["cls"]))
    Ete = te["E"][idx_te]; nfr = Ete.shape[0] * Ete.shape[1]
    res = {}

    def rec(name, t_train, f_test):
        f_test()                                        # warm-up: compilation and caches
        t0 = time.time()
        for _ in range(3):
            f_test()
        tt = (time.time() - t0) / 3
        res[name] = dict(train=t_train, test_ms=1e3 * tt / nfr)
        print(f"{name}: train {t_train:.1f} s, test {1e3 * tt / nfr:.4f} ms/frame", flush=True)
        save_pickle(res, "further/timing.pkl")

    t0 = time.time(); P = prep(tr, pr, idx_tr, idx_pr); t_prep = time.time() - t0
    # AC-VAEGAN and the MLP of the same architecture
    t0 = time.time(); gen = ACVAEGAN(len(MAIN), NS, seed=1).fit(P["Xm"], P["sm"], iters=4000, seed=1); t_gen = time.time() - t0
    t0 = time.time()
    mlp = ACVAEGAN(len(MAIN), NS, seed=1).fit(P["Xm"], P["sm"], iters=4000, seed=1, d_adv=0.0, lam_adv=0.0, lam_fm=0.0)
    t_mlp = time.time() - t0
    rec("MLP", t_mlp, lambda: classifier_Q(mlp, P["std_m"], Ete))
    rec("ACVAEGAN", t_gen, lambda: classifier_Q(gen, P["std_m"], Ete))
    # passive GA-AIF: mixture fit (in prep), AC-VAEGAN, temperature selection
    t0 = time.time()
    f, g = pick_filter(HybridEmission(gen, np.full(NS, 1.0 / NS), P["em"]), P, va, idx_va, (1.0, 2.0, 4.0))
    t_sel = time.time() - t0
    rec("GA-AIF", t_prep + t_gen + t_sel, lambda: f.run(Ete, use_probe=True))
    # online latency of one filter step and of one EFE evaluation for a single vehicle
    f.reset(1); e = Ete[:1, 100]; pi = np.zeros(1, int)
    t0 = time.time()
    for _ in range(500):
        f.step(e, pi)
    res["filter_step_ms"] = 1e3 * (time.time() - t0) / 500
    pol = EFEPolicy(f, cost=(0.0, 0.5, 0.5), nav=dict(NAV), view=dict(VIEW), seed=0)
    q = np.full((1, NS), 1.0 / NS)
    t0 = time.time()
    for _ in range(50):
        pol.expected_ig(q, 1); pol.expected_ig(q, 2)
    res["efe_ms"] = 1e3 * (time.time() - t0) / 50
    print(f"filter step {res['filter_step_ms']:.3f} ms, EFE {res['efe_ms']:.2f} ms", flush=True)
    save_pickle(res, "further/timing.pkl")
    # window comparators
    Ftr = BL.window_features(tr["E"][idx_tr]); Str = frame_states(tr)[idx_tr]
    mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0); sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-3
    nz = lambda F: (F - mu) / sd
    for name, stride in (("RF", 3), ("TCN", 3), ("XGB", 6)):
        t0 = time.time()
        if name in ("RF", "XGB"):
            Xf = nz(Ftr[:, ::stride]).reshape(-1, Ftr.shape[-1]); yf = Str[:, ::stride].ravel()
            m = (BL.XGB() if name == "XGB" else BL.RF()).fit(Xf, yf, seed=0)
            test = lambda m=m: m.proba(nz(BL.window_features(Ete)).reshape(-1, Ftr.shape[-1]))
        else:
            Xs = nz(Ftr)[..., :26]
            nn_, kk = np.meshgrid(np.arange(Xs.shape[0]), np.arange(0, Xs.shape[1], 3), indexing="ij")
            W = BL.seq_windows(Xs, nn_.ravel(), kk.ravel())
            m = BL.TCN().fit(W, Str[nn_.ravel(), kk.ravel()], iters=3000, seed=0)
            test = lambda m=m: m.proba_seq(nz(BL.window_features(Ete))[..., :26])
        rec(name, time.time() - t0, test)
    print(res)


if __name__ == "__main__":
    main()
