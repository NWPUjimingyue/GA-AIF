"""Step 19: numerical check of Theorem 3 on the logged decisions of active GA-AIF (Fig. S7(a)).

For a sample of idle frames of the active runs with the red team (test and masquerade
sets, kappa = 0.5), the predicted belief q_{k+1}^- = q_k A is rebuilt from the stored
belief, and for both probes the script evaluates
  * the expected information gain IG(pi) of Eq. (14) by Monte Carlo (512 outcomes),
  * the upper bound H(qbar_{k+1}^-) and the lower bound of Eq. (20) for the two most
    probable mechanisms a, b, with the Bhattacharyya coefficient of their outcome laws
    under the probe factor estimated by Monte Carlo (512 outcomes).
It also records the frame-level split of the belief between spoofing and drift on
the threat frames of the masquerade pair, without and with the red team and with probing,
and the spoofing share of the predicted belief at the start of every navigation probe on
reshaped spoofing.

Output: results/further/doubt.pkl.  Run:  python3 -m experiments.s19_doubt_check
"""
import os, pickle
import numpy as np
from scipy.special import logsumexp

from config import results as res
from method.assessor import EFEPolicy, MECH, STATE_CLS, entropy

NMC = 512


def hb(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def lower_bound(em, qp, pi, rng, n=NMC):
    """Lower bound of Theorem 3 for the two most probable mechanisms of each predicted belief."""
    qm = qp @ MECH
    order = np.argsort(-qm, 1)
    a, b = order[:, 0], order[:, 1]
    m = qm[np.arange(len(qm)), a] + qm[np.arange(len(qm)), b]
    u = qm[np.arange(len(qm)), a] / m
    mu, var, lw = em.probe_arrays(pi)
    out = np.zeros(len(qp)); bc = np.zeros(len(qp))
    for j in range(len(qp)):
        wa = np.where(STATE_CLS == a[j], qp[j], 0.0); wa /= wa.sum()
        wb = np.where(STATE_CLS == b[j], qp[j], 0.0); wb /= wb.sum()
        s = rng.choice(len(wa), size=n, p=wa)
        x = em.sample_probe_batch(rng, s, pi)
        ll = em.loglik_probe_all(x, pi)                          # (n, NS)
        la = logsumexp(ll + np.log(wa + 1e-300), 1); lb = logsumexp(ll + np.log(wb + 1e-300), 1)
        bc[j] = min(1.0, np.mean(np.exp(0.5 * (lb - la))))
        out[j] = m[j] * (hb(u[j]) - hb(np.sqrt(u[j] * (1 - u[j])) * bc[j]))
    return out, bc, a, b, m, u


def main(seed=0, n_hi=(1200, 800), n_lo=(400, 200)):
    rng = np.random.default_rng(seed)
    f = pickle.load(open(res("assessor_scarce_iid+rt.pkl"), "rb"))["filt"]
    runs = {"test": pickle.load(open(res("active_scarce_iid+rt_test_0.5.pkl"), "rb"))["active_k0.5"],
            "masq": pickle.load(open(res("active_scarce_iid+rt_masq_0.25_0.5.pkl"), "rb"))["active_k0.5"]}
    pol = EFEPolicy(f, cost=(0.0, 0.5, 0.5), nmc=NMC, seed=seed)
    out = {}
    for (name, A), nh, nl in zip(runs.items(), n_hi, n_lo):
        H = np.asarray(A["Hgate"]); I = np.asarray(A["idle"]); D = np.asarray(A["decision"])
        hi = np.argwhere(I & (H > 0.25)); lo = np.argwhere(I & (H <= 0.25))
        pick = np.concatenate([hi[rng.choice(len(hi), min(nh, len(hi)), replace=False)],
                               lo[rng.choice(len(lo), min(nl, len(lo)), replace=False)]])
        Q = A["Q"].astype(float)[pick[:, 0], pick[:, 1]]
        qp = Q @ f.A
        rec = dict(idx=pick, H=H[pick[:, 0], pick[:, 1]], dec=D[pick[:, 0], pick[:, 1]], cls=A["cls"][pick[:, 0]])
        for pi in (1, 2):
            rec[f"ig{pi}"] = np.concatenate([pol.expected_ig(qp[j:j + 200], pi) for j in range(0, len(qp), 200)])   # chunks bound the memory
            lb, bc, a, b, m, u = lower_bound(f.em, qp, pi, rng)
            rec[f"lb{pi}"] = lb; rec[f"bc{pi}"] = bc
        rec.update(a=a, b=b, m=m, u=u)
        out[name] = rec
        print(name, "frames", len(pick),
              "IG<=H:", [float(np.mean(rec[f'ig{p}'] <= rec['H'] + 1e-9)) for p in (1, 2)],
              "IG>=LB-0.02:", [float(np.mean(rec[f'ig{p}'] >= rec[f'lb{p}'] - 0.02)) for p in (1, 2)])
    # frame-level split of the masquerade pair on the threat frames
    M = pickle.load(open(res("masq_results.pkl"), "rb"))
    ms = pickle.load(open(res("data_masq.pkl"), "rb"))
    split = {}
    for key in [("scarce_iid", "passive"), ("scarce_iid+rt", "passive"), ("scarce_iid+rt", "active_k0.5")]:
        Qm = M[key]["Q"].astype(float) @ MECH
        for c in (6, 4):
            on = (ms["labels"] == c) & (ms["cls"][:, None] == c)
            mm = Qm[..., 6] + Qm[..., 4]; uu = Qm[..., 6] / np.maximum(mm, 1e-9)
            q = dict(other=np.mean(mm[on] < 0.5),
                     drift=np.mean((mm[on] >= 0.5) & (uu[on] < 0.2)),
                     doubt=np.mean((mm[on] >= 0.5) & (uu[on] >= 0.2) & (uu[on] <= 0.8)),
                     spoofing=np.mean((mm[on] >= 0.5) & (uu[on] > 0.8)))
            split[(key, c)] = q
            print(key, c, {k: round(100 * v, 1) for k, v in q.items()})
    out["split"] = split
    # belief at the start of each navigation probe on reshaped spoofing (masquerade set)
    A = runs["masq"]; D = np.asarray(A["decision"])
    st = np.argwhere((D == 1) & (A["cls"][:, None] == 6))
    qm = (A["Q"].astype(float)[st[:, 0], st[:, 1]] @ f.A) @ MECH
    sh = qm[:, 6] / np.maximum(qm[:, 6] + qm[:, 4], 1e-12)
    out["start_share"] = sh
    print("navigation probe starts on reshaped spoofing:", len(sh),
          "undecided (spoofing share 0.2 to 0.8):", round(float(np.mean((sh >= 0.2) & (sh <= 0.8))), 3))
    pickle.dump(out, open(res("further", "doubt.pkl"), "wb"))


if __name__ == "__main__":
    main()
