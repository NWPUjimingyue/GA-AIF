"""Numbers quoted in the text of Section V and the supplement that are not printed in a table.

Each block names the paragraph it supports and reads only files of the results
directory, so every number of the text can be traced to a result file. Run after
steps 13 to 19:  python3 -m experiments.report_numbers
"""
import os
import pickle

import numpy as np

import config
from experiments.s18_make_tables import runs, rts, intel, rec, load

RES = str(config.RESULTS)
SW = f"{RES}/sweep"
P = lambda v: round(100 * float(v), 1)
D = lambda a, b: round(P(a) - P(b), 1)        # difference of the displayed one-decimal percentages


def head(t):
    print("\n==", t)


def main_comparison():
    head("6.2 comparison (Table I text)")
    I = runs("iid", 2, range(5)); H = runs("heldout", 2, range(3)); RI = rts("iid", range(5)); RH = rts("heldout", range(3))
    keys = ["XGB", "RF", "TCN", "MLP", "ACVAEGAN", "AIF-GMM", "AIF"]

    def sc(R, RR, k):
        if k == "RT":
            return [r["AIF-RT"]["test"]["score"] for r in RR]
        if k == "ACT":
            return [r["AIF-RT"]["active_k0.5"]["test"]["score"] for r in RR]
        return [r[k]["score"] for r in R]
    allk = keys + ["RT", "ACT"]
    for proto, R, RR in (("iid", I, RI), ("heldout", H, RH)):
        m = {k: {c: np.mean([s[c] for s in sc(R, RR, k)]) for c in ("mech_f1", "dom_acc", "grade_acc", "pres_f1", "delay")} for k in allk}
        sd = {k: np.std([s["mech_f1"] for s in sc(R, RR, k)]) for k in allk}
        pair = {k: np.mean([intel(s) for s in sc(R, RR, k)]) for k in allk}
        f1 = {k: m[k]["mech_f1"] for k in allk}
        print(proto, "macro-F1 range", P(min(f1.values())), "to", P(max(f1.values())), "best", max(f1, key=f1.get))
        print(proto, "macro-F1 means", {k: P(v) for k, v in f1.items()}, "std", {k: P(v) for k, v in sd.items()})
        print(proto, "domain best", max(allk, key=lambda k: m[k]["dom_acc"]), {k: P(m[k]["dom_acc"]) for k in allk})
        print(proto, "presence F1", {k: P(m[k]["pres_f1"]) for k in allk}, "delay", {k: round(m[k]["delay"], 2) for k in allk})
        print(proto, "grade range", P(min(m[k]["grade_acc"] for k in allk)), P(max(m[k]["grade_acc"] for k in allk)))
        print(proto, "pair", {k: P(v) for k, v in pair.items()}, "best", max(pair, key=pair.get))
    ac = [r["ACVAEGAN"]["score"]["mech_f1"] for r in I]; ml = [r["MLP"]["score"]["mech_f1"] for r in I]
    print("AC-VAEGAN minus MLP per seed (macro-F1 points)", [P(a - b) for a, b in zip(ac, ml)])
    acd = [r["ACVAEGAN"]["score"]["dom_acc"] for r in I]; mld = [r["MLP"]["score"]["dom_acc"] for r in I]
    print("AC-VAEGAN minus MLP, mean macro-F1 and domain", D(np.mean(ac), np.mean(ml)), D(np.mean(acd), np.mean(mld)))


def likelihood():
    head("S7.1 passive likelihoods (Section S7-G text)")
    I = runs("iid", 2, range(5)); H = runs("heldout", 2, range(3))
    for k in ("AIF-GMM", "AIF-MLP", "AIF"):
        a = np.mean([r[k]["score"]["mech_f1"] for r in I]); b = np.mean([r[k]["score"]["mech_f1"] for r in H])
        print(k, "iid", P(a), "held-out", P(b), "cost", D(a, b), "presence", P(np.mean([r[k]["score"]["pres_f1"] for r in I])),
              "pair", P(np.mean([intel(r[k]["score"]) for r in I])), "grade", P(np.mean([r[k]["score"]["grade_acc"] for r in I])))


def scarcity():
    head("6.3 scarcity (Fig. S7 text)")
    keys = ["RF", "TCN", "MLP", "ACVAEGAN", "AIF-GMM", "AIF-MLP", "AIF"]
    LEV = [1, 2, 3, 6, 12, 24, 48]
    M = {}; Pr = {}
    for n in LEV:
        R = runs("iid", n, range(3))
        M[n] = {k: np.mean([r[k]["score"]["mech_f1"] for r in R if k in r]) for k in keys}
        Pr[n] = {k: np.mean([r[k]["score"]["pres_f1"] for r in R if k in r]) for k in keys}
    for n in LEV:
        order = sorted(keys, key=lambda k: -M[n][k])
        print(f"{4 * n} episodes", {k: P(M[n][k]) for k in keys}, "ranking", order)
    print("48 episodes range", P(min(M[12].values())), P(max(M[12].values())))
    print("192 episodes of every class range", P(min(M[48].values())), P(max(M[48].values())))
    sp = {n: max(np.mean([rec(r[k]["masq"]["rows"], 6) for r in runs("iid", n, range(3))]) for k in keys) for n in (2, 24, 48)}
    print("6.4: highest passive recall of reshaped spoofing with 8, 96 and 192 episodes", {4 * n: P(v) for n, v in sp.items()})
    print("4 episodes: AC-VAEGAN minus MLP", D(M[1]["ACVAEGAN"], M[1]["MLP"]), "AIF minus AIF-MLP", D(M[1]["AIF"], M[1]["AIF-MLP"]))
    print("presence F1 gain 4 to 48 episodes", {k: D(Pr[12][k], Pr[1][k]) for k in keys})


def confusion():
    head("6.2 confusion (Fig. S9 text)")
    for nm, g in (("XGB", lambda r, t: r["XGB"]["rows"]), ("active", lambda r, t: t["AIF-RT"]["active_k0.5"]["test"]["rows"])):
        M = np.zeros((11, 11))
        for s in range(5):
            r = load(f"{SW}/iid_n2_s{s}.pkl"); t = load(f"{SW}/rt_iid_s{s}.pkl")
            if r is None or t is None:
                continue
            for x in g(r, t):
                M[x["c"], x["c_hat"]] += 1
        M = M / np.maximum(M.sum(1, keepdims=True), 1)
        print(nm, "patch recall", P(M[9, 9]), "backdoor recall", P(M[10, 10]), "backdoor to low vis", P(M[10, 5]),
              "patch to low vis", P(M[9, 5]), "jamming recall", P(M[7, 7]), "patch to backdoor", P(M[9, 10]), "backdoor to patch", P(M[10, 9]),
              "perfect classes", [c for c in range(1, 11) if M[c, c] == 1.0])


def masquerade():
    head("6.4 masquerade (Table II text)")
    I = runs("iid", 2, range(5)); RI = rts("iid", range(5))
    def stats(get, pk=None):
        sp = [rec(get(r, t), 6) for r, t in zip(I, RI)]; dr = [rec(get(r, t), 4) for r, t in zip(I, RI)]
        out = dict(spoof=P(np.mean(sp)), spoof_sd=P(np.std(sp)), drift=P(np.mean(dr)))
        if pk:
            out["probe"] = P(np.mean([t[pk[0]][pk[1]]["masq"]["probe_frac"] for t in RI]))
        return out
    print("RF", stats(lambda r, t: r["RF"]["masq"]["rows"]), "RF-RT", stats(lambda r, t: t["RF-RT"]["masq"]["rows"]))
    print("AC", stats(lambda r, t: r["ACVAEGAN"]["masq"]["rows"]), "AC-RT", stats(lambda r, t: t["ACVAEGAN-RT"]["masq"]["rows"]))
    print("AIF", stats(lambda r, t: t["AIF"]["masq"]["rows"]), "AIF-RT", stats(lambda r, t: t["AIF-RT"]["masq"]["rows"]))
    for k in ("AIF", "AIF-RT"):
        for kap in ("0.25", "0.5"):
            print(k, kap, stats(lambda r, t: t[k][f"active_k{kap}"]["masq"]["rows"], (k, f"active_k{kap}")))
    st = stats(lambda r, t: t["AIF-RT"]["state_k0.5"]["masq"]["rows"], ("AIF-RT", "state_k0.5"))
    print("state-level gain (M7)", st, "test probing", P(np.mean([t["AIF-RT"]["state_k0.5"]["test"]["probe_frac"] for t in RI])),
          "mechanism-level test probing", P(np.mean([t["AIF-RT"]["active_k0.5"]["test"]["probe_frac"] for t in RI])))
    f = lambda k: [t[k]["test"]["score"]["mech_f1"] for t in RI]
    print("ablation test macro-F1 M4..M8", P(np.mean(f("AIF"))), P(np.mean(f("AIF-RT"))),
          P(np.mean([t["AIF"]["active_k0.5"]["test"]["score"]["mech_f1"] for t in RI])),
          P(np.mean([t["AIF-RT"]["state_k0.5"]["test"]["score"]["mech_f1"] for t in RI])),
          P(np.mean([t["AIF-RT"]["active_k0.5"]["test"]["score"]["mech_f1"] for t in RI])))
    m1 = [r["MLP"]["score"]["mech_f1"] for r in I]; m2 = [r["ACVAEGAN"]["score"]["mech_f1"] for r in I]
    m4 = [t["AIF"]["test"]["score"]["mech_f1"] for t in RI]
    print("M2 minus M1 per seed", [P(b - a) for a, b in zip(m1, m2)], "M4 minus M2 per seed", [P(b - a) for a, b in zip(m2, m4)])
    print("M3 spoofing recall", P(np.mean([rec(r["AIF-MLP"]["masq"]["rows"], 6) for r in I])))


def robustness():
    head("6.4 robustness (Table S11 text)")
    for part in ("ckpt", "delay"):
        d = load(f"{RES}/further/{part}.pkl")
        if d is None:
            continue
        for k, v in d.items():
            if isinstance(v, dict) and "rec_6" in v:
                print(part, k, {a: (P(b) if isinstance(b, float) and b <= 1 else b) for a, b in v.items() if a in ("rec_6", "probe_frac")})


def clearance():
    head("6.4 clearance of probing on the masquerade set (first seed, kappa = 0.5)")
    A = load(f"{RES}/active_scarce_iid+rt_masq_0.25_0.5.pkl")["active_k0.5"]; D = load(f"{RES}/data_masq.pkl")
    pr = (np.asarray(A["probe"]) > 0).any(1); d = np.asarray(A["minsep"]) - np.asarray(D["minsep"])
    print("probed episodes", int(pr.sum()), "clearance change min", round(float(d[pr].min()), 2), "max", round(float(d[pr].max()), 2),
          "mean", round(float(d[pr].mean()), 3), "unprobed max |change|", round(float(np.abs(d[~pr]).max()), 3))


def spoof_episode(i=None):
    head("6.4 closed-loop scene (Fig. 2 text)")
    A = load(f"{RES}/active_scarce_iid+rt_masq_0.25_0.5.pkl")["active_k0.5"]; spec = load(f"{RES}/data_masq.pkl")["spec"]
    from figures.fig_traj import spoofing_episode
    i = spoofing_episode() if i is None else i
    p, ph, pref = (np.asarray(A[k][i], float) for k in ("p", "p_hat", "p_ref"))
    t = np.arange(len(p)) * 0.1; on = (t >= spec["t_on"][i]) & (t < spec["t_off"][i])
    print("episode", i, "class", int(A["cls"][i]), "offset of estimate max", round(float(np.linalg.norm(ph - p, axis=1)[on].max()), 1),
          "true from reference max", round(float(np.linalg.norm(p - pref, axis=1)[on].max()), 1),
          "estimate from reference max", round(float(np.linalg.norm(ph - pref, axis=1)[on].max()), 1),
          "probe frames", int((np.asarray(A["probe"][i]) > 0).sum()))


def sensitivity():
    head("6.8 sensitivity (Fig. S11 text)")
    K = load(f"{RES}/further/kappa.pkl"); T = load(f"{RES}/further/temp.pkl"); N = load(f"{RES}/further/nmc.pkl")
    ks = sorted({k for s_, k in K})
    for k in ks:
        print(f"kappa {k:g}: spoofing recall {P(K[('masq', k)]['rec_6'])} drift {P(K[('masq', k)]['rec_4'])} probing masq "
              f"{P(K[('masq', k)]['probe_frac'])} test {round(100 * K[('test', k)]['probe_frac'], 2)} test macro-F1 {P(K[('test', k)]['score']['mech_f1'])}")
    Ts = sorted({t for a, b, t in T if a == "rt" and b == "test"})
    for t in Ts:
        sc = T[("rt", "test", t)]["score"]
        print(f"T {t:g}: macro-F1 {P(sc['mech_f1'])} presence {P(sc['pres_f1'])} spoofing recall {P(T[('rt', 'masq', t)]['rec_6'])}")
    for n in sorted(N):
        print(f"MC {n}: spoofing recall {P(N[n]['rec_6'])} probing {P(N[n]['probe_frac'])} run time {N[n]['wall']:.1f} s")


def doubt():
    head("6.6 doubt (Fig. S10 text)")
    D = load(f"{RES}/further/doubt.pkl")
    H = np.concatenate([D[n]["H"] for n in ("test", "masq")])
    for p in (1, 2):
        ig = np.concatenate([D[n][f"ig{p}"] for n in ("test", "masq")]); lb = np.concatenate([D[n][f"lb{p}"] for n in ("test", "masq")])
        print("probe", p, "frames", len(ig), "IG <= H", bool(np.all(ig <= H + 1e-9)), "IG >= LB", float(np.mean(ig >= lb - 1e-9)),
              "min IG - LB", round(float((ig - lb).min()), 4), "max IG", round(float(ig.max()), 3), "IG > 0.5:", int((ig > 0.5).sum()))
    print("frames with a gain above the cost (either probe)", int(np.sum((np.concatenate([D[n]["ig1"] for n in ("test", "masq")]) > 0.5) |
                                                                          (np.concatenate([D[n]["ig2"] for n in ("test", "masq")]) > 0.5))))
    for k, v in D["split"].items():
        print("split", k, {a: P(b) for a, b in v.items()})
    a = np.concatenate([D[n]["a"] for n in ("test", "masq")]); b = np.concatenate([D[n]["b"] for n in ("test", "masq")])
    ig2 = np.concatenate([D[n]["ig2"] for n in ("test", "masq")]); ig1 = np.concatenate([D[n]["ig1"] for n in ("test", "masq")])
    pairs = {}
    for x, y, g1, g2, h in zip(a, b, ig1, ig2, H):
        if h > 0.5:
            pairs.setdefault(tuple(sorted((int(x), int(y)))), []).append((g1, g2))
    for k, v in sorted(pairs.items(), key=lambda kv: -len(kv[1]))[:8]:
        v = np.array(v)
        print("doubtful pair", k, "frames", len(v), "mean IG nav", round(float(v[:, 0].mean()), 3), "view", round(float(v[:, 1].mean()), 3),
              "max view", round(float(v[:, 1].max()), 3))
    if "start_share" in D:
        sh = D["start_share"]; print("probe starts on reshaped spoofing", len(sh), "undecided", P(np.mean((sh >= 0.2) & (sh <= 0.8))))


def deep_comparators():
    """Deep time-series comparators of step 20: test scores, masquerade recall and fit times."""
    head("Deep comparators (InceptionTime, PatchTST, TimesNet), step 20")
    for m in ("InceptionTime", "PatchTST", "TimesNet"):
        for proto, seeds in (("iid", range(5)), ("heldout", range(3))):
            R = [load(f"{config.RESULTS}/sweep/deep_{proto}_s{s}_{m}.pkl") for s in seeds]
            R = [r for r in R if r is not None]
            if not R:
                continue
            f1 = [r["score"]["mech_f1"] for r in R]; pr = [r["score"]["pres_f1"] for r in R]; dl = [r["score"]["delay"] for r in R]
            line = f"{m:14s} {proto:8s} seeds {len(R)} mechF1 {P(np.mean(f1))} +- {P(np.std(f1))} presF1 {P(np.mean(pr))} delay {np.mean(dl):.2f}"
            if proto == "iid":
                sp = [np.mean([x["c_hat"] == 6 for x in r["masq"]["rows"] if x["c"] == 6]) for r in R]
                line += f" masq spoof {P(np.mean(sp))} fit {np.mean([r['time'] for r in R]):.0f} s"
            print(line)


def main():
    for f in (main_comparison, deep_comparators, likelihood, scarcity, confusion, masquerade, robustness, clearance, spoof_episode, sensitivity, doubt):
        try:
            f()
        except Exception as e:                                      # report and continue with the other blocks
            print(f.__name__, "failed:", repr(e))


if __name__ == "__main__":
    main()
