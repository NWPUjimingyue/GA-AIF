"""Step 41: numbers and tables of stage 3.

Reads rev/r2{main,test,nort,eps,stress,trig,sens}_s<seed>.pkl (step 40) and rev/rt_curve2{,x}.pkl (step 33) and writes
rev/numbers2.json and the tables tab_main.tex, tab_curve.tex, tab_masqfull.tex, tab_stress.tex of the paper.

Statistics: the closed-loop runs of all seeds fly the same episodes, so the episodes, not the runs, are the units of
the tests. For two methods, the correctness of every episode is averaged over the seeds, and the paired permutation
test flips the signs of the per-episode differences (two-sided, 20000 permutations).

Operating points: every method attributes an episode to the mechanism with the largest summed belief (its own operating
point). The matched operating point moves, for the episodes attributed to drift or spoofing, the threshold on the share
of spoofing in the pair to the smallest value at which the drift recall on the same set reaches OP (96%), for the
passive methods and for GA-AIF alike.

usage: python -m experiments.s41_round2_numbers
"""
import json
import os

import numpy as np

import config
from experiments.common import load_pickle, load

SEEDS = (0, 1, 2, 3, 4)
SETS = ("masq", "masq_s1", "masq_adapt")
PASSIVE = ("XGB", "RF", "TCN", "MLP", "ACVAEGAN", "EDL", "TMC", "EKNN", "AIF")
KAPPA = 0.25
OP = 0.96                        # drift recall of the matched operating point
PAPER = str(config.PAPER)
rng = np.random.default_rng(0)


def L(name):
    p = os.path.join(config.RESULTS, name)
    return load_pickle(name) if os.path.exists(p) else None


def runs(part):
    return {s: (L(f"rev/r2{part}_s{s}.pkl") or {}) for s in SEEDS}


def job(b, k, w, mode, tau=None, kap=KAPPA, extra=None):
    return (b, k, w, mode, tau, kap, extra)


def ms(v, mult=100.0, fmt="{:.1f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [float(fmt.format(mult * np.mean(v))), float(fmt.format(mult * np.std(v)))]


def correct_map(rows, c):
    """{episode: correct} of the episodes of class c."""
    return {r["i"]: float(r["c_hat"] == c) for r in rows if r["c"] == c}


def perm_test(A, B, n=20000):
    """Paired permutation test over episodes. A, B: lists (over seeds) of {episode: correct}; returns p, mean A, mean B."""
    eps = sorted(set.intersection(*[set(a) for a in A + B]))
    if not eps:
        return np.nan, np.nan, np.nan
    a = np.array([[x[e] for e in eps] for x in A]).mean(0); b = np.array([[x[e] for e in eps] for x in B]).mean(0)
    d = a - b; obs = abs(d.mean())
    if np.all(d == 0):
        return 1.0, float(a.mean()), float(b.mean())
    sg = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((sg * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1)), float(a.mean()), float(b.mean())


def operating_point(rows, target):
    """Rows of a passive method with the pair threshold moved to drift recall ``target``; returns new rows."""
    pair = [r for r in rows if r["c_hat"] in (4, 6)]
    if not pair:
        return rows
    share = lambda r: r["cm"][6] / max(r["cm"][4] + r["cm"][6], 1e-12)
    drift = [r for r in rows if r["c"] == 4]
    best = None
    for th in np.r_[np.unique([share(r) for r in pair]), 1.0 + 1e-9]:
        new = [dict(r, c_hat=(6 if share(r) > th else 4) if r["c_hat"] in (4, 6) else r["c_hat"]) for r in rows]
        dr = np.mean([r["c_hat"] == 4 for r in new if r["c"] == 4]) if drift else 1.0
        if dr >= target - 1e-9:
            best = new
            break
    return best if best is not None else rows


def recall(rows, c):
    v = [r["c_hat"] == c for r in rows if r["c"] == c]
    return float(np.mean(v)) if v else np.nan


def main():
    out = {}
    M = runs("main")
    # ---------------- closed loop on the masquerade sets
    act = {}
    for key in {j for s in SEEDS for j in M[s]}:
        rs = [M[s][key] for s in SEEDS if key in M[s]]
        op = [operating_point(r["rows"], OP) for r in rs]
        act["|".join(map(str, key))] = dict(
            n=len(rs), spoof=ms([r["spoof"] for r in rs]), drift=ms([r["drift"] for r in rs]),
            spoof_op=ms([recall(x, 6) for x in op]), drift_op=ms([recall(x, 4) for x in op]),
            probe=ms([r["probe_frac"] for r in rs]), probe_nom=ms([r["probe_nom"] for r in rs]),
            mech_f1=ms([r["score"]["mech_f1"] for r in rs]), fa=ms([r["score"]["fa_frame"] for r in rs]),
            fa_ep=ms([r["score"]["fa_episode"] for r in rs]), pres_f1=ms([r["score"]["pres_f1"] for r in rs]),
            delay=ms([r["score"]["delay"] for r in rs], 1.0, "{:.2f}"))
    out["active"] = act
    # ---------------- passive comparators at their own and at the matched operating point
    C = L("rev/rt_curve2.pkl") or {}
    curve = {}
    for (s, n), r in C.items():
        for m in r:
            if m not in PASSIVE:
                continue
            for k in SETS:
                rows = r[m][k]["rows"]
                curve.setdefault((m, n, k), []).append((s, rows))
    pas = {}
    for (m, n, k), lst in curve.items():
        own = [recall(rows, 6) for _, rows in lst]; dr = [recall(rows, 4) for _, rows in lst]
        ent = dict(n=len(lst), spoof=ms(own), drift=ms(dr))
        op = [operating_point(rows, OP) for _, rows in lst]
        ent["spoof_op"] = ms([recall(x, 6) for x in op]); ent["drift_op"] = ms([recall(x, 4) for x in op])
        pas[f"{m}|{n}|{k}"] = ent
    out["passive"] = pas
    # passive methods on records flown with the exact anticipating spoofer (sets <k>_x)
    CX = L("rev/rt_curve2x.pkl") or {}
    curvex = {}
    for (s_, n), r in CX.items():
        for m in r:
            if m in PASSIVE:
                for k in SETS:
                    if k + "_x" in r[m]:
                        curvex.setdefault((m, n, k), []).append((s_, r[m][k + "_x"]["rows"]))
    pasx = {}
    for (m, n, k), lst in curvex.items():
        op = [operating_point(rows, OP) for _, rows in lst]
        pasx[f"{m}|{n}|{k}"] = dict(n=len(lst), spoof=ms([recall(rows, 6) for _, rows in lst]),
                                    drift=ms([recall(rows, 4) for _, rows in lst]),
                                    spoof_op=ms([recall(x, 6) for x in op]), drift_op=ms([recall(x, 4) for x in op]))
    out["passive_x"] = pasx
    # ---------------- significance: GA-AIF against passive methods (operating point matched), and probe against probe
    sig = {}
    for k in SETS:
        for w in ("s", "r"):
            for mode in ("extrap", "predict"):
                G = [correct_map(M[s][job("B", k, w, mode)]["rows"], 6) for s in SEEDS if job("B", k, w, mode) in M[s]]
                if len(G) < 2:
                    continue
                Gop = [correct_map(operating_point(M[s][job("B", k, w, mode)]["rows"], OP), 6) for s in SEEDS
                       if job("B", k, w, mode) in M[s]]
                for m in PASSIVE:
                    for n in (2, 12):
                        lst = curve.get((m, n, k))
                        if not lst:
                            continue
                        P = [correct_map(rows, 6) for _, rows in lst]
                        p, a, b = perm_test(G, P)
                        sig[f"own|{k}|{w}|{mode}|{m}@{4 * n + 4}"] = dict(p=p, ga=a, other=b)
                        P = [correct_map(operating_point(rows, OP), 6) for _, rows in lst]
                        p, a, b = perm_test(Gop, P)
                        sig[f"op|{k}|{w}|{mode}|{m}@{4 * n + 4}"] = dict(p=p, ga=a, other=b)
            Gs = [correct_map(M[s][job("B", k, "s", "predict")]["rows"], 6) for s in SEEDS if job("B", k, "s", "predict") in M[s]]
            Gr = [correct_map(M[s][job("B", k, "r", "predict")]["rows"], 6) for s in SEEDS if job("B", k, "r", "predict") in M[s]]
            if len(Gs) > 1 and len(Gr) > 1:
                p, a, b = perm_test(Gr, Gs); sig[f"{k}|r_vs_s|predict"] = dict(p=p, ga=a, other=b)
            Gs = [correct_map(M[s][job("B", k, "s", "extrap")]["rows"], 6) for s in SEEDS if job("B", k, "s", "extrap") in M[s]]
            Gr = [correct_map(M[s][job("B", k, "r", "extrap")]["rows"], 6) for s in SEEDS if job("B", k, "r", "extrap") in M[s]]
            if len(Gs) > 1 and len(Gr) > 1:
                p, a, b = perm_test(Gs, Gr); sig[f"{k}|s_vs_r|extrap"] = dict(p=p, ga=a, other=b)
    for k in SETS:
        G = [correct_map(M[s][job("B", k, "r", "predict")]["rows"], 6) for s in SEEDS if job("B", k, "r", "predict") in M[s]]
        Gop = [correct_map(operating_point(M[s][job("B", k, "r", "predict")]["rows"], OP), 6) for s in SEEDS
               if job("B", k, "r", "predict") in M[s]]
        for (m, n, kk), lst in curvex.items():
            if kk != k or len(G) < 2:
                continue
            p, a_, b_ = perm_test(G, [correct_map(rows, 6) for _, rows in lst])
            sig[f"x_own|{k}|{m}@{4 * n + 4}"] = dict(p=p, ga=a_, other=b_)
            p, a_, b_ = perm_test(Gop, [correct_map(operating_point(rows, OP), 6) for _, rows in lst])
            sig[f"x_op|{k}|{m}@{4 * n + 4}"] = dict(p=p, ga=a_, other=b_)
    # ablations against the full assessor on A0
    for w in ("s", "r"):
        for mode in ("extrap", "predict"):
            G = [correct_map(M[s][job("B", "masq", w, mode)]["rows"], 6) for s in SEEDS if job("B", "masq", w, mode) in M[s]]
            for b in ("-", "Bpo", "Bpc", "Bscr", "Bgmm"):
                O = [correct_map(M[s][job(b, "masq", w, mode)]["rows"], 6) for s in SEEDS if job(b, "masq", w, mode) in M[s]]
                if len(G) > 1 and len(O) > 1:
                    p, a, bb = perm_test(G, O); sig[f"abl|{w}|{mode}|{b}"] = dict(p=p, ga=a, other=bb)
    out["sig"] = sig
    # ---------------- recall by delay on the masquerade sets
    bydelay = {}
    for k in SETS:
        d = load(k); tau = np.asarray(d["spec"]["tau"], float)
        bins = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.51)]
        for w in ("s", "r"):
            for mode in ("extrap", "predict"):
                for lo, hi in bins:
                    v = []
                    for s in SEEDS:
                        r = M[s].get(job("B", k, w, mode))
                        if r:
                            c = [x["c_hat"] == 6 for x in r["rows"] if x["c"] == 6 and lo <= tau[x["i"]] < hi]
                            v.append(np.mean(c) if c else np.nan)
                    bydelay[f"{k}|{w}|{mode}|{lo}"] = ms(v)
    out["bydelay"] = bydelay
    # ---------------- delay sweep: recall and measured separation of the outcome
    Tz = runs("tau"); tau = {}
    d0 = load("masq"); lab = d0["labels"]
    for s in SEEDS:
        for key, r in Tz[s].items():
            _, _, w, mode, t, _, _ = key
            e = tau.setdefault(f"{w}|{mode}|{t}", dict(spoof=[], drift=[], zs=[], zd=[]))
            e["spoof"].append(r["spoof"]); e["drift"].append(r["drift"])
            for i, k0, z in r["outcomes"]:
                i, k0 = int(i), int(k0)
                seg = lab[i, k0:k0 + 60]
                if len(seg) == 60 and (seg == 6).all():
                    e["zs"].append(z)
                elif len(seg) == 60 and (seg == 4).all():
                    e["zd"].append(z)
    tsum = {}
    for key, e in tau.items():
        zs, zd = np.array(e["zs"]), np.array(e["zd"])
        tsum[key] = dict(spoof=ms(e["spoof"]), drift=ms(e["drift"]), n_s=len(zs), n_d=len(zd),
                         db=float(-np.log(max(bc(zs, zd), 1e-12))) if len(zs) > 4 and len(zd) > 4 else None,
                         auc=auc(zs, zd))
    out["tau"] = tsum
    # measured separation of the outcome by delay bin on the masquerade set of A0 (main runs, five seeds)
    d0 = load("masq"); lab0 = d0["labels"]; tau0 = np.asarray(d0["spec"]["tau"], float)
    tm = {}
    for w in ("s", "r"):
        for mode in ("extrap", "predict"):
            zs = {b: [] for b in (0.1, 0.2, 0.3, 0.4)}; zd = []
            for s in SEEDS:
                r = M[s].get(job("B", "masq", w, mode))
                if not r:
                    continue
                for i, k0, z in r["outcomes"]:
                    i, k0 = int(i), int(k0); seg = lab0[i, k0:k0 + 60]
                    if len(seg) < 60:
                        continue
                    if (seg == 6).all():
                        b = min(0.4, np.floor(tau0[i] * 10) / 10)
                        zs[max(b, 0.1)].append(z)
                    elif (seg == 4).all():
                        zd.append(z)
            for b, v in zs.items():
                v = np.array(v); zz = np.array(zd)
                tm[f"{w}|{mode}|{b}"] = dict(n_s=len(v), n_d=len(zz), auc=auc(v, zz),
                                             db=float(-np.log(max(bc(v, zz), 1e-12))) if len(v) > 4 and len(zz) > 4 else None)
    out["tau_main"] = tm
    # ---------------- model error of the anticipating spoofer
    E = runs("eps"); eps = {}
    for s in SEEDS:
        for key, r in E[s].items():
            eps.setdefault(f"{key[2]}|{key[6][1]}", []).append(r["spoof"])
    for w in ("s", "r"):
        eps.setdefault(f"{w}|0.0", [M[s][job("B", "masq", w, "predict")]["spoof"] for s in SEEDS if job("B", "masq", w, "predict") in M[s]])
    out["eps"] = {k: ms(v) for k, v in eps.items()}
    # ---------------- stress, trigger rules, sensitivity
    for part in ("stress", "trig", "sens"):
        R = runs(part); agg = {}
        for s in SEEDS:
            for key, r in R[s].items():
                agg.setdefault("|".join(map(str, key)), []).append(r)
        out[part] = {k: dict(n=len(v), spoof=ms([r["spoof"] for r in v]), drift=ms([r["drift"] for r in v]),
                             probe=ms([r["probe_frac"] for r in v]), probe_nom=ms([r["probe_nom"] for r in v]),
                             mech_f1=ms([r["score"]["mech_f1"] for r in v]), fa=ms([r["score"]["fa_frame"] for r in v]))
                     for k, v in agg.items()}
    out["rule"] = drift_rule(runs("trig"))
    json.dump(out, open(os.path.join(config.RESULTS, "rev", "numbers2.json"), "w"), indent=1, default=float)
    return out


def bc(a, b, bins=30):
    """Bhattacharyya coefficient of two samples on the signed logarithmic scale (histograms on common bins)."""
    a = np.sign(a) * np.log1p(np.abs(a)); b = np.sign(b) * np.log1p(np.abs(b))
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max()) + 1e-9
    h1, _ = np.histogram(a, bins, (lo, hi)); h2, _ = np.histogram(b, bins, (lo, hi))
    return float(np.sum(np.sqrt(h1 / h1.sum() * h2 / h2.sum())))


def auc(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def drift_rule(T):
    """Rule baseline: probe whenever the passive belief attributes the threat to drift and call spoofing when an
    outcome exceeds the threshold that separates the spoofing and drift outcomes of the red team probe records best."""
    res = {}
    for w in ("s", "r"):
        for mode in ("extrap", "predict"):
            for k in ("masq",):
                v_sp, v_dr, o_sp, o_dr = [], [], [], []
                for s in SEEDS:
                    key = job("B", k, w, mode, extra=("trig", "drift", None))
                    r = T[s].get(key)
                    if r is None or "QM" not in r:
                        continue
                    th = rule_threshold(w, s)
                    d = load(k); lab = d["labels"]
                    QM = r["QM"].astype(np.float32)
                    zmax = {}
                    for i, k0, z in r["outcomes"]:
                        zmax[int(i)] = max(zmax.get(int(i), -np.inf), z)
                    from method.metrics import event_attribution
                    rows = event_attribution(QM, lab, d["cls"], d["grade"])
                    hit_s, hit_d = [], []
                    for x in rows:
                        c_hat = x["c_hat"]
                        if c_hat == 4 and zmax.get(x["i"], -np.inf) > th:
                            c_hat = 6
                        if x["c"] == 6:
                            hit_s.append(c_hat == 6)
                        elif x["c"] == 4:
                            hit_d.append(c_hat == 4)
                    v_sp.append(np.mean(hit_s)); v_dr.append(np.mean(hit_d))
                    # matched operating point: the smallest threshold with a drift recall of at least OP on the set
                    best = None
                    for t in np.r_[np.unique(list(zmax.values())), np.inf]:
                        hs, hd = [], []
                        for x in rows:
                            c_hat = 6 if (x["c_hat"] == 4 and zmax.get(x["i"], -np.inf) > t) else x["c_hat"]
                            (hs if x["c"] == 6 else hd if x["c"] == 4 else []).append(c_hat == x["c"])
                        if np.mean(hd) >= OP - 1e-9:
                            best = (np.mean(hs), np.mean(hd)); break
                    if best:
                        o_sp.append(best[0]); o_dr.append(best[1])
                res[f"{k}|{w}|{mode}"] = dict(spoof=ms(v_sp), drift=ms(v_dr), spoof_op=ms(o_sp), drift_op=ms(o_dr))
    return res


_TH = {}


def rule_threshold(w, seed):
    """Threshold of the rule on the matched statistic from the probe records of the red team and of drift."""
    if (w, seed) not in _TH:
        from experiments.common import select_seeded, PROTOCOLS
        mis, _ = PROTOCOLS["iid"]
        pr, rt = load(f"probe_v3{w}"), load(f"redteam_probe_v3{w}")
        zs, zd = [], []
        for d, idx, c in ((rt, select_seeded(rt, 1, mis, seed), 6), (pr, select_seeded(pr, 1, mis, seed), None)):
            for i in idx:
                st = np.where((d["probe"][i] == 1) & (np.r_[0, d["probe"][i, :-1]] != 1))[0]
                for k0 in st:
                    seg = d["labels"][i, k0:k0 + 60]
                    if len(seg) < 60:
                        continue
                    z = d["zmf"][i, k0 + 59]
                    if (seg == 6).all():
                        zs.append(z)
                    elif (seg == 4).all():
                        zd.append(z)
        cand = np.unique(np.r_[zs, zd])
        acc = [0.5 * (np.mean(np.array(zs) > t) + np.mean(np.array(zd) <= t)) for t in cand]
        _TH[(w, seed)] = float(cand[int(np.argmax(acc))])
    return _TH[(w, seed)]




# ============================================================================== tables of stage 3
def fmt(v, nd=1):
    if v is None:
        return "--"
    return (f"{{:.{nd}f}}".format(v[0])) + r"\sd{" + (f"{{:.{nd}f}}".format(v[1])) + "}"


def masq_table(N):
    """Table S12: closed-loop attribution of the masquerade sets, by delay."""
    A = N["active"]
    lines = []
    for w, wn in (("s", "Sine"), ("r", "Random")):
        for mode, mn in (("extrap", "compensating"), ("predict", "anticipating")):
            cells = [f"{wn}, {mn}"]
            for k in SETS:
                e = A.get(f"B|{k}|{w}|{mode}|None|0.25|None")
                cells += [fmt(e["spoof"]) if e else "--", fmt(e["drift"]) if e else "--", fmt(e["probe"]) if e else "--"]
            lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{@{}l}{Recall of reshaped spoofing by delay, A0} \\")
    bins = ((0.1, "0.1--0.2"), (0.2, "0.2--0.3"), (0.3, "0.3--0.4"), (0.4, "0.4--0.5"))
    lines.append(r"Probe, spoofer & \multicolumn{2}{c}{" + r"} & \multicolumn{2}{c}{".join(f"$\\tau$ {b[1]} s" for b in bins[:3])
                 + r"} & \multicolumn{3}{c}{" + f"$\\tau$ {bins[3][1]} s" + r"} \\")
    for w, wn in (("s", "Sine"), ("r", "Random")):
        for mode, mn in (("extrap", "compensating"), ("predict", "anticipating")):
            v = [N["bydelay"].get(f"masq|{w}|{mode}|{b[0]}") for b in bins]
            lines.append(f"{wn}, {mn} & " + " & ".join(r"\multicolumn{2}{c}{" + fmt(x) + "}" for x in v[:3])
                         + r" & \multicolumn{3}{c}{" + fmt(v[3]) + r"} \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Closed-loop attribution of the masquerade sets by GA-AIF at $\kappa_\pi=0.25$ (percent, mean and standard deviation over five seeds; recall of reshaped spoofing and of drift, share of the flight time under a probe, and recall of reshaped spoofing of A0 by the delay of the spoofer)}\label{tab:masqfull}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{A0, red team generator} & \multicolumn{3}{c}{A1, independent} & \multicolumn{3}{c}{A2, adapted} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Probe, spoofer & Spoofing & Drift & Probing & Spoofing & Drift & Probing & Spoofing & Drift & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    open(os.path.join(PAPER, "tab_masqfull.tex"), "w").write(tex)


def curve_table(N):
    """Table S11: passive methods against the red team records, at their own operating point and at the drift recall
    of GA-AIF."""
    names = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("MLP", "MLP"),
             ("ACVAEGAN", "AC-VAEGAN classifier"), ("EDL", "EDL"), ("TMC", "TMC"), ("EKNN", "EK-NN"),
             ("AIF", "Passive GA-AIF")]
    P = N["passive"]; lines = []
    for m, nm in names:
        cells = [nm]
        for n in (2, 12, 48):
            for k in SETS:
                e = P.get(f"{m}|{n}|{k}")
                cells.append(f"{e['spoof'][0]:.0f}/{e['spoof_op'][0]:.0f}" if e else "--")
            e = P.get(f"{m}|{n}|masq")
            cells.append(f"{e['drift'][0]:.0f}" if e else "--")
        lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Recall of reshaped spoofing of the attackers A0, A1 and A2 by the passive methods against the number of red team records of A0, at the operating point of each method and at the drift recall of GA-AIF (own/matched), and recall of drift at the own operating point (percent, mean over five seeds)}\label{tab:curve}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccccccc@{}}
\toprule
 & \multicolumn{4}{c}{12 records} & \multicolumn{4}{c}{52 records} & \multicolumn{4}{c}{196 records} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}
Method & A0 & A1 & A2 & Drift & A0 & A1 & A2 & Drift & A0 & A1 & A2 & Drift \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    open(os.path.join(PAPER, "tab_curve.tex"), "w").write(tex)


def stress_table(N):
    """Table S13: model mismatch."""
    A, S = N["active"], N["stress"]
    conds = [(None, "Nominal"), (("tail", 3.0), "Student $t$ noise, 3 degrees of freedom"), (("noise", 2.0), "Noise $\\times2$"),
             (("corr", 10.0), "GNSS correlation time $\\times10$"), (("turb", 1.0), "Turbulence, \\SI{1}{N}"),
             (("gain", 0.55), "Guidance gains $\\times0.55$")]
    lines = []
    for sh, nm in conds:
        cells = [nm]
        for w in ("s", "r"):
            e = A.get(f"B|masq|{w}|extrap|None|0.25|None") if sh is None else \
                S.get(f"B|masq|{w}|extrap|None|0.25|('shift', '{sh[0]}', {sh[1]})")
            for key in ("spoof", "drift", "probe"):
                cells.append(fmt(e[key]) if e else "--")
        lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{GA-AIF on the masquerade set of A0 against the compensating spoofer under the strongest model mismatches, without retraining or retuning (percent, mean and standard deviation over five seeds)}\label{tab:stress}
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{Sine probe} & \multicolumn{3}{c}{Random probe} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Condition & Spoofing & Drift & Probing & Spoofing & Drift & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    open(os.path.join(PAPER, "tab_stress.tex"), "w").write(tex)


def main_table(N):
    """Table I: scripted threats on the test set, with the false alarms on nominal flight; episodes as units of the
    paired permutation test against GA-AIF with the random probe."""
    SW = "sweep"
    rows = [("XGBoost", "XGB"), ("RF", "RF"), ("TCN", "TCN"), ("InceptionTime", "D:InceptionTime"),
            ("PatchTST", "D:PatchTST"), ("TimesNet", "D:TimesNet"), ("MLP", "MLP"), ("AC-VAEGAN cl.", "ACVAEGAN"),
            ("EDL", "B:EDL"), ("TMC", "B:TMC"), ("EK-NN", "B:EKNN"), ("Passive GA-AIF", "AIF"),
            ("GA-AIF, sine", "V:s"), ("GA-AIF, random", "V:r")]
    I = [L(f"{SW}/iid_n2_s{s}.pkl") for s in SEEDS]

    def res(key):
        out = []
        for s in SEEDS:
            if key.startswith("D:"):
                out.append(L(f"{SW}/deep_iid_s{s}_{key[2:]}.pkl"))
            elif key.startswith("B:"):
                r = L(f"{SW}/belief_iid_s{s}.pkl"); out.append(r[key[2:]]["test"] if r and key[2:] in r else None)
            elif key.startswith("V:"):
                r = L(f"rev/r2test_s{s}.pkl"); j = job("B", "test", key[2:], "extrap")
                out.append(dict(score=r[j]["score"], rows=r[j]["rows"]) if r and j in r else None)
            else:
                out.append(I[s][key] if I[s] and key in I[s] else None)
        return out
    R = {nm: res(key) for nm, key in rows}
    cols = [("mech_f1", 100, 1), ("dom_acc", 100, 1), ("grade_acc", 100, 1), ("pres_f1", 100, 1), ("delay", 1, 2),
            ("fa_frame", 100, 1)]
    ref = [{r["i"]: float(r["c_hat"] == r["c"]) for r in x["rows"]} for x in R["GA-AIF, random"] if x]
    lines, pv = [], {}
    for nm, _ in rows:
        cells = [nm]
        for c, mult, nd in cols:
            v = [x["score"][c] for x in R[nm] if x]
            cells.append(fmt(ms(v, mult, "{:.%df}" % nd), nd) if v else "--")
        if nm != "GA-AIF, random":
            O = [{r["i"]: float(r["c_hat"] == r["c"]) for r in x["rows"]} for x in R[nm] if x]
            p, a, b = perm_test(ref, O) if O else (np.nan, np.nan, np.nan)
            pv[nm] = dict(p=p, ga=a, other=b)
            cells[0] += r"$^{\dagger}$" if p < 0.05 else ""
        lines.append(" & ".join(cells) + r" \\")
        if nm in ("TimesNet", "AC-VAEGAN cl.", "EK-NN"):
            lines.append(r"\addlinespace[3pt]")
    tex = r"""\begin{table}[!t]
\centering
\caption{Attribution and detection of scripted threats on the test set (percent, mean and standard deviation over five seeds; delay in seconds; FA: share of nominal flight time under a false alarm; cl.: classifier; $^{\dagger}$ episode accuracy differs from GA-AIF with the random probe, paired permutation test over episodes, $p<0.05$)}\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{0.7pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & Mech. F1 & Domain & Grade & Pres. F1 & Delay & FA \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(PAPER, "tab_main.tex"), "w").write(tex)
    return pv


def tables():
    N = json.load(open(os.path.join(config.RESULTS, "rev", "numbers2.json")))
    masq_table(N); curve_table(N); stress_table(N)
    N["table1_p"] = main_table(N)
    json.dump(N, open(os.path.join(config.RESULTS, "rev", "numbers2.json"), "w"), indent=1, default=float)
    print({k: round(v["p"], 4) for k, v in N["table1_p"].items()})


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "tables":
        tables()
    else:
        o = main()
        print(json.dumps({k: (v if k in ("eps", "rule") else len(v)) for k, v in o.items()}, indent=1, default=str))
