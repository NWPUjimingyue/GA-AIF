"""Step 36: numbers, significance tests and tables of stage 2 (Section V, Tables I and S8 to S10).

Collects the learning curve of step 33, the closed-loop runs of step 34 (main, delay sweep, mismatch) and the
passive comparators of steps 13, 20 and 25, and writes
    results/rev/numbers.json     every number quoted in the text
    paper/tab_main.tex           Table I, scripted threats with GA-AIF of stage 2 and exact McNemar tests
    paper/tab_masqfull.tex       Table S8, closed-loop attribution of the masquerade sets
Significance: exact two-sided McNemar test on the episodes pooled over the seeds, paired by seed and episode.

usage: python -m experiments.s36_rev_numbers
"""
import json
import os
import pickle

import numpy as np
from scipy.stats import binomtest

import config

RES = str(config.RESULTS); PAPER = str(config.PAPER)
SEEDS = range(5)


def load(p):
    p = os.path.join(RES, p)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def mcnemar(a, b):
    """Exact McNemar p-value of paired binary outcomes a, b."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def correct(rows, cls=None):
    """Correctness of the attributed mechanism per episode (dict episode -> bool), optionally of one class."""
    return {r["i"]: r["c_hat"] == r["c"] for r in rows if cls is None or r["c"] == cls}


def paired(A, B):
    """Pool paired outcomes over seeds: A, B lists (per seed) of dicts episode -> bool."""
    a, b = [], []
    for x, y in zip(A, B):
        if x is None or y is None:
            continue
        for k in x:
            if k in y:
                a.append(x[k]); b.append(y[k])
    return np.array(a), np.array(b)


def ms(v, mult=100, fmt="{:.1f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    return (fmt.format(mult * v.mean()) + r"\sd{" + fmt.format(mult * v.std()) + "}") if len(v) else "--"


def main():
    N = {}
    # ------------------------------------------------------------------ learning curve (step 33)
    C = load("rev/rt_curve.pkl") or {}
    seeds_c = sorted({s for s, _ in C})
    curve = {}
    for (s, n), r in C.items():
        for m, v in r.items():
            for k in ("masq", "masq_s1", "masq_adapt"):
                curve.setdefault((m, n, k), []).append((v[k]["spoof"], v[k]["drift"]))
    N["curve"] = {f"{m}|{4 * n}|{k}": dict(spoof=float(np.mean([x[0] for x in v])), spoof_sd=float(np.std([x[0] for x in v])),
                                         drift=float(np.mean([x[1] for x in v])), drift_sd=float(np.std([x[1] for x in v])),
                                         seeds=len(v)) for (m, n, k), v in curve.items()}
    # ------------------------------------------------------------------ closed loop (step 34)
    V = [load(f"rev/v2_s{s}.pkl") for s in SEEDS]
    VT = [load(f"rev/v2tau_s{s}.pkl") for s in SEEDS]
    VS = [load(f"rev/v2stress_s{s}.pkl") for s in SEEDS]
    jobs = sorted({j for r in V if r for j in r}, key=str)
    act = {}
    for j in jobs:
        rs = [r[j] for r in V if r and j in r]
        e = dict(spoof=[x["spoof"] for x in rs], drift=[x["drift"] for x in rs], probe=[x["probe_frac"] for x in rs],
                 ep=[x["ep_probed"] for x in rs], mech_f1=[x["score"]["mech_f1"] for x in rs])
        cost = [x["cost"] for x in rs if "cost" in x and x["cost"]]
        if cost:
            pr = [x["probe_energy"] for x in cost]
            e["energy"] = [float(np.mean(p[p > 0])) if (p > 0).any() else 0.0 for p in pr]
            e["dev"] = [float(np.mean(c["probe_dev"][c["probe_dev"] > 0])) if (c["probe_dev"] > 0).any() else 0.0 for c in cost]
            e["dev_max"] = [float(c["probe_dev"].max()) for c in cost]
            e["base_dev"] = [float(np.mean(c["base_dev"])) for c in cost]
            e["sep"] = [float(np.min(c["probe_sep"])) for c in cost]
        act[j] = e
    N["active"] = {"|".join(map(str, j)): {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in e.items()}
                   for j, e in act.items()}
    # test-set probing of nominal episodes and scripted threats
    for w in ("s", "r"):
        j = ("B", "test", w, "extrap", None, 0.25)
        rs = [r[j] for r in V if r and j in r]
        if rs:
            N[f"test_{w}"] = {k: (float(np.mean([x["score"][k] for x in rs])), float(np.std([x["score"][k] for x in rs])))
                             for k in rs[0]["score"] if isinstance(rs[0]["score"][k], (int, float, np.floating))}
    # significance: GA-AIF against the best passive learner with eight records, per attacker (spoofing recall)
    sig = {}
    for k in ("masq", "masq_s1", "masq_adapt"):
        for w in ("s", "r"):
            for mode in ("extrap", "predict"):
                j = ("B", k, w, mode, None, 0.25)
                G = [correct(r[j]["rows"], 6) if r and j in r else None for r in V]
                for m in ("XGB", "RF", "TCN", "AIF"):
                    P_ = [correct(C[(s, 2)][m][k]["rows"], 6) if (s, 2) in C and "rows" in C[(s, 2)][m][k] else None for s in SEEDS]
                    a, b = paired(G, P_)
                    if len(a):
                        sig[f"{k}|{w}|{mode}|{m}@8"] = dict(p=mcnemar(a, b), ga=float(a.mean()), other=float(b.mean()), n=len(a))
                    P_ = [correct(C[(s, 12)][m][k]["rows"], 6) if (s, 12) in C and "rows" in C[(s, 12)][m][k] else None for s in SEEDS]
                    a, b = paired(G, P_)
                    if len(a):
                        sig[f"{k}|{w}|{mode}|{m}@48"] = dict(p=mcnemar(a, b), ga=float(a.mean()), other=float(b.mean()), n=len(a))
        # sine against random probe
        for mode in ("extrap", "predict"):
            A_ = [correct(r[("B", k, "s", mode, None, 0.25)]["rows"], 6) if r and ("B", k, "s", mode, None, 0.25) in r else None for r in V]
            B_ = [correct(r[("B", k, "r", mode, None, 0.25)]["rows"], 6) if r and ("B", k, "r", mode, None, 0.25) in r else None for r in V]
            a, b = paired(A_, B_)
            if len(a):
                sig[f"{k}|sine_vs_random|{mode}"] = dict(p=mcnemar(a, b), sine=float(a.mean()), random=float(b.mean()), n=len(a))
    # ablations: belief reasoning and cap
    for w in ("s", "r"):
        for jb, jo, nm in ((("B", "masq", w, "extrap", None, 0.25), ("-", "masq", w, "extrap", None, 0.25), "BR"),
                           (("B", "masq_s1", w, "extrap", None, 0.25), ("B0", "masq_s1", w, "extrap", None, 0.25), "cap")):
            A_ = [correct(r[jb]["rows"], 6) if r and jb in r else None for r in V]
            B_ = [correct(r[jo]["rows"], 6) if r and jo in r else None for r in V]
            a, b = paired(A_, B_)
            if len(a):
                sig[f"ablation|{nm}|{w}"] = dict(p=mcnemar(a, b), full=float(a.mean()), without=float(b.mean()), n=len(a))
    N["sig"] = sig
    # ------------------------------------------------------------------ delay sweep and mismatch
    tau = {}
    for r in VT:
        if r:
            for j, x in r.items():
                tau.setdefault("|".join(map(str, j)), []).append((x["spoof"], x["drift"], x["probe_frac"]))
    N["tau"] = {k: [float(np.mean([y[i] for y in v])) for i in range(3)] + [float(np.std([y[0] for y in v])), len(v)]
                for k, v in tau.items()}
    st = {}
    for r in VS:
        if r:
            for j, x in r.items():
                st.setdefault("|".join(map(str, j)), []).append((x["spoof"], x["drift"], x["probe_frac"]))
    N["stress"] = {k: [float(np.mean([y[i] for y in v])) for i in range(3)] + [len(v)] for k, v in st.items()}
    # ------------------------------------------------------------------ theory
    th = load("rev/theory.pkl")
    if th:
        N["theory"] = {f"{m}|{w}": [float(x) for x in (th[(m, w)] if w == "sine" else th[(m, w)].mean(1))]
                       for m in ("extrap", "predict") for w in ("sine", "random")}
        N["theory"]["closed"] = [float(x) for x in th["closed"]]; N["theory"]["taus"] = [float(x) for x in th["taus"]]
    for w in ("r", "s"):
        d = load(f"rev/decisions_{w}.pkl")
        if d:
            dec = [x for x in d["dec"] if np.isfinite(x["ig_nav"])]; nav = [x for x in dec if x["best"] == 1]
            N[f"decisions_{w}"] = dict(frames=len(dec), probes=len(nav),
                                       bound_le_ig=float(np.mean([x["bound"] <= x["ig_nav"] + 0.02 for x in dec])),
                                       certified=float(np.mean([x["bound"] > 0.25 for x in nav])) if nav else None,
                                       pair_spoof_drift=float(np.mean([{x["c1"], x["c2"]} == {4, 6} for x in nav])) if nav else None)
    json.dump(N, open(os.path.join(RES, "rev/numbers.json"), "w"), indent=1, default=float)
    print("numbers written:", {k: len(v) if hasattr(v, "__len__") else v for k, v in N.items()})
    masq_table(act, N)


def masq_table(act, N):
    """Table S8: closed-loop attribution of the masquerade sets."""
    def cell(j, key="spoof"):
        e = act.get(j)
        return ms(e[key]) if e else "--"
    lines = []
    for w, wn in (("s", "Sine"), ("r", "Random")):
        for mode, mn in (("extrap", "compensating"), ("predict", "anticipating")):
            cells = [f"{wn}, {mn}"]
            for k in ("masq", "masq_s1", "masq_adapt"):
                j = ("B", k, w, mode, None, 0.25)
                cells += [cell(j), cell(j, "drift"), cell(j, "probe")]
            lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Closed-loop attribution of the masquerade sets by GA-AIF at $\kappa_\pi=0.25$ (percent, mean and standard deviation over five seeds; recall of reshaped spoofing and of drift, and share of the flight time under a probe)}\label{tab:masqfull}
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


def main_table():
    """Table I: scripted threats on the test set (independent protocol, five seeds)."""
    SW = "sweep"
    def runs(name):
        return [load(f"{SW}/iid_n2_s{s}.pkl") for s in SEEDS]
    I = runs("iid")
    rows = [("XGBoost", "XGB"), ("Random forest", "RF"), ("TCN", "TCN"), ("InceptionTime", "D:InceptionTime"),
            ("PatchTST", "D:PatchTST"), ("TimesNet", "D:TimesNet"), ("MLP", "MLP"), ("AC-VAEGAN classifier", "ACVAEGAN"),
            ("EDL", "B:EDL"), ("TMC", "B:TMC"), ("EK-NN", "B:EKNN"), ("Passive GA-AIF", "AIF"),
            ("GA-AIF, sine probe", "V:s"), ("GA-AIF, random probe", "V:r")]

    def res(key):
        out = []
        for s in SEEDS:
            if key.startswith("D:"):
                r = load(f"{SW}/deep_iid_s{s}_{key[2:]}.pkl"); out.append(r)
            elif key.startswith("B:"):
                r = load(f"{SW}/belief_iid_s{s}.pkl"); out.append(r[key[2:]]["test"] if r and key[2:] in r else None)
            elif key.startswith("V:"):
                r = load(f"rev/v2_s{s}.pkl"); j = ("B", "test", key[2:], "extrap", None, 0.25)
                out.append(dict(score=r[j]["score"], rows=r[j]["rows"]) if r and j in r else None)
            else:
                out.append(I[s][key] if I[s] and key in I[s] else None)
        return out
    R = {nm: res(key) for nm, key in rows}
    intel = lambda sc: 0.5 * (sc["patch_vs_camo"] + sc["bkdr_vs_camo"])
    cols = [("mech_f1", 100, "{:.1f}", True), ("dom_acc", 100, "{:.1f}", True), ("grade_acc", 100, "{:.1f}", True),
            ("pres_f1", 100, "{:.1f}", True), ("delay", 1, "{:.2f}", False), ("intel", 100, "{:.1f}", True)]
    ref = [correct(x["rows"]) if x else None for x in R["GA-AIF, random probe"]]
    lines = []
    means = {}
    for c, mult, fmt, hi in cols:
        vals = {}
        for nm, _ in rows:
            v = [intel(x["score"]) if c == "intel" else x["score"][c] for x in R[nm] if x]
            vals[nm] = float(fmt.format(mult * np.mean(v))) if v else None
        lv = sorted({v for v in vals.values() if v is not None}, reverse=hi)
        means[c] = {nm: ("b" if v == lv[0] else ("u" if len(lv) > 1 and v == lv[1] else "")) for nm, v in vals.items()}
    pvals = {}
    for nm, _ in rows:
        cells = [nm]
        for c, mult, fmt, hi in cols:
            v = [intel(x["score"]) if c == "intel" else x["score"][c] for x in R[nm] if x]
            t = ms(v, mult, fmt)
            mk = means[c][nm]
            if mk and t != "--":
                m_, _, rest = t.partition(r"\sd{")
                t = (r"\textbf{" if mk == "b" else r"\underline{") + m_ + "}" + r"\sd{" + rest
            cells.append(t)
        if nm != "GA-AIF, random probe":
            a, b = paired(ref, [correct(x["rows"]) if x else None for x in R[nm]])
            p = mcnemar(a, b) if len(a) else np.nan; pvals[nm] = (p, float(a.mean()) if len(a) else np.nan, float(b.mean()) if len(b) else np.nan)
            cells[0] += r"$^{\dagger}$" if p < 0.05 else ""
        lines.append(" & ".join(cells) + r" \\")
        if nm in ("TimesNet", "AC-VAEGAN classifier", "EK-NN"):
            lines.append(r"\addlinespace[3pt]")
    tex = r"""\begin{table}[!t]
\centering
\caption{Attribution and detection of scripted threats on the test set (percent, mean and standard deviation over five seeds; delay in seconds; best in bold, second best underlined; $^{\dagger}$ mechanism accuracy differs from GA-AIF with the random probe by the McNemar test, $p<0.05$)}\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & Mech. F1 & Domain & Grade & Pres. F1 & Delay & Intel. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(PAPER, "tab_main.tex"), "w").write(tex)
    return pvals


def curve_table():
    """Table S9: recall of reshaped spoofing and drift against the red team records (means over seeds)."""
    C = load("rev/rt_curve.pkl") or {}
    seeds = sorted({x for x, _ in C})
    names = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("MLP", "MLP"), ("ACVAEGAN", "AC-VAEGAN classifier"),
             ("EDL", "EDL"), ("TMC", "TMC"), ("AIF", "Passive GA-AIF")]
    lines, sds = [], []
    for m, nm in names:
        cells = [nm]
        for n in (2, 12, 48):
            for k in ("masq", "masq_s1", "masq_adapt", "drift"):
                key = "drift" if k == "drift" else "spoof"; kk = "masq" if k == "drift" else k
                v = [C[(x, n)][m][kk][key] for x in seeds if (x, n) in C]
                cells.append(f"{100 * np.mean(v):.0f}" if v else "--"); sds.append(100 * np.std(v) if v else 0)
        lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Recall of reshaped spoofing of the attackers A0, A1 and A2 and recall of drift by the passive methods against the number of red team records of A0 in training (percent, mean over five seeds; standard deviations up to %.0f points). Without records, every method other than passive GA-AIF recognizes no reshaped spoofing}\label{tab:curve}
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccccccc@{}}
\toprule
 & \multicolumn{4}{c}{8 records} & \multicolumn{4}{c}{48 records} & \multicolumn{4}{c}{192 records} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}
Method & A0 & A1 & A2 & Drift & A0 & A1 & A2 & Drift & A0 & A1 & A2 & Drift \\
\midrule
""" % max(sds) + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    open(os.path.join(PAPER, "tab_curve.tex"), "w").write(tex)


def stress_table():
    """Table S10: GA-AIF on the masquerade set of A0 under the strongest model mismatches."""
    V = [load(f"rev/v2_s{x}.pkl") for x in SEEDS]; VS = [load(f"rev/v2stress_s{x}.pkl") for x in SEEDS]
    conds = [(None, "Nominal"), (("tail", 3.0), "Student $t$ noise, 3 degrees of freedom"), (("noise", 2.0), "Noise $\\times2$"),
             (("corr", 10.0), "GNSS correlation time $\\times10$"), (("turb", 1.0), "Turbulence, \\SI{1}{N}"),
             (("gain", 0.55), "Guidance gains $\\times0.55$")]
    lines = []
    for sh, nm in conds:
        cells = [nm]
        for w in ("s", "r"):
            if sh is None:
                j = ("B", "masq", w, "extrap", None, 0.25); rs = [r[j] for r in V if r and j in r]
            else:
                j = ("B", "masq", w, "extrap", None, 0.25, sh); rs = [r[j] for r in VS if r and j in r]
            for key in ("spoof", "drift", "probe_frac"):
                cells.append(ms([x[key] for x in rs]) if rs else "--")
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


if __name__ == "__main__":
    main()
    curve_table(); stress_table()
    pv = main_table()
    N = json.load(open(os.path.join(RES, "rev/numbers.json")))
    N["table1_p"] = pv
    json.dump(N, open(os.path.join(RES, "rev/numbers.json"), "w"), indent=1, default=float)
    print({k: round(v[0], 4) for k, v in pv.items()})
