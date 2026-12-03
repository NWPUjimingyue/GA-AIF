"""Step 45: tables of stage 4 (Tables S10 to S15 of the supplement).

tab_main.tex      Table S10: scripted threats of the test set; comparators of the benchmark (sweep, step 18 and 20) and
                  GA-AIF of stage 4 (rev/r3test_s<seed>.pkl, step 42); Holm-corrected paired permutation
                  tests of the episode accuracy against GA-AIF with the random probe.
tab_curve.tex     passive methods with 12 and 52 red team records, own and validation operating point, both conditions
tab_masqfull.tex  GA-AIF on all masquerade sets, own and validation operating point, probing shares, recall by delay
tab_rules.tex     trigger rules on one pair and on two pairs
tab_stress.tex    model mismatch on the turbulent masquerade set of A0

Data: results/rev/numbers3.json (step 43) and the run files of step 42.
usage: python -m experiments.s45_round3_tables
"""
import json
import os

import numpy as np

import config
from experiments.s43_round3_numbers import L, SEEDS, perm, holm, KAPPA, KAPW

PAPER = str(config.PAPER)
N = None


def fmt(v, nd=1):
    if v is None:
        return "--"
    return (f"{{:.{nd}f}}".format(v[0])) + r"\sd{" + (f"{{:.{nd}f}}".format(v[1])) + "}"


def f0(v):
    return "--" if v is None else f"{v[0]:.0f}"


def ms(v, mult=100.0, nd=1):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [round(float(mult * np.mean(v)), nd), round(float(mult * np.std(v)), nd)]


def write(name, tex):
    open(os.path.join(PAPER, name), "w").write(tex)
    print("written", name, flush=True)


# ----------------------------------------------------------------------------- Table S10
def main_table():
    SW = "sweep"
    rows = [("XGBoost", "XGB"), ("RF", "RF"), ("TCN", "TCN"), ("InceptionTime", "D:InceptionTime"),
            ("PatchTST", "D:PatchTST"), ("TimesNet", "D:TimesNet"), ("MLP", "MLP"), ("AC-VAEGAN cl.", "ACVAEGAN"),
            ("EDL", "B:EDL"), ("TMC", "B:TMC"), ("EK-NN", "B:EKNN"), ("Passive GA-AIF", "P"),
            ("GA-AIF, sine", "V:s"), ("GA-AIF, random", "V:r")]
    I = [L(f"{SW}/iid_n2_s{s}.pkl") for s in SEEDS]
    T = [L(f"rev/r3test_s{s}.pkl") for s in SEEDS]

    def res(key):
        out = []
        for s in SEEDS:
            if key.startswith("D:"):
                out.append(L(f"{SW}/deep_iid_s{s}_{key[2:]}.pkl"))
            elif key.startswith("B:"):
                r = L(f"{SW}/belief_iid_s{s}.pkl"); out.append(r[key[2:]]["test"] if r and key[2:] in r else None)
            elif key.startswith("V:"):
                j = ("B", "test", key[2:], "extrap", "calm", KAPW[key[2:]], None)
                out.append(T[s][j] if T[s] and j in T[s] else None)
            elif key == "P":
                out.append(T[s][("passive", "test")] if T[s] and ("passive", "test") in T[s] else None)
            else:
                out.append(I[s][key] if I[s] and key in I[s] else None)
        return out
    R = {nm: res(key) for nm, key in rows}
    cols = [("mech_f1", 100, 1), ("dom_acc", 100, 1), ("grade_acc", 100, 1), ("pres_f1", 100, 1), ("delay", 1, 2),
            ("fa_frame", 100, 1)]
    ref = [{r["i"]: float(r["c_hat"] == r["c"]) for r in x["rows"]} for x in R["GA-AIF, random"] if x]
    ps = {}
    for nm, _ in rows:
        if nm != "GA-AIF, random":
            O = [{r["i"]: float(r["c_hat"] == r["c"]) for r in x["rows"]} for x in R[nm] if x]
            ps[nm] = perm(ref, O)[0] if (O and ref) else np.nan
    adj = holm(ps)
    lines = []
    for nm, _ in rows:
        cells = [nm + (r"$^{\dagger}$" if adj.get(nm, 1.0) < 0.05 else "")]
        for c, mult, nd in cols:
            v = [x["score"][c] for x in R[nm] if x]
            cells.append(fmt(ms(v, mult, nd), nd) if v else "--")
        lines.append(" & ".join(cells) + r" \\")
        if nm in ("TimesNet", "AC-VAEGAN cl.", "EK-NN"):
            lines.append(r"\addlinespace[3pt]")
    tex = r"""\begin{table}[!t]
\centering
\caption{Attribution and detection of scripted threats on the test set (percent, mean and standard deviation over five seeds; delay in seconds; FA: share of nominal flight time under a false alarm; cl.: classifier; $^{\dagger}$ episode accuracy differs from GA-AIF with the random probe, paired permutation test over episodes with Holm's correction, $p<0.05$)}\label{tab:main}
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
    write("tab_main.tex", tex)
    return {k: dict(p=ps[k], p_holm=adj.get(k)) for k in ps}


# ----------------------------------------------------------------------------- Table S: passive methods
PASSIVE = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("MLP", "MLP"),
           ("ACVAEGAN", "AC-VAEGAN classifier"), ("EDL", "EDL"), ("TMC", "TMC"), ("EKNN", "EK-NN"),
           ("AIF", "Passive GA-AIF")]


def curve_table():
    P = N["passive"]; A = N["active"]
    blocks = []
    for mode, mlab in (("extrap", "compensating spoofer"), ("predict", "anticipating spoofer")):
        blocks.append(r"\multicolumn{9}{@{}l}{Reshaped spoofing with the " + mlab + r"} \\")
        for n in (12, 52):
            for m, lab in PASSIVE:
                cells = [f"{lab}, {n}"]
                for cond in ("calm", "turb"):
                    for At in ("A0", "A1", "A2"):
                        e = P.get(f"{m}|{n}|{cond}|{At}|{mode}")
                        cells.append(f"{f0(e['spoof'])}/{f0(e['spoof_val'])}" if e else "--")
                    e = P.get(f"{m}|{n}|{cond}|A0|{mode}")
                    cells.append(f"{f0(e['drift'])}/{f0(e['drift_val'])}" if e else "--")
                blocks.append(" & ".join(cells) + r" \\")
            blocks.append(r"\addlinespace[2pt]")
        for w, wl in (("s", "sine"), ("r", "random")):
            cells = [f"GA-AIF, {wl}, 12"]
            for cond in ("calm", "turb"):
                for At in ("A0", "A1", "A2"):
                    e = A.get(f"{cond}|{At}|{mode}|{w}")
                    cells.append(f"{f0(e['spoof'])}/{f0(e.get('spoof_val'))}" if e else "--")
                e = A.get(f"{cond}|A0|{mode}|{w}")
                cells.append(f"{f0(e['drift'])}/{f0(e.get('drift_val'))}" if e else "--")
            blocks.append(" & ".join(cells) + r" \\")
        blocks.append(r"\midrule")
    blocks = blocks[:-1]
    tex = r"""\begin{table*}[!t]
\centering
\caption{Recall of reshaped spoofing of the attackers A0, A1 and A2 and recall of drift on the set of A0 by the passive methods with 12 or 52 red team records and by GA-AIF with 12 records, at the own and at the validation operating point (own/validation; percent, mean over five seeds). The validation operating point fixes the threshold of the pair at a drift recall of 96\% on the validation set of the same attacker, spoofer and condition}\label{tab:curve}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Calm air} & \multicolumn{4}{c}{Turbulence, \SI{1}{N}} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Method, records & A0 & A1 & A2 & Drift & A0 & A1 & A2 & Drift \\
\midrule
""" + "\n".join(blocks) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    write("tab_curve.tex", tex)


# ----------------------------------------------------------------------------- Table S: GA-AIF on the masquerade sets
def masq_table():
    A = N["active"]; lines = []
    for cond, cl in (("calm", "Calm air"), ("turb", "Turbulence")):
        for w, wl in (("s", "Sine"), ("r", "Random")):
            for mode, ml in (("extrap", "compensating"), ("predict", "anticipating")):
                cells = [f"{cl}, {wl.lower() if cond else wl}, {ml}"]
                for At in ("A0", "A1", "A2"):
                    e = A.get(f"{cond}|{At}|{mode}|{w}")
                    if not e:
                        cells += ["--"] * 3; continue
                    cells += [f"{f0(e['spoof'])}/{f0(e.get('spoof_val'))}", f"{f0(e['drift'])}/{f0(e.get('drift_val'))}",
                              f"{f0(e['probe_spoof'])}/{f0(e['probe_drift'])}/{f0(e['probe_nom'])}"]
                lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{@{}l}{Recall of reshaped spoofing of A0 by delay (own operating point)} \\")
    lines.append(r"Condition, probe, spoofer & \multicolumn{2}{c}{$\tau$ 0.02--0.1 s} & \multicolumn{2}{c}{$\tau$ 0.1--0.2 s} & "
                 r"\multicolumn{2}{c}{$\tau$ 0.2--0.3 s} & \multicolumn{2}{c}{$\tau$ 0.3--0.4 s} & $\tau$ 0.4--0.5 s \\")
    for cond, cl in (("calm", "Calm air"), ("turb", "Turbulence")):
        for w, wl in (("s", "sine"), ("r", "random")):
            for mode, ml in (("extrap", "compensating"), ("predict", "anticipating")):
                e = A.get(f"{cond}|A0|{mode}|{w}")
                b = e["bins"] if e else [None] * 5
                cells = [f"{cl}, {wl}, {ml}"] + [r"\multicolumn{2}{c}{" + fmt(x) + "}" for x in b[:4]] + [fmt(b[4])]
                lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Closed-loop attribution of the masquerade sets by GA-AIF at $\kappa_\pi=0.15$ (percent, mean over five seeds; recall of reshaped spoofing and of drift at the own and at the validation operating point, share of the flight time under a probe in the reshaped spoofing, drift and nominal episodes, and recall of reshaped spoofing of A0 by the delay of the spoofer, with standard deviations). The settings of one set share its drift episodes, so the drift recalls differ between them only through the probes}\label{tab:masqfull}
\footnotesize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{A0, red team generator} & \multicolumn{3}{c}{A1, independent} & \multicolumn{3}{c}{A2, adapted} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Condition, probe, spoofer & Spoofing & Drift & Probing & Spoofing & Drift & Probing & Spoofing & Drift & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    write("tab_masqfull.tex", tex)


# ----------------------------------------------------------------------------- Table S: trigger rules
TRIG = [("random", 1.0 / 88, "Random times"), ("periodic", 167, "Periodic"), ("entropy", KAPPA, "Entropy above $\\kappa_\\pi$"),
        ("alarm", 0.5, "Alarm"), ("drift", None, "Passive belief attributes drift")]
MP = [("drift", None, "Passive belief attributes drift"), ("pairs", None, "Passive belief attributes a benign cause"),
      ("entropy", KAPPA, "Entropy above $\\kappa_\\pi$"), ("alarm", 0.5, "Alarm"), ("random", 1.0 / 88, "Random times"),
      ("periodic", 167, "Periodic")]


def key(*a):
    return "|".join(map(str, a))


def rules_table():
    T, M, A = N["trig"], N["mp"], N["active"]
    lines = [r"\multicolumn{9}{@{}l}{One confusable pair: masquerade set of A0, random navigation probe} \\",
             r"Rule & \multicolumn{2}{c}{Spoofing, comp.} & \multicolumn{2}{c}{Spoofing, antic.} & \multicolumn{2}{c}{Drift} & \multicolumn{2}{c}{Probing, nominal} \\"]
    rows = [("Expected free energy", A.get("turb|A0|extrap|r"), A.get("turb|A0|predict|r"))]
    for tr, par, lab in TRIG:
        ex = ("trig", tr, par)
        rows.append((lab, T.get(key("B", "A0", "r", "extrap", "turb", KAPPA, ex)), T.get(key("B", "A0", "r", "predict", "turb", KAPPA, ex))))
    for lab, ec, ep in rows:
        lines.append(" & ".join([lab, r"\multicolumn{2}{c}{" + fmt(ec and ec["spoof"]) + "}", r"\multicolumn{2}{c}{" + fmt(ep and ep["spoof"]) + "}",
                                 r"\multicolumn{2}{c}{" + fmt(ec and ec["drift"]) + "}", r"\multicolumn{2}{c}{" + fmt(ec and ec["probe_nom"]) + "}"]) + r" \\")
    rr = N.get("rule", {})
    for thr, lab in (("", "Drift rule with outcome threshold"), ("_val", "Same, validation threshold")):
        ec, ep = rr.get("extrap", {}), rr.get("predict", {})
        lines.append(" & ".join([lab, r"\multicolumn{2}{c}{" + fmt(ec.get("spoof" + thr)) + "}", r"\multicolumn{2}{c}{" + fmt(ep.get("spoof" + thr)) + "}",
                                 r"\multicolumn{2}{c}{" + fmt(ec.get("drift" + thr)) + "}", r"\multicolumn{2}{c}{--}"]) + r" \\")
    lines += [r"\midrule", r"\multicolumn{9}{@{}l}{Two confusable pairs: navigation and viewpoint probes, compensating spoofer} \\",
              r"Rule & Spoofing & Drift & Low vis. & Patch, trigger & Mean & Nav. probes & View probes & Probing, nominal \\"]
    for mode in ("extrap",):
        rws = [("Expected free energy", M.get(key("B", "mp", "r", mode, "turb", KAPPA, None)))]
        for tr, par, lab in MP:
            rws.append((lab, M.get(key("B", "mp", "r", mode, "turb", KAPPA, ("trig", tr, par, "both")))))
        for lab, e in rws:
            if not e:
                lines.append(lab + r" & -- & -- & -- & -- & -- & -- & -- & -- \\"); continue
            mean = None
            if e.get("pair_nav") and e.get("pair_view"):
                mean = [round(0.5 * (e["pair_nav"][0] + e["pair_view"][0]), 1), round(0.5 * (e["pair_nav"][1] + e["pair_view"][1]), 1)]
            lines.append(" & ".join([lab, fmt(e.get("spoof")), fmt(e.get("drift")), fmt(e.get("lowvis")), fmt(e.get("detector")),
                                     fmt(mean), fmt(e.get("n_nav"), 2), fmt(e.get("n_view"), 2), fmt(e.get("probe_nom"))]) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Trigger rules against expected free energy in turbulence (percent and probes per episode, mean and standard deviation over five seeds, own operating points). Probing: share of the flight time of the nominal episodes under a probe}\label{tab:rules}
\footnotesize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}
\toprule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    write("tab_rules.tex", tex)


# ----------------------------------------------------------------------------- Table S: model mismatch
def stress_table():
    from experiments.s34_probe_v2 import STRESS
    S, A = N["stress"], N["active"]
    names = {"tail": "Student $t$ noise, 3 degrees of freedom", "noise": "Noise $\\times2$",
             "corr": "GNSS correlation time $\\times10$", "gain": "Guidance gains $\\times0.55$"}
    lines = []
    base = [A.get("turb|A0|extrap|s"), A.get("turb|A0|extrap|r")]
    lines.append(" & ".join(["Turbulence, no mismatch"] + [fmt(b and b[k]) for b in base for k in ("spoof", "drift", "probe")]) + r" \\")
    for sh in STRESS:
        if sh[0] == "turb":
            continue
        cells = [names.get(sh[0], str(sh))]
        for w in ("s", "r"):
            e = S.get(key("B", "A0", w, "extrap", "turb", KAPW[w], ("shift",) + tuple(sh)))
            cells += [fmt(e and e[k]) for k in ("spoof", "drift", "probe")]
        lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{GA-AIF on the masquerade set of A0 in turbulence against the compensating spoofer under model mismatches, without retraining or retuning (percent, mean and standard deviation over five seeds)}\label{tab:stress}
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
    write("tab_stress.tex", tex)


def main():
    global N
    N = json.load(open(os.path.join(config.RESULTS, "rev", "numbers3.json")))
    out = {}
    out["main"] = main_table()
    curve_table(); masq_table(); rules_table(); stress_table()
    json.dump(out, open(os.path.join(config.RESULTS, "rev", "tables3.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
