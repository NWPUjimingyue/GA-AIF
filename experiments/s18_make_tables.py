"""Step 18: collect the repeated runs and write the result tables of the paper (LaTeX).

Tables (mean and standard deviation over seeds, best values in bold):
    main_table      Table I  attribution and detection on the test set          (steps 13, 14)
    masq_table      Table II    attribution of the masquerade pair                 (step 14)
    quality_table   Table S8   quality of the synthetic evidence                  (step 15)
    ablation_table  Table III    ablation M1 to M12                                  (steps 13, 14)
    robust_table    Table S11     attacker checkpoints and delays                    (step 16)
    time_table      Table S12   training and test time                             (step 17)

usage: python -m experiments.s18_make_tables [table,...]       (default: all)
Outputs: paper/tab_*.tex
"""
import os
import sys
import pickle

import numpy as np

import config

RES = str(config.RESULTS)
SW = f"{RES}/sweep"; GQ = f"{RES}/genq"; FU = f"{RES}/further"
PAPER = str(config.PAPER)


def load(p):
    """Load a pickle if it exists."""
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def runs(proto, n, seeds):
    """Repeated runs of step 13 that exist."""
    return [r for r in (load(f"{SW}/{proto}_n{n}_s{s}.pkl") for s in seeds) if r is not None]


DEEP = ("InceptionTime", "PatchTST", "TimesNet")


def deep(proto, seeds, name):
    """Deep comparator runs of step 20 that exist."""
    return [r for r in (load(f"{SW}/deep_{proto}_s{s}_{name}.pkl") for s in seeds) if r is not None]


def rts(proto, seeds):
    """Red team runs of step 14 that exist."""
    return [r for r in (load(f"{SW}/rt_{proto}_s{s}.pkl") for s in seeds) if r is not None]


def intel(sc):
    """Intelligence pair score (patch and backdoor versus low visibility)."""
    return 0.5 * (sc["patch_vs_camo"] + sc["bkdr_vs_camo"])


def rec(rows, c):
    """Recall of mechanism c over episode rows."""
    r = [x for x in rows if x["c"] == c]
    return float(np.mean([x["c_hat"] == c for x in r])) if r else np.nan


def ms(vals, mult=100, fmt="{:.1f}", bold=False):
    """LaTeX 'mean +- std' of a list of values."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "--"
    m = fmt.format(mult * v.mean()); s = fmt.format(mult * v.std(ddof=0)) if len(v) > 1 else None
    m = r"\textbf{" + m + "}" if bold else m
    return m if s is None else m + r"\sd{" + s + "}"


def rank_marks(means, fmt="{:.1f}", mult=100, higher=True):
    """Best (bold) and second best (underlined) of a column, compared as printed: dict key -> 'b', 'u' or ''."""
    shown = {k: float(fmt.format(mult * v)) for k, v in means.items() if v is not None and np.isfinite(v)}
    levels = sorted(set(shown.values()), reverse=higher)
    out = {}
    for k in means:
        v = shown.get(k)
        out[k] = "b" if v is not None and v == levels[0] else ("u" if v is not None and len(levels) > 1 and v == levels[1] else "")
    return out


def msm(vals, mark="", mult=100, fmt="{:.1f}"):
    """'mean +- std' with the mark of rank_marks."""
    s = ms(vals, mult, fmt)
    if mark and s != "--":
        m, _, rest = s.partition(r"\sd{")
        m = (r"\textbf{" if mark == "b" else r"\underline{") + m + "}"
        s = m + (r"\sd{" + rest if rest else "")
    return s


def belief(proto, seeds, extra=False):
    """Belief reasoning runs of step 25 (``extra``: the frame classifiers and the MLP likelihood)."""
    return [load(f"{SW}/belief_{'extra_' if extra else ''}{proto}_s{s}.pkl") for s in seeds]


def bactive(proto, seeds, name):
    """Closed-loop runs of step 26."""
    return [load(f"{SW}/belief_active_{proto}_s{s}_{name}.pkl") for s in seeds]


def getsc(run, key, sub=None):
    """Score dict of a run (optionally of a sub-result)."""
    if run is None or key not in run:
        return None
    d = run[key] if sub is None else run[key].get(sub)
    return None if d is None else d["score"]


# --------------------------------------------------------------------------- main table
def main_table():
    """Table I."""
    I = runs("iid", 2, range(5)); H = runs("heldout", 2, range(3))
    RI = rts("iid", range(5)); RH = rts("heldout", range(3))
    rows = [("XGBoost", "XGB"), ("Random forest", "RF"), ("TCN", "TCN")] + [(m, "D:" + m) for m in DEEP] + [("MLP", "MLP"), ("AC-VAEGAN classifier", "ACVAEGAN"),
            ("EDL", "B:EDL"), ("TMC", "B:TMC"), ("EK-NN", "B:EKNN"),
            ("Passive GA-AIF, mixture", "AIF-GMM"), ("Passive GA-AIF", "AIF"),
            ("Passive GA-AIF + RT", "RT"), ("Passive GA-AIF + RT + BR", "B:AIF-RT-B"),
            ("Active GA-AIF + RT", "ACT"), ("Active GA-AIF + RT + BR", "ACTB")]

    def scores(R, RR, key):
        proto, seeds = ("iid", range(5)) if R is I else ("heldout", range(3))
        if key.startswith("D:"):
            return [r["score"] for r in deep(proto, seeds, key[2:])]
        if key.startswith("B:"):
            return [r[key[2:]]["test"]["score"] for r in belief(proto, seeds) if r is not None and key[2:] in r]
        if key == "ACTB":
            return [r["active_k0.5"]["test"]["score"] for r in bactive(proto, seeds, "AIF-RT-B") if r is not None]
        if key == "RT":
            return [r["AIF-RT"]["test"]["score"] for r in RR]
        if key == "ACT":
            return [r["AIF-RT"]["active_k0.5"]["test"]["score"] for r in RR if "test" in r["AIF-RT"]["active_k0.5"]]
        return [r[key]["score"] for r in R if key in r]

    cols_i = [("mech_f1", 100, "{:.1f}", max), ("dom_acc", 100, "{:.1f}", max), ("grade_acc", 100, "{:.1f}", max),
              ("pres_f1", 100, "{:.1f}", max), ("delay", 1, "{:.2f}", min), ("intel", 100, "{:.1f}", max)]
    cols_h = [("mech_f1", 100, "{:.1f}", max), ("dom_acc", 100, "{:.1f}", max), ("pres_f1", 100, "{:.1f}", max), ("intel", 100, "{:.1f}", max)]
    table = {}
    for nm, key in rows:
        table[nm] = (scores(I, RI, key), scores(H, RH, key))
    marks = {}
    for which, cols in ((0, cols_i), (1, cols_h)):
        for c, mult, fmt, best in cols:
            vals = {nm: np.mean([intel(s) if c == "intel" else s[c] for s in table[nm][which]]) if table[nm][which] else None
                    for nm, _ in rows}
            marks[(which, c)] = rank_marks(vals, fmt, mult, higher=best is max)
    lines = []
    for nm, key in rows:
        cells = [nm]
        for which, cols in ((0, cols_i), (1, cols_h)):
            S = table[nm][which]
            for c, mult, fmt, best in cols:
                v = [intel(s) if c == "intel" else s[c] for s in S]
                cells.append(msm(v, marks[(which, c)][nm], mult, fmt))
        lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Attribution and detection on the test set in the default regime (percent, mean and standard deviation over seeds; delay in seconds; best in bold, second best underlined). RT marks the red team and BR belief reasoning}\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
 & \multicolumn{6}{c}{Independent protocol (five seeds)} & \multicolumn{4}{c}{Held-out mission (three seeds)} \\
\cmidrule(lr){2-7}\cmidrule(l){8-11}
Method & Mech. F1 & Domain & Grade & Presence F1 & Delay & Intel. pair & Mech. F1 & Domain & Presence F1 & Intel. pair \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(f"{PAPER}/tab_main.tex", "w").write(tex)
    print("main table: iid seeds", len(I), "heldout", len(H), "rt iid", len(RI), "rt heldout", len(RH))
    for nm, _ in rows:
        S = table[nm][0]
        if S:
            print(f"  {nm:40s} mechF1 {np.mean([s['mech_f1'] for s in S]):.3f} pres {np.mean([s['pres_f1'] for s in S]):.3f} intel {np.mean([intel(s) for s in S]):.3f}")
    return table


# --------------------------------------------------------------------------- masquerade table
_DEEP_CACHE = {}


def _deep_masq(r, m):
    """Masquerade rows of deep comparator m for the seed of run r (matched by position in the seed list)."""
    if m not in _DEEP_CACHE:
        _DEEP_CACHE[m] = [load(f"{SW}/deep_iid_s{s}_{m}.pkl") for s in range(5)]
    i = _SEED_POS.get(id(r))
    d = _DEEP_CACHE[m][i] if i is not None else None
    return d["masq"]["rows"] if d is not None and "masq" in d else None


_SEED_POS = {}
def masq_table():
    """Table II."""
    I = runs("iid", 2, range(5)); RI = rts("iid", range(5)); B = belief("iid", range(5))
    BA = {nm: bactive("iid", range(5), nm) for nm in ("AIF-B", "AIF-RT-B")}
    _SEED_POS.clear(); _SEED_POS.update({id(r): i for i, r in enumerate(I)})
    ck, no = r"\checkmark", "--"

    def pas(key):
        return lambda i, r, rt: (B[i][key]["masq"]["rows"], None) if B[i] is not None else (None, None)

    def act(src, key, kap):
        tag = f"active_k{kap:g}"
        if src == "rt":
            return lambda i, r, rt: (rt[key][tag]["masq"]["rows"], rt[key][tag]["masq"]["probe_frac"]) if rt else (None, None)
        return lambda i, r, rt: ((BA[key][i][tag]["masq"]["rows"], BA[key][i][tag]["masq"]["probe_frac"])
                                 if BA[key][i] is not None else (None, None))
    spec = [("Random forest", no, no, no, lambda i, r, rt: (r["RF"]["masq"]["rows"], None)),
            ("Random forest", ck, no, no, lambda i, r, rt: (rt["RF-RT"]["masq"]["rows"], None)),
            ("InceptionTime", no, no, no, lambda i, r, rt: (_deep_masq(r, "InceptionTime"), None)),
            ("PatchTST", no, no, no, lambda i, r, rt: (_deep_masq(r, "PatchTST"), None)),
            ("TimesNet", no, no, no, lambda i, r, rt: (_deep_masq(r, "TimesNet"), None)),
            ("EDL", no, no, no, pas("EDL")), ("EDL", ck, no, no, pas("EDL-RT")), ("TMC", no, no, no, pas("TMC")),
            ("TMC", ck, no, no, pas("TMC-RT")), ("EK-NN", no, no, no, pas("EKNN")), ("EK-NN", ck, no, no, pas("EKNN-RT")),
            ("AC-VAEGAN classifier", no, no, no, lambda i, r, rt: (r["ACVAEGAN"]["masq"]["rows"], None)),
            ("AC-VAEGAN classifier", ck, no, no, lambda i, r, rt: (rt["ACVAEGAN-RT"]["masq"]["rows"], None)),
            ("Passive GA-AIF", no, no, no, lambda i, r, rt: (rt["AIF"]["masq"]["rows"], None)),
            ("Passive GA-AIF", ck, no, no, lambda i, r, rt: (rt["AIF-RT"]["masq"]["rows"], None)),
            ("Passive GA-AIF", no, ck, no, pas("AIF-B")),
            ("Passive GA-AIF", ck, ck, no, pas("AIF-RT-B"))]
    for kap in (0.25, 0.5):
        spec += [("Active GA-AIF", no, no, f"{kap:g}", act("rt", "AIF", kap)),
                 ("Active GA-AIF", ck, no, f"{kap:g}", act("rt", "AIF-RT", kap)),
                 ("Active GA-AIF", no, ck, f"{kap:g}", act("b", "AIF-B", kap)),
                 ("Active GA-AIF", ck, ck, f"{kap:g}", act("b", "AIF-RT-B", kap))]
    n = min(len(I), len(RI))
    vals = []
    for nm, rt_, br, kap, fn in spec:
        sp, dr, pf = [], [], []
        for i, (r, rt) in enumerate(zip(I[:n], RI[:n])):
            try:
                rows, p = fn(i, r, rt)
            except (KeyError, TypeError, IndexError):
                rows, p = None, None
            if rows is None:
                continue
            sp.append(rec(rows, 6)); dr.append(rec(rows, 4))
            if p is not None:
                pf.append(p)
        vals.append((sp, dr, pf))
    mk = rank_marks({j: (np.mean(v[0]) if v[0] else None) for j, v in enumerate(vals)})
    lines = []
    for j, ((nm, rt_, br, kap, fn), (sp, dr, pf)) in enumerate(zip(spec, vals)):
        lines.append(" & ".join([nm, rt_, br, kap, msm(sp, mk[j]), ms(dr), ms(pf) if pf else no]) + r" \\")
        if nm == "TimesNet" or (nm == "EK-NN" and rt_ == ck) or (nm == "AC-VAEGAN classifier" and rt_ == ck) or (nm == "Passive GA-AIF" and rt_ == ck and br == ck) \
                or (nm == "Active GA-AIF" and rt_ == ck and br == ck and kap == "0.25"):
            lines.append(r"\addlinespace")
    tex = r"""\begin{table}[!t]
\centering
\caption{Attribution of the masquerade pair in closed loop (percent, mean and standard deviation over five seeds; best in bold, second best underlined). RT marks the red team and BR belief reasoning}\label{tab:masq}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & RT & BR & $\kappa_\pi$ & Spoofing & Drift & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(f"{PAPER}/tab_masq.tex", "w").write(tex)
    print("masq table seeds", n)
    for (nm, rt_, br, kap, fn), (sp, dr, pf) in zip(spec, vals):
        print(f"  {nm:22s} rt={rt_!s:10s} br={br!s:10s} k={kap:5s} spoof {np.mean(sp) if sp else np.nan:.3f} "
              f"drift {np.mean(dr) if dr else np.nan:.3f} probe {np.mean(pf) if pf else np.nan:.3f} n={len(sp)}")


# --------------------------------------------------------------------------- synthetic evidence quality
def quality_table():
    """Table S8."""
    G = [g for g in (load(f"{GQ}/genq_n2_s{s}.pkl") for s in range(3)) if g is not None and "quality" in g]
    if not G:
        print("no quality runs yet"); return
    names = ["Real (training pool)", "Jitter", "SMOTE", "CVAE", "AC-GAN", "VAE-GAN", "AC-VAEGAN"]
    lines = []
    keys = [("gan_train", 100, "{:.1f}", max), ("gan_test", 100, "{:.1f}", max), ("f1", 100, "{:.1f}", max),
            ("AD", 1, "{:.3f}", min), ("CS", 1, "{:.3f}", max), ("PCC", 1, "{:.3f}", max), ("MMD", 1, "{:.3f}", min)]
    def val(g, nm, k):
        q = g["quality"][nm]
        if k == "f1":
            return 2 * q["gan_train"] * q["gan_test"] / (q["gan_train"] + q["gan_test"])
        return q[k]
    gens = ["CVAE", "AC-GAN", "VAE-GAN", "AC-VAEGAN"]
    best = {k: b([np.mean([val(g, nm, k) for g in G]) for nm in gens]) for k, _, _, b in keys}
    for nm in names:
        cells = [nm]
        for k, mult, fmt, b in keys:
            v = [val(g, nm, k) for g in G]
            cells.append(ms(v, mult, fmt, bold=(nm in gens and abs(np.mean(v) - best[k]) < 1e-12)))
        aug = [g["aug"][nm]["mech_f1"] for g in G] if nm in G[0]["aug"] else ([g["aug"]["None"]["mech_f1"] for g in G] if nm == names[0] else [])
        cells.append(ms(aug))
        lines.append(" & ".join(cells) + r" \\")
        if nm == names[0] or nm == "SMOTE":
            lines.append(r"\midrule")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Quality of synthetic evidence for the scarce states and augmentation in the default regime (mean and standard deviation over three seeds; HM is the harmonic mean of GAN-train and GAN-test, and bold marks the best generative model)}\label{tab:quality}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Source & GAN-train (\%) & GAN-test (\%) & HM (\%) & AD & CS & PCC & MMD & Augmented F1 (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(f"{PAPER}/tab_quality.tex", "w").write(tex)
    print("quality seeds", len(G))


# --------------------------------------------------------------------------- computational cost
def time_table():
    """Table S12."""
    T = load(f"{RES}/further/timing.pkl")
    if T is None:
        print("no timing yet"); return
    rows = [("XGB", "XGBoost"), ("RF", "Random forest"), ("TCN", "TCN"), ("MLP", "MLP"),
            ("ACVAEGAN", "AC-VAEGAN classifier"), ("GA-AIF", "Passive GA-AIF")]
    lines = []
    for k, nm in rows:
        if k in T:
            lines.append(f"{nm} & {T[k]['train']:.0f} & {1e3 * T[k]['test_ms']:.1f} \\\\")
        if k == "TCN":                      # deep comparators: first seed of step 20 (fit and one pass over the test set)
            for m in DEEP:
                d = load(f"{SW}/deep_iid_s0_{m}.pkl")
                if d is not None:
                    lines.append(f"{m} & {d['time']:.0f} & {1e6 * d['time_frame']:.1f} \\\\")
    tex = r"""\begin{table}[!t]
\centering
\caption{Training time and test time per frame}\label{tab:time}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcc@{}}
\toprule
Method & Training (s) & Test ($\mu$s per frame) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(f"{PAPER}/tab_time.tex", "w").write(tex)
    print(tex); print("filter step ms", T.get("filter_step_ms"), "efe ms", T.get("efe_ms"))





# --------------------------------------------------------------------------- ablation
def ablation_table():
    """Table III: the components of GA-AIF, including belief reasoning, and the utility u65 of the cautious report."""
    from method import evidential as EV
    RI = rts("iid", range(5)); B = belief("iid", range(5)); X = belief("iid", range(5), extra=True)
    A = {nm: bactive("iid", range(5), nm) for nm in ("AIF", "AIF-RT", "AIF-RT-state", "AIF-B", "AIF-RT-B")}
    seeds = [i for i in range(5) if i < len(RI) and B[i] is not None and X[i] is not None
             and all(A[nm][i] is not None for nm in A)]
    if not seeds:
        print("no ablation runs yet"); return
    ck = r"\checkmark"

    def passive(src, key):                       # test score, masquerade rows, u65
        def f(i):
            d = (X if src == "x" else B)[i][key]
            return d["test"]["score"], d["masq"]["rows"], d["cautious"]["masq"]["u65"], None, None
        return f

    def active(key, eps_key, test):              # closed loop at kappa = 0.5
        def f(i):
            m = A[key][i]["active_k0.5"]["masq"]
            eps = B[i][eps_key]["cautious"]["eps"]
            u = EV.utility(EV.cautious_sets(m["P"], eps), m["y"])["u65"]
            ts = test(i)
            return ts["score"], m["rows"], u, m["probe_frac"], ts["probe_frac"]
        return f
    rt_test = lambda key: (lambda i: RI[i][key]["active_k0.5" if key != "state" else "state_k0.5"]["test"]
                           if key != "state" else RI[i]["AIF-RT"]["state_k0.5"]["test"])
    spec = [  # name, prior, adversarial likelihood, red team, belief reasoning, probing, mechanism-level gain, getter
        ("M1", "", "", "", "", "", "", passive("x", "MLP")),
        ("M2", "", ck, "", "", "", "", passive("x", "ACVAEGAN")),
        ("M3", ck, "", "", "", "", "", passive("x", "AIF-MLP")),
        ("M4", ck, ck, "", "", "", "", passive("b", "AIF")),
        ("M5", ck, ck, ck, "", "", "", passive("b", "AIF-RT")),
        ("M6", ck, ck, "", ck, "", "", passive("b", "AIF-B")),
        ("M7", ck, ck, ck, ck, "", "", passive("b", "AIF-RT-B")),
        ("M8", ck, ck, "", "", ck, ck, active("AIF", "AIF", lambda i: RI[i]["AIF"]["active_k0.5"]["test"])),
        ("M9", ck, ck, ck, "", ck, "", active("AIF-RT-state", "AIF-RT", lambda i: RI[i]["AIF-RT"]["state_k0.5"]["test"])),
        ("M10", ck, ck, ck, "", ck, ck, active("AIF-RT", "AIF-RT", lambda i: RI[i]["AIF-RT"]["active_k0.5"]["test"])),
        ("M11", ck, ck, "", ck, ck, ck, active("AIF-B", "AIF-B", lambda i: A["AIF-B"][i]["active_k0.5"]["test"])),
        ("M12", ck, ck, ck, ck, ck, ck, active("AIF-RT-B", "AIF-RT-B", lambda i: A["AIF-RT-B"][i]["active_k0.5"]["test"]))]
    out = []
    for nm, *flags, get in spec:
        R = [get(i) for i in seeds]
        f1 = [r[0]["mech_f1"] for r in R]; sp = [rec(r[1], 6) for r in R]
        pa = [np.mean([x["c_hat"] == x["c"] for x in r[1] if x["c"] in (4, 6)]) for r in R]
        u = [r[2] for r in R]; pf = [r[3] for r in R if r[3] is not None]; pt = [r[4] for r in R if r[4] is not None]
        out.append((nm, flags, f1, pt, sp, pa, u, pf))
    mk = [rank_marks({o[0]: np.mean(o[k]) for o in out}) for k in (2, 4, 5, 6)]
    lines = []
    for nm, flags, f1, pt, sp, pa, u, pf in out:
        cells = [nm] + flags + [msm(f1, mk[0][nm]), ms(pt) if pt else "--", msm(sp, mk[1][nm]), msm(pa, mk[2][nm]),
                                msm(u, mk[3][nm]), ms(pf) if pf else "--"]
        lines.append(" & ".join(cells) + r" \\")
        print(f"  {nm}: testF1 {np.mean(f1):.3f} test probe {np.mean(pt) if pt else 0:.3f} spoof {np.mean(sp):.3f} "
              f"pair {np.mean(pa):.3f} u65 {np.mean(u):.3f} probe {np.mean(pf) if pf else 0:.3f}")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Ablation study on the independent protocol (percent, mean and standard deviation over five seeds; best in bold, second best underlined)}\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & Temporal & Adversarial & Red & Belief & & Mechanism & \multicolumn{2}{c}{Test set} & \multicolumn{4}{c}{Masquerade set} \\
\cmidrule(lr){8-9}\cmidrule(l){10-13}
Variant & prior & likelihood & team & reasoning & Probing & level gain & Mech. F1 & Probing & Spoofing & Pair & u65 & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(f"{PAPER}/tab_ablation.tex", "w").write(tex)


# --------------------------------------------------------------------------- robustness
def robust_table():
    """Table S11."""
    C = load(f"{FU}/ckpt.pkl"); D = load(f"{FU}/delay.pkl")
    if C is None and D is None:
        print("no robustness runs yet"); return
    ceil = {r[1]: max(r[3], r[4]) for r in pickle.load(open(f"{RES}/gan_ceiling.pkl", "rb")) if r[0] == "iter" and r[2] == 0.0}
    lines = []
    if C:
        for ck in (150, 300, 600, 1000, 1500):
            if (ck, "passive") not in C:
                continue
            tag = ""
            cells = [f"Checkpoint {ck}{tag}", f"{100 * ceil.get(ck, np.nan):.1f}", f"{100 * C[(ck, 'passive_base')]['rec_6']:.1f}",
                     f"{100 * C[(ck, 'active_base')]['rec_6']:.1f}", f"{100 * C[(ck, 'passive')]['rec_6']:.1f}",
                     f"{100 * C[(ck, 'active')]['rec_6']:.1f}", f"{100 * C[(ck, 'active')]['probe_frac']:.1f}"]
            lines.append(" & ".join(cells) + r" \\")
    if D:
        lines.append(r"\midrule")
        for rng_ in ((0.1, 0.5), (0.5, 0.8), (0.8, 1.2)):
            for kind in ("scripted", "gan"):
                if (rng_, kind, "passive") not in D:
                    continue
                nm = ("Scripted" if kind == "scripted" else "Reshaped") + f", {rng_[0]:g}--{rng_[1]:g}"
                cells = [nm, "--", "--", "--", f"{100 * D[(rng_, kind, 'passive')]['rec_6']:.1f}", f"{100 * D[(rng_, kind, 'active')]['rec_6']:.1f}",
                         f"{100 * D[(rng_, kind, 'active')]['probe_frac']:.1f}"]
                lines.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table}[!t]
\centering
\caption{Robustness to attacker checkpoints and delays (percent, first seed, new episodes; the lower rows give the spoofer type and the range of its delay $\tau$ in seconds; red team from checkpoint 600)}\label{tab:robust}
\footnotesize
\setlength{\tabcolsep}{1.7pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Best & \multicolumn{2}{c}{Without red team} & \multicolumn{3}{c}{With red team} \\
\cmidrule(lr){3-4}\cmidrule(l){5-7}
Spoofer & detector & Passive & Active & Passive & Active & Probing \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(f"{PAPER}/tab_robust.tex", "w").write(tex)
    print("robust table written")


def compact_tables():
    """Main-text versions of the comparison and masquerade tables (TCYB layout).

    main_table and masq_table write the full tables; they move to the supplement as tab_mainfull.tex and
    tab_masqfull.tex, and the main text keeps the comparators with passive and full GA-AIF (Table I) and the
    recall of reshaped spoofing and drift without and with the red team (Table II)."""
    import re
    clean = lambda c: re.sub(r"\\(textbf|underline)\{([^}]*)\}", r"\2", c.strip())
    num = lambda c: float(re.match(r"([0-9.]+)", c).group(1)) if re.match(r"([0-9.]+)", c) else None
    def mark(rows, cols, low=()):
        for j in cols:
            vals = sorted({num(r[j]) for r in rows if num(r[j]) is not None}, reverse=j not in low)
            for r in rows:
                v = num(r[j])
                if v is None:
                    continue
                n = re.match(r"([0-9.]+)", r[j]).group(1)
                if v == vals[0]:
                    r[j] = r"\textbf{%s}%s" % (n, r[j][len(n):])
                elif len(vals) > 1 and v == vals[1]:
                    r[j] = r"\underline{%s}%s" % (n, r[j][len(n):])
    def body_rows(tex):
        return [[clean(c) for c in l[:-2].split("&")] for l in tex.split("\n")
                if re.match(r"^[A-Za-z].* & .*\\\\$", l) and not l.startswith("Method")]
    full = open(f"{PAPER}/tab_main.tex").read()
    if "tab:mainfull" not in full:
        full = full.replace(r"\label{tab:main}", r"\label{tab:mainfull}").replace(
            r"\caption{Attribution and detection on the test set in the default regime",
            r"\caption{Attribution and detection on the test set for all variants of GA-AIF")
        open(f"{PAPER}/tab_mainfull.tex", "w").write(full)
    keep = ["XGBoost", "Random forest", "TCN", "InceptionTime", "PatchTST", "TimesNet", "MLP", "AC-VAEGAN classifier",
            "EDL", "TMC", "EK-NN", "Passive GA-AIF", "Active GA-AIF + RT + BR"]
    rows = {r[0]: r for r in body_rows(full)}
    sel = [list(rows[k]) for k in keep]
    sel[-1][0] = "GA-AIF"
    mark(sel, range(1, len(sel[0])), low=(5,))
    lines = []
    for r in sel:
        lines.append(" & ".join(r) + r" \\")
        if r[0] in ("TimesNet", "AC-VAEGAN classifier", "EK-NN"):
            lines.append(r"\addlinespace[3pt]")
    head = full[:full.index(r"\midrule") + len(r"\midrule")].replace(r"\label{tab:mainfull}", r"\label{tab:main}")
    head = re.sub(r"\\caption\{[^}]*\}", lambda m: r"\caption{Attribution and detection of scripted threats on the test set "
                  r"(percent, mean and standard deviation over seeds; delay in seconds; best in bold, second best underlined). "
                  r"GA-AIF is the full framework, Passive GA-AIF omits the red team, belief reasoning and probing}", head, count=1)
    open(f"{PAPER}/tab_main.tex", "w").write(head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    full = open(f"{PAPER}/tab_masq.tex").read()
    if "tab:masqfull" not in full:
        full = full.replace(r"\label{tab:masq}", r"\label{tab:masqfull}").replace(
            r"\caption{Attribution of the masquerade pair in closed loop",
            r"\caption{Attribution of the masquerade pair in closed loop at two probe costs")
        open(f"{PAPER}/tab_masqfull.tex", "w").write(full)
    ck = r"\checkmark"
    data = {(r[0], r[1] == ck, r[2] == ck, r[3]): (r[4], r[5]) for r in body_rows(full)}
    names = ["Random forest", "InceptionTime", "PatchTST", "TimesNet", "EDL", "TMC", "EK-NN", "AC-VAEGAN classifier", "Passive GA-AIF"]
    sel = []
    for nm in names:
        a = data[(nm, False, False, "--")]; b = data.get((nm, True, False, "--"))
        sel.append([nm, a[0], a[1], b[0] if b else "--", b[1] if b else "--"])
    a = data[("Active GA-AIF", False, True, "0.5")]; b = data[("Active GA-AIF", True, True, "0.5")]
    sel.append(["GA-AIF", a[0], a[1], b[0], b[1]])
    mark(sel, (1, 3))
    lines = []
    for r in sel:
        lines.append(" & ".join(r) + r" \\")
        if r[0] in ("TimesNet", "EK-NN", "AC-VAEGAN classifier", "Passive GA-AIF"):
            lines.append(r"\addlinespace[3pt]")
    tex = (r"""\begin{table}[!t]
\centering
\caption{Recall of reshaped spoofing and drift on the masquerade set without and with red team records (percent, mean and standard deviation over five seeds; best spoofing recall in bold, second best underlined). GA-AIF probes at $\kappa_\pi=0.5$}\label{tab:masq}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{Without red team} & \multicolumn{2}{c}{With red team} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Method & Spoofing & Drift & Spoofing & Drift \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{PAPER}/tab_masq.tex", "w").write(tex)
    print("compact tables written: tab_main.tex, tab_masq.tex (full versions in tab_mainfull.tex, tab_masqfull.tex)")


TABLES = ["main_table", "masq_table", "quality_table", "ablation_table", "robust_table", "time_table", "compact_tables"]


def main(parts):
    """Write the selected tables."""
    for part in parts:
        globals()[part]()


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else TABLES)
