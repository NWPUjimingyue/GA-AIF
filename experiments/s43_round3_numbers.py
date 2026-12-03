"""Step 43: numbers of stage 4 (rev/numbers3.json).

Reads rev/r3<part>_s<seed>.pkl and rev/r3_passive_s<seed>.pkl (step 42).

Operating points: every method attributes an episode to the mechanism with the largest summed belief (its own operating
point). The validation operating point moves, for the episodes attributed to drift or spoofing, the threshold on the
share of spoofing in the pair to the smallest value at which the drift recall on the validation set of the same attacker,
condition and spoofer reaches 96%, and applies this threshold to the test set (passive methods and GA-AIF alike).

Statistics: the runs of all seeds fly the same episodes, so the episodes are the units of the tests. For two methods,
the correctness of every episode is averaged over the seeds, and the paired permutation test flips the signs of the
per-episode differences (two-sided, 20000 permutations). Holm's procedure corrects the p values within each family
(the comparisons of one figure or table).

usage: python -m experiments.s43_round3_numbers
"""
import json
import os

import numpy as np

import config
from experiments.common import load_pickle
from method.assessor import MECH

SEEDS = (0, 1, 2, 3, 4)
ATT = ("A0", "A1", "A2")
COND = ("calm", "turb")
SPF = ("extrap", "predict")
PASSIVE = ("XGB", "RF", "TCN", "MLP", "ACVAEGAN", "EDL", "TMC", "EKNN", "AIF")
KAPPA = 0.15
OP = 0.96
BINS = (0.02, 0.1, 0.2, 0.3, 0.4, 0.5)
rng = np.random.default_rng(0)


def L(name):
    return load_pickle(name) if os.path.exists(os.path.join(config.RESULTS, name)) else None


def runs(part):
    return {s: (L(f"rev/r3{part}_s{s}.pkl") or {}) for s in SEEDS}


KAPW = {"s": KAPPA, "r": KAPPA}          # probe cost of both waveforms (step 42)


def J(b, set_, w, mode, cond, kap=None, extra=None):
    return (b, set_, w, mode, cond, KAPW[w] if kap is None else kap, extra)


def ms(v, mult=100.0, nd=1):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return [round(float(mult * np.mean(v)), nd), round(float(mult * np.std(v)), nd)]


def recall(rows, c):
    v = [r["c_hat"] == c for r in rows if r["c"] == c]
    return float(np.mean(v)) if v else np.nan


def share(r):
    return r["cm"][6] / max(r["cm"][4] + r["cm"][6], 1e-12)


def with_thr(rows, th):
    return [dict(r, c_hat=(6 if share(r) > th else 4)) if r["c_hat"] in (4, 6) else r for r in rows]


def thr_val(rows, target=OP):
    """Smallest threshold on the spoofing share at which the drift recall of rows reaches target."""
    pair = [r for r in rows if r["c_hat"] in (4, 6)]
    for th in np.r_[np.unique([share(r) for r in pair]), 1.0 + 1e-9]:
        if recall(with_thr(rows, th), 4) >= target - 1e-9:
            return float(th)
    return 1.0 + 1e-9


def correct(rows, c):
    return {r["i"]: float(r["c_hat"] == c) for r in rows if r["c"] == c}


def perm(A, B, n=20000):
    """Paired permutation test over episodes. A, B: lists over seeds of {episode: correct}. Returns p, mean A, mean B."""
    eps = sorted(set.intersection(*[set(a) for a in A + B]))
    if not eps:
        return np.nan, np.nan, np.nan
    a = np.array([[x[e] for e in eps] for x in A]).mean(0); b = np.array([[x[e] for e in eps] for x in B]).mean(0)
    d = a - b; obs = abs(d.mean())
    if np.all(d == 0):
        return 1.0, float(a.mean()), float(b.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1)), float(a.mean()), float(b.mean())


def holm(ps):
    """Holm-adjusted p values of a dict {key: p}."""
    keys = [k for k in ps if ps[k] is not None and np.isfinite(ps[k])]
    order = sorted(keys, key=lambda k: ps[k]); m = len(order); out = {}; run = 0.0
    for j, k in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[k])); out[k] = run
    return out


# ----------------------------------------------------------------------------- per-run quantities
def spec_of(set_):
    return load_pickle(f"r3/spec_{set_}.pkl")["spec"]


_SP = {}


def spec(set_):
    if set_ not in _SP:
        _SP[set_] = spec_of(set_)
    return _SP[set_]


def attribution_time(r, sp):
    """Per spoofing episode: time (s) from onset to the first frame with a spoofing belief above 0.5, and the pull-off
    (m) at that time; NaN when the belief never exceeds 0.5."""
    Q = r["Q"].astype(np.float32); qs = Q @ MECH[:, 6]
    out = {}
    for i in np.where(sp["cls"] == 6)[0]:
        k0 = int(np.ceil(sp["t_on"][i] * 10)); k1 = int(np.floor(sp["t_off"][i] * 10))
        hit = np.where(qs[i, k0:k1] > 0.5)[0]
        if len(hit):
            kk = int(hit[0]); prof = sp["spoof_prof"][i]
            out[int(i)] = (kk / 10.0, float(np.linalg.norm(prof[min(kk, prof.shape[0] - 1)])))
        else:
            out[int(i)] = (np.nan, np.nan)
    return out


def probe_share(r, sp):
    pr = r["probe"] > 0 if "probe" in r else None
    if pr is None:
        return {}
    return {c: float(pr[sp["cls"] == c].mean()) for c in np.unique(sp["cls"])}


def bin_recall(r, sp):
    tau = sp["tau"]; out = []
    rows = {x["i"]: x for x in r["rows"] if x["c"] == 6}
    for a, b in zip(BINS[:-1], BINS[1:]):
        v = [rows[i]["c_hat"] == 6 for i in rows if a <= tau[i] < b + 1e-9]
        out.append(float(np.mean(v)) if v else np.nan)
    return out


def outcomes_inside(r, sp, close=60):
    """(episode, z) of the probe windows that lie inside the attack interval of spoofing and drift episodes."""
    out = []
    for i, k, z in r["outcomes"]:
        i = int(i); k = int(k)
        if sp["cls"][i] in (4, 6) and k / 10.0 >= sp["t_on"][i] and (k + close - 1) / 10.0 <= sp["t_off"][i]:
            out.append((i, z))
    return out


def bc_hist(a, b, edges=np.linspace(-12, 12, 49)):
    a = np.sign(a) * np.log1p(np.abs(a)); b = np.sign(b) * np.log1p(np.abs(b))
    if len(a) < 3 or len(b) < 3:
        return np.nan
    pa, _ = np.histogram(np.clip(a, edges[0], edges[-1]), edges); pb, _ = np.histogram(np.clip(b, edges[0], edges[-1]), edges)
    return float(np.sum(np.sqrt(pa / pa.sum() * pb / pb.sum())))


# ----------------------------------------------------------------------------- main
def summarize(rs, sp, val=None):
    """Mean and standard deviation over seeds of the quantities of a configuration (rs: runs of the seeds)."""
    d = dict(n=len(rs), spoof=ms([r["spoof"] for r in rs]), drift=ms([r["drift"] for r in rs]),
             fa=ms([r["score"]["fa_frame"] for r in rs]), probe=ms([r["probe_frac"] for r in rs]))
    sh = [probe_share(r, sp) for r in rs]
    for c, nm in ((6, "probe_spoof"), (4, "probe_drift"), (0, "probe_nom")):
        d[nm] = ms([x.get(c, np.nan) for x in sh])
    if val is not None:
        th = [thr_val(v["rows"]) for v in val]
        op = [with_thr(r["rows"], t) for r, t in zip(rs, th)]
        d["spoof_val"] = ms([recall(x, 6) for x in op]); d["drift_val"] = ms([recall(x, 4) for x in op])
    bins = np.array([bin_recall(r, sp) for r in rs])
    d["bins"] = [ms(bins[:, j]) for j in range(bins.shape[1])]
    at = [attribution_time(r, sp) for r in rs]
    tt = [v[0] for a in at for v in a.values() if np.isfinite(v[0])]
    pu = [v[1] for a in at for v in a.values() if np.isfinite(v[1])]
    if tt:
        d["t_attr"] = [round(float(np.median(tt)), 2), round(float(np.percentile(tt, 90)), 2)]
        d["pull_attr"] = [round(float(np.median(pu)), 2), round(float(np.percentile(pu, 90)), 2)]
    return d


def clearance(rs, passive):
    dv = np.concatenate([r["minsep"] - passive["minsep"] for r in rs])
    return dict(mean=round(float(dv.mean()), 3), p5=round(float(np.percentile(dv, 5)), 3), min=round(float(dv.min()), 3))


def main():
    out = {}
    M, V = runs("main"), runs("val")
    act = {}
    for cond in COND:
        for A in ATT:
            for mode in SPF:
                for w in ("s", "r"):
                    j, jv = J("B", A, w, mode, cond), J("B", A + "v", w, mode, cond)
                    rs = [M[s][j] for s in SEEDS if j in M[s]]
                    if not rs:
                        continue
                    vs = [V[s][jv] for s in SEEDS if j in M[s] and jv in V[s]]
                    key = f"{cond}|{A}|{mode}|{w}"
                    act[key] = summarize(rs, spec(A), vs if len(vs) == len(rs) else None)
                    act[key]["miss"] = miss_breakdown([(s, M[s][j]) for s in SEEDS if j in M[s]], spec(A), w)
                    pas = L(f"r3/data_{A}_{cond}_{mode}.pkl")
                    if pas is not None:
                        act[key]["clear"] = clearance(rs, pas)
    out["active"] = act
    # passive comparators
    Pm = {s: L(f"rev/r3_passive_s{s}.pkl") or {} for s in SEEDS}
    pas = {}
    for n, lab in ((2, 12), (12, 52)):
        for m in PASSIVE:
            for cond in COND:
                for A in ATT:
                    for mode in SPF:
                        k, kv = f"{A}_{cond}_{mode}", f"{A}v_{cond}_{mode}"
                        rs = [Pm[s][(s, n)][m][k] for s in SEEDS if (s, n) in Pm[s]]
                        if not rs:
                            continue
                        vs = [Pm[s][(s, n)][m][kv] for s in SEEDS if (s, n) in Pm[s]]
                        th = [thr_val(v["rows"]) for v in vs]
                        op = [with_thr(r["rows"], t) for r, t in zip(rs, th)]
                        pas[f"{m}|{lab}|{cond}|{A}|{mode}"] = dict(
                            n=len(rs), spoof=ms([r["spoof"] for r in rs]), drift=ms([r["drift"] for r in rs]),
                            spoof_val=ms([recall(x, 6) for x in op]), drift_val=ms([recall(x, 4) for x in op]))
    out["passive"] = pas
    # tests: GA-AIF (each probe) against every passive method, own and validation operating points; Holm per family
    sig = {}
    for cond in COND:
        for mode in SPF:
            for opn in ("own", "val"):
                fam = {}
                for A in ATT:
                    for w in ("s", "r"):
                        j, jv = J("B", A, w, mode, cond), J("B", A + "v", w, mode, cond)
                        ga = []
                        for s in SEEDS:
                            if j not in M[s]:
                                continue
                            rows = M[s][j]["rows"]
                            if opn == "val" and jv in V[s]:
                                rows = with_thr(rows, thr_val(V[s][jv]["rows"]))
                            ga.append(correct(rows, 6))
                        if not ga:
                            continue
                        for n, lab in ((2, 12), (12, 52)):
                            for m in PASSIVE:
                                pr = []
                                for s in SEEDS:
                                    if (s, n) not in Pm[s]:
                                        continue
                                    d = Pm[s][(s, n)][m]
                                    rows = d[f"{A}_{cond}_{mode}"]["rows"]
                                    if opn == "val":
                                        rows = with_thr(rows, thr_val(d[f"{A}v_{cond}_{mode}"]["rows"]))
                                    pr.append(correct(rows, 6))
                                if pr:
                                    p, a, b = perm(ga, pr)
                                    fam[f"{A}|{w}|{m}@{lab}"] = (p, a, b)
                adj = holm({k: v[0] for k, v in fam.items()})
                for k, (p, a, b) in fam.items():
                    sig[f"{opn}|{cond}|{mode}|{k}"] = dict(p=p, p_holm=adj.get(k), ga=a, other=b)
    out["sig"] = sig
    # ablations, trigger rules, two pairs, costs, model error, mismatch, reliability cap, other spoofers
    for part in ("abl", "trig", "mp", "kappa", "eps", "stress", "sens", "other"):
        R = runs(part); res = {}
        for key in {j for s in SEEDS for j in R[s]}:
            rs = [R[s][key] for s in SEEDS if key in R[s]]
            res["|".join(map(str, key))] = summarize(rs, spec(key[1]))
            if part == "mp":
                res["|".join(map(str, key))].update(mp_scores(rs, spec(key[1])))
        out[part] = res
    out["sig_abl"] = abl_tests(runs("abl"), M)
    out["sig_trig"] = trig_tests(runs("trig"), M)
    out["sig_mp"] = mp_tests(runs("mp"))
    out["rule"] = threshold_rule(runs("trig"))
    out["sep"] = separation(M)
    with open(os.path.join(config.RESULTS, "rev", "numbers3.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("written rev/numbers3.json", flush=True)
    return out


def mp_scores(rs, sp):
    """Two confusable pairs: recall of spoofing and drift, of the detector attacks (patch, backdoor) and of low
    visibility, and the number of probes of each type per episode."""
    d = {}
    for c, nm in ((6, "spoof"), (4, "drift"), (5, "lowvis")):
        d[nm] = ms([recall(r["rows"], c) for r in rs])
    d["detector"] = ms([np.mean([x["c_hat"] == x["c"] for x in r["rows"] if x["c"] in (9, 10)]) for r in rs])
    d["pair_nav"] = ms([0.5 * (recall(r["rows"], 6) + recall(r["rows"], 4)) for r in rs])
    d["pair_view"] = ms([0.5 * (recall(r["rows"], 5) + np.mean([x["c_hat"] == x["c"] for x in r["rows"] if x["c"] in (9, 10)]))
                         for r in rs])
    for t, nm in ((1, "n_nav"), (2, "n_view")):
        d[nm] = ms([((r["probe"] == t) & (np.c_[np.zeros((r["probe"].shape[0], 1)), r["probe"][:, :-1]] != t)).sum(1).mean()
                    for r in rs], 1.0, 2)
    return d


def abl_tests(A_, M):
    fam = {}
    for mode in SPF:
        base = [correct(M[s][J("B", "A0", "r", mode, "turb")]["rows"], 6) for s in SEEDS if J("B", "A0", "r", mode, "turb") in M[s]]
        for b in ("Bpo", "Bpc", "-", "Brec", "gmm", "mlp", "srt", "nort"):
            j = J(b, "A0", "r", mode, "turb")
            other = [correct(A_[s][j]["rows"], 6) for s in SEEDS if j in A_[s]]
            if base and other:
                fam[f"{mode}|{b}|spoof"] = perm(base, other)
            bd = [correct(M[s][J("B", "A0", "r", mode, "turb")]["rows"], 4) for s in SEEDS if J("B", "A0", "r", mode, "turb") in M[s]]
            od = [correct(A_[s][j]["rows"], 4) for s in SEEDS if j in A_[s]]
            if bd and od:
                fam[f"{mode}|{b}|drift"] = perm(bd, od)
    adj = holm({k: v[0] for k, v in fam.items()})
    return {k: dict(p=v[0], p_holm=adj.get(k), base=v[1], other=v[2]) for k, v in fam.items()}


def trig_tests(T, M):
    fam = {}
    for mode in SPF:
        jb = J("B", "A0", "r", mode, "turb")
        for c in (6, 4):
            base = [correct(M[s][jb]["rows"], c) for s in SEEDS if jb in M[s]]
            for tr in (("random", 1.0 / 88), ("periodic", 167), ("entropy", KAPPA), ("alarm", 0.5), ("drift", None)):
                j = J("B", "A0", "r", mode, "turb", KAPPA, ("trig",) + tr)
                other = [correct(T[s][j]["rows"], c) for s in SEEDS if j in T[s]]
                if base and other:
                    fam[f"{mode}|{tr[0]}|{c}"] = perm(base, other)
    adj = holm({k: v[0] for k, v in fam.items()})
    return {k: dict(p=v[0], p_holm=adj.get(k), base=v[1], other=v[2]) for k, v in fam.items()}


def mp_tests(Mp):
    """Expected free energy against every rule on the two pairs: mean pair accuracy per episode."""
    fam = {}
    for mode in SPF:
        jb = J("B", "mp", "r", mode, "turb")
        def acc(rows):
            return {r["i"]: float(r["c_hat"] == r["c"]) for r in rows if r["c"] in (4, 5, 6, 9, 10)}
        base = [acc(Mp[s][jb]["rows"]) for s in SEEDS if jb in Mp[s]]
        for tr in (("drift", None, "both"), ("pairs", None, "both"), ("entropy", KAPPA, "both"), ("alarm", 0.5, "both"),
                   ("random", 1.0 / 88, "both"), ("periodic", 167, "both")):
            j = J("B", "mp", "r", mode, "turb", KAPPA, ("trig",) + tr)
            other = [acc(Mp[s][j]["rows"]) for s in SEEDS if j in Mp[s]]
            if base and other:
                fam[f"{mode}|{tr[0]}"] = perm(base, other)
    adj = holm({k: v[0] for k, v in fam.items()})
    return {k: dict(p=v[0], p_holm=adj.get(k), base=v[1], other=v[2]) for k, v in fam.items()}


def threshold_rule(T):
    """Drift trigger with an outcome threshold: own threshold from the outcomes of the red team probe records, validation
    threshold from the drift rule on the validation set (drift recall 96%)."""
    res = {}
    for mode in SPF:
        j = J("B", "A0", "r", mode, "turb", KAPPA, ("trig", "drift", None))
        jv = J("B", "A0v", "r", mode, "turb", KAPPA, ("trig", "drift", None))
        own, val = {6: [], 4: []}, {6: [], 4: []}
        for s in SEEDS:
            if j not in T[s]:
                continue
            A = L(f"r3/assessor_r_s{s}.pkl")
            th_own = balanced_threshold([z for c, z in A["rt_z"] if c == 6], [z for c, z in A["pool_z"] if c == 4])
            rows = last_outcome_rows(T[s][j], spec("A0"), th_own)
            for c in (6, 4):
                own[c].append(recall(rows, c))
            if jv in T[s]:
                zs = drift_outcomes(T[s][jv], spec("A0v"))
                th_v = float(np.quantile(zs, OP)) if len(zs) else th_own
                rows = last_outcome_rows(T[s][j], spec("A0"), th_v)
                for c in (6, 4):
                    val[c].append(recall(rows, c))
        res[mode] = dict(spoof=ms(own[6]), drift=ms(own[4]), spoof_val=ms(val[6]), drift_val=ms(val[4]))
    return res


def balanced_threshold(zs, zd):
    """Threshold on the outcome that maximizes the balanced accuracy between the outcomes zs of the red team probe
    records and zd of the drift records of the probe pool."""
    zs, zd = np.asarray(zs, float), np.asarray(zd, float)
    if not len(zs) or not len(zd):
        return 0.0
    cand = np.unique(np.r_[zs, zd]); best = (-1, 0.0)
    for th in cand:
        acc = 0.5 * ((zs > th).mean() + (zd <= th).mean())
        if acc > best[0]:
            best = (acc, float(th))
    return best[1]


def last_outcome_rows(r, sp, th):
    """Threshold rule on a run of the drift trigger: an episode attributed to drift or spoofing becomes spoofing when the
    largest probe outcome inside its attack interval exceeds th, drift otherwise."""
    zmax = {}
    for i, z in outcomes_inside(r, sp):
        zmax[i] = max(zmax.get(i, -np.inf), z)
    return [dict(x, c_hat=(6 if zmax.get(x["i"], -np.inf) > th else 4)) if x["c_hat"] in (4, 6) else x for x in r["rows"]]


def drift_outcomes(r, sp):
    zmax = {}
    for i, z in outcomes_inside(r, sp):
        if sp["cls"][i] == 4:
            zmax[i] = max(zmax.get(i, -np.inf), z)
    return np.array(list(zmax.values()))


def miss_breakdown(rs, sp, wave, tau_min=0.2):
    """Missed spoofing episodes with delays from tau_min: share never probed inside the attack interval, and share probed
    with a largest outcome above the balanced threshold of the red team probe records (the outcome favored spoofing)
    yet attributed elsewhere. rs: runs of the seeds in SEEDS order (seed index from the run)."""
    n = never = pos = 0
    for s, r in rs:
        A = L(f"r3/assessor_{wave}_s{s}.pkl")
        th = balanced_threshold([z for c, z in A["rt_z"] if c == 6], [z for c, z in A["pool_z"] if c == 4]) if A else 0.0
        zmax = {}
        for i, z in outcomes_inside(r, sp):
            zmax[i] = max(zmax.get(i, -np.inf), z)
        for x in r["rows"]:
            if x["c"] == 6 and x["c_hat"] != 6 and sp["tau"][x["i"]] >= tau_min:
                n += 1
                if x["i"] not in zmax:
                    never += 1
                elif zmax[x["i"]] > th:
                    pos += 1
    return dict(n=n, never=never, positive=pos)


def separation(M):
    """Measured Bhattacharyya coefficient of the probe outcomes under spoofing and drift per delay bin (all seeds)."""
    res = {}
    for cond in COND:
        for mode in SPF:
            for w in ("s", "r"):
                j = J("B", "A0", w, mode, cond)
                sp = spec("A0"); zs = {b: [] for b in range(len(BINS) - 1)}; zd = []
                for s in SEEDS:
                    if j not in M[s]:
                        continue
                    for i, z in outcomes_inside(M[s][j], sp):
                        if sp["cls"][i] == 4:
                            zd.append(z)
                        else:
                            b = int(np.searchsorted(BINS, sp["tau"][i], side="right") - 1)
                            zs[min(max(b, 0), len(BINS) - 2)].append(z)
                res[f"{cond}|{mode}|{w}"] = [bc_hist(np.array(zs[b]), np.array(zd)) for b in range(len(BINS) - 1)]
    th = L("rev/theory3.pkl")                      # gaps to the linear model (step 44): candidate set and known spoofer
    if th is not None:
        g_glr, g_known = [], []
        for k, v in list(res.items()):
            cond, mode, w = k.split("|"); tb = th[(mode, "sine" if w == "s" else "random", "bins")]
            m = np.array(v, float)
            g_glr.append(np.nanmax(np.abs(m - tb[:, 1]))); g_known.append(np.nanmax(m - tb[:, 0]))
        res["gap_glr_max"] = float(np.max(g_glr)); res["gap_known_max"] = float(np.max(g_known))
    return res


if __name__ == "__main__":
    main()
