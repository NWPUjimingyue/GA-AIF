"""Evaluation metrics of Section V-A.

Attribution is scored per threat episode: the belief is averaged over the frames
in which the threat is active and the mechanism with the largest mass is
attributed (Section V-A). Mechanism attribution is reported as the macro-F1 over the
ten mechanisms; domain attribution as accuracy; grading as the accuracy
of the grade among correctly attributed episodes. Threat presence is scored
online by the frame-level F1 of the alarm rho_k >= gamma and by the detection delay.
"""
import numpy as np
from sklearn.metrics import f1_score
from .assessor import STATE_CLS, STATE_DOM
from sim.core import DOMAIN_OF, NCLS

DTF = 0.1


def event_attribution(Q, labels, cls, grade):
    """Aggregate the belief over the active frames of each threat episode."""
    rows = []
    for i in range(len(cls)):
        c = cls[i]
        if c == 0:
            continue
        m = labels[i] == c
        if m.sum() < 3:
            continue
        q = Q[i, m].mean(0).copy(); q[0] = 0.0
        cm = np.zeros(NCLS); np.add.at(cm, STATE_CLS, q)
        c_hat = int(np.argmax(cm))
        # grade given the attributed mechanism
        g_hat = int(np.argmax([q[1 + (c_hat - 1) * 3 + g] for g in range(3)]))
        rows.append(dict(i=i, c=c, g=grade[i], d=DOMAIN_OF[c], c_hat=c_hat, g_hat=g_hat, d_hat=DOMAIN_OF[c_hat],
                         p_true=cm[c] / max(cm[1:].sum(), 1e-12), cm=cm.astype(np.float32)))
    return rows


def summarize_events(rows, classes=range(1, NCLS)):
    """Macro-F1 of the mechanism, accuracy of the domain and of the grade over the episode rows."""
    c = np.array([r["c"] for r in rows]); ch = np.array([r["c_hat"] for r in rows])
    d = np.array([r["d"] for r in rows]); dh = np.array([r["d_hat"] for r in rows])
    g = np.array([r["g"] for r in rows]); gh = np.array([r["g_hat"] for r in rows])
    return dict(mech_f1=f1_score(c, ch, labels=list(classes), average="macro", zero_division=0),
                mech_acc=(c == ch).mean(), dom_acc=(d == dh).mean(),
                dom_f1=f1_score(d, dh, labels=[1, 2, 3], average="macro", zero_division=0),
                grade_acc=(g == gh)[c == ch].mean() if (c == ch).any() else np.nan,
                joint_acc=((c == ch) & (g == gh)).mean(), n=len(rows))


def pair_accuracy(rows, a, b):
    """Accuracy restricted to episodes of mechanisms a and b, deciding between a and b."""
    out = []
    for r in rows:
        if r["c"] in (a, b):
            out.append(r["c_hat"] == r["c"])
    return np.mean(out) if out else np.nan


def presence(P, labels, gamma):
    """Frame-level precision, recall and F1 of the alarm P >= gamma."""
    pred = P >= gamma; true = labels > 0
    tp = (pred & true).sum(); fp = (pred & ~true).sum(); fn = (~pred & true).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)


def detection_delays(P, labels, cls, gamma):
    """Delay (s) from the onset to the first alarm in every threat episode, and the number of missed episodes."""
    d = []; missed = 0
    for i in range(len(cls)):
        if cls[i] == 0:
            continue
        on = np.where(labels[i] == cls[i])[0]
        if len(on) == 0:
            continue
        k0 = on[0]
        hit = np.where((P[i, k0:] >= gamma) & (labels[i, k0:] == cls[i]))[0]
        if len(hit):
            d.append(hit[0] * DTF)
        else:
            missed += 1
    return np.array(d), missed


def best_gamma(P, labels, grid=np.linspace(0.3, 0.99, 47)):
    """Alarm threshold that maximises the presence F1 (fitted on the validation set)."""
    f = [presence(P, labels, g)[2] for g in grid]
    return grid[int(np.argmax(f))]


def domain_frame_f1(Q, labels):
    """Frame-level macro-F1 and accuracy of the domain belief."""
    dom_true = DOMAIN_OF[labels].ravel()
    qd = np.zeros(Q.shape[:2] + (4,))
    for dd in range(4):
        qd[..., dd] = Q[..., STATE_DOM == dd].sum(-1)
    dom_hat = qd.argmax(-1).ravel()
    return f1_score(dom_true, dom_hat, average="macro"), (dom_true == dom_hat).mean()


def nominal_false_alarm(P, cls, gamma):
    """False alarm rate on nominal episodes, per frame and per episode."""
    m = cls == 0
    return (P[m] >= gamma).mean(), (P[m] >= gamma).any(1).mean()
