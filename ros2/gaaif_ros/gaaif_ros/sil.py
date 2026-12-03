"""Shared definitions of the software-in-the-loop test: message layouts, assessor and episode files.

Every vehicle i has three topics in the namespace /uav<i>/gaaif, all std_msgs arrays:

    evidence   Float64MultiArray, simulator -> assessor, one message per frame (10 Hz)
               [k, t, pi, idle, stamp, e_1 ... e_26]
    probe_cmd  Float64MultiArray, assessor -> simulator, the answer to frame k
               [k, type, omega, amp, dur, wave, hold, cool, stamp, t_recv, t_compute, t_send]
    belief     Float64MultiArray, assessor -> recorder
               [k, q_1 ... q_31, qM_1 ... qM_31]   trusted and passive belief after frame k

k is the frame index, t the simulated time, pi the probe type flown at frame k, idle the probe admissibility of
the simulator and stamp the monotonic clock (s) at which the simulator published the frame. t_recv and t_send
are the monotonic clock at the assessor and t_compute its processing time of the frame.
"""
import copy
import os

import numpy as np

from . import compat

EV_HEAD = 5                     # k, t, pi, idle, stamp
NE = 26                         # evidence channels
CMD_LEN = 12
NSTATE = 31
COOL = 2.9                      # pause after a probe (s), as experiments.s34_probe_v2
KAPPA = 0.25                    # probe cost (nats)


def ros_dir():
    """Directory of the files of the test (inside the results directory)."""
    import config
    p = config.RESULTS / "ros"
    p.mkdir(parents=True, exist_ok=True)
    return p


def topic(i, name):
    return f"/uav{i}/gaaif/{name}"


def pack_evidence(k, t, pi, idle, stamp, e):
    return [float(k), float(t), float(pi), float(idle), float(stamp)] + [float(x) for x in e]


def unpack_evidence(d):
    d = np.asarray(d, float)
    return int(d[0]), d[1], int(d[2]), bool(d[3]), d[4], d[EV_HEAD:EV_HEAD + NE]


def pack_cmd(k, cmd, stamp, t_recv, t_comp, t_send):
    c = [cmd[f][0] for f in ("type", "omega", "amp", "dur", "wave", "hold", "cool")]
    return [float(k)] + [float(x) for x in c] + [float(stamp), float(t_recv), float(t_comp), float(t_send)]


def unpack_cmd(d):
    d = np.asarray(d, float)
    cmd = dict(type=int(d[1]), omega=d[2], amp=d[3], dur=d[4], wave=int(d[5]), hold=d[6], cool=d[7])
    return int(d[0]), cmd, d[8], d[9], d[10], d[11]


def make_policy(mode, seed, kappa):
    """Assessor of one vehicle: GA-AIF of the code release with belief reasoning (ros/assessor_ros.pkl, written by
    ``python -m gaaif_ros.prepare``) and its expected free energy policy, for a single vehicle."""
    from method.assessor import EFEPolicy
    from experiments.common import NAV, VIEW
    A = compat.load(os.path.join(ros_dir(), "assessor_ros.pkl"))
    pol = EFEPolicy(copy.deepcopy(A["filt"]), cost=(0.0, kappa, kappa), nav=dict(NAV), view=dict(VIEW), seed=seed,
                    nmc=48, outcomes="single", cool=COOL, mode=mode)
    pol.reset(1)
    return pol


class MultiPolicy:
    """Offline reference: one single-vehicle policy per vehicle in one process, called in the order of the vehicles."""

    def __init__(self, pols):
        self.pols = pols; self.QM = []

    def __call__(self, k, e_k, pr_k, idle):
        cmds = [p(k, e_k[i:i + 1], pr_k[i:i + 1], np.asarray(idle)[i:i + 1]) for i, p in enumerate(self.pols)]
        self.QM.append(np.stack([np.exp(p.f.lqM[0]) for p in self.pols]))      # passive belief, as published
        return {f: np.concatenate([c[f] for c in cmds]) for f in cmds[0]}


def batch_spec(spec, idx):
    """Episodes idx of a specification."""
    from experiments.common import subset_spec
    return subset_spec(spec, np.asarray(idx))


def policy_seed(seed, i):
    return int(seed) * 100 + int(i)
