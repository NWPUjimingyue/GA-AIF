"""Real flight records of RflyMAD for the validation of Section S4-A of the supplement.

Loads the evidence extracted by :mod:`method.rfly_extract`, keeps the airborne
frames of every flight up to the end of the injected fault, normalizes the
channels that depend on the airframe by their values in the first seconds of
the flight, and labels every frame with the mechanism that acts on it.

Mechanisms (the states of the real-flight model): 0 nominal flight, 1 motor,
2 accelerometer, 3 gyroscope, 4 magnetometer, 5 barometer, 6 GNSS receiver.
Domains: actuator (1) and sensor (2 to 6) faults of the physical domain, with
the GNSS receiver as the navigation sensor shared with the information domain.
"""
import glob
import os
import numpy as np

from .rfly_extract import CHANNELS, MECH

NAMES = ["Nominal", "Motor", "Accelerometer", "Gyroscope", "Magnetometer", "Barometer", "GNSS receiver"]
NM = 7
FID = {1: 123450, 2: 123452, 3: 123453, 4: 123455, 5: 123454, 6: 123456}
RATE = 10.0
CAL = 50            # frames of the first five airborne seconds used to normalize airframe-dependent channels
C = {n: i for i, n in enumerate(CHANNELS)}
REL = ["mot_mean", "thrust_sp", "batt_v", "batt_i"]          # relative to their calibration value
DEV = ["mag_dev", "baro_dev"]                               # absolute deviation from their calibration value
LOG = ["pos_err_xy", "pos_err_z", "vel_err", "att_err", "rate_err", "mot_spread", "mot_maxdev", "acc_dev",
       "acc_std", "gyr_std", "vibe_acc", "vibe_gyr", "mag_dev", "mag_std", "inn_mag", "baro_dev", "inn_baro",
       "gps_eph", "inn_gps_pos", "inn_gps_vel", "tr_vel", "tr_pos", "tr_hgt", "tr_mag"]


def load(root):
    """List of flights: dict(E (K,29) raw, y (K,) mechanism per frame, mech, status, case, fid, fmode, fpar)."""
    out = []; skipped = dict(no_injection=0, id_mismatch=0, short=0)
    for f in sorted(glob.glob(os.path.join(root, "*.npz"))):
        d = np.load(f, allow_pickle=True)
        mech = int(d["mech"]); fid = int(d["fid"])
        if mech > 0 and fid == 0:
            skipped["no_injection"] += 1; continue
        if mech > 0 and fid != FID[mech]:
            skipped["id_mismatch"] += 1; continue
        T = d["T"]; air = d["landed"] == 0
        idx = np.where(air)[0]
        if len(idx) < 2 * CAL:
            skipped["short"] += 1; continue
        a = idx[0] + 20                        # skip the first two seconds after take-off
        b = idx[-1]
        if mech > 0:
            b = min(b, int(np.searchsorted(T, float(d["t_off"]))) - 1)
        E = d["E"][a:b + 1].astype(float); TT = T[a:b + 1]
        y = np.zeros(len(TT), int)
        if mech > 0:
            y[TT >= float(d["t_on"])] = mech
            if (y == 0).sum() < CAL:            # the calibration seconds must precede the fault
                skipped["short"] += 1; continue
        out.append(dict(E=E, y=y, mech=mech, status=str(d["status"]), case=str(d["case"]),
                        arc=os.path.basename(f).split("__")[0], fid=fid, fmode=int(d["fmode"]),
                        fpar=d["fpar"], name=os.path.basename(f)[:-4]))
    return out, skipped


def normalize(E):
    """Airframe normalization with the first CAL frames, then monotone transforms."""
    X = E.copy()
    cal = np.nanmedian(X[:CAL], 0)
    for n in REL:
        X[:, C[n]] = X[:, C[n]] / (np.abs(cal[C[n]]) + 1e-3)
    for n in DEV:
        X[:, C[n]] = np.abs(X[:, C[n]] - cal[C[n]])
    for n in LOG:
        X[:, C[n]] = np.log(np.abs(X[:, C[n]]) + 1e-2)
    return X


class Prep:
    """NaN filling with nominal medians and standardization fitted on nominal training frames."""

    def fit(self, flights):
        X = np.concatenate([normalize(f["E"])[f["y"] == 0] for f in flights])
        self.med = np.nanmedian(X, 0)
        self.med[~np.isfinite(self.med)] = 0.0
        X = np.where(np.isfinite(X), X, self.med)
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-3
        return self

    def __call__(self, E):
        X = normalize(E)
        X = np.where(np.isfinite(X), X, self.med)
        return np.clip((X - self.mu) / self.sd, -12, 12).astype(np.float32)
