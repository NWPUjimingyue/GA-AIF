"""Evidence extraction from the RflyMAD real-flight archives (validation on public flight records).

Runs next to the archives: every flight case of a zip is read member by member
(the per-topic CSV files that RflyMAD converted from the PX4 ULog), and the
evidence channels below are computed on a 10 Hz grid. Only the resulting
small arrays leave the machine that holds the archives.

Usage: python3 rfly_extract.py ARCHIVE.zip OUT_DIR [START STOP]

The same reader serves the hardware-in-the-loop archives of RflyMAD (HIL-Motor(1), HIL-Motor(2),
HIL-Sensors, HIL-No Fault), which log the same PX4 topics.

Channels (the counterparts of the passive evidence blocks of the benchmark):
    dynamics      horizontal and vertical position tracking error, velocity
                  tracking error, attitude error, angular rate error
    actuation     mean motor command, spread of the four motor commands
                  (std / mean), largest deviation of one motor from the mean,
                  collective thrust setpoint
    inertial      deviation of the specific force from gravity, 1 s std of the
                  specific force and of the angular rate magnitude, vibration
                  metrics of the estimator
    magnetometer  field magnitude relative to its pre-fault median, 1 s std,
                  innovation magnitude of the magnetometer
    barometer     discrepancy between barometric and estimated altitude,
                  innovation of the barometer
    navigation    horizontal accuracy and satellites of the receiver, innovation
                  magnitudes of GNSS position and velocity, estimator test ratios
                  of velocity, position, height and magnetometer
    power         battery voltage and current

Labels: the folder of a case gives the mechanism (no fault, motor, accelerometer,
gyroscope, magnetometer, barometer, GNSS receiver); the fault topic
``rfly_ctrl_lxl`` gives the fault ID, mode, parameters and the injection and end
times.
"""
import io
import os
import sys
import zipfile
import numpy as np
import pandas as pd

RATE = 10.0
CHANNELS = ["pos_err_xy", "pos_err_z", "vel_err", "att_err", "rate_err",
            "mot_mean", "mot_spread", "mot_maxdev", "thrust_sp",
            "acc_dev", "acc_std", "gyr_std", "vibe_acc", "vibe_gyr",
            "mag_dev", "mag_std", "inn_mag",
            "baro_dev", "inn_baro",
            "gps_eph", "gps_sats", "inn_gps_pos", "inn_gps_vel",
            "tr_vel", "tr_pos", "tr_hgt", "tr_mag",
            "batt_v", "batt_i"]
MECH = {"no_fault": 0, "motor": 1, "acce": 2, "gyro": 3, "mag": 4, "baro": 5, "GPS": 6}

TOPICS = {
    "vehicle_local_position_0": ["x", "y", "z", "vx", "vy", "vz"],
    "vehicle_local_position_setpoint_0": ["x", "y", "z", "vx", "vy", "vz"],
    "vehicle_attitude_0": ["q[0]", "q[1]", "q[2]", "q[3]"],
    "vehicle_attitude_setpoint_0": ["q_d[0]", "q_d[1]", "q_d[2]", "q_d[3]", "thrust_body[2]"],
    "vehicle_angular_velocity_0": ["xyz[0]", "xyz[1]", "xyz[2]"],
    "vehicle_rates_setpoint_0": ["roll", "pitch", "yaw"],
    "actuator_outputs_0": ["output[0]", "output[1]", "output[2]", "output[3]"],
    "sensor_combined_0": ["accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]",
                          "gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]"],
    "estimator_status_0": ["vibe[0]", "vibe[1]", "vel_test_ratio", "pos_test_ratio", "hgt_test_ratio",
                           "mag_test_ratio"],
    "vehicle_magnetometer_0": ["magnetometer_ga[0]", "magnetometer_ga[1]", "magnetometer_ga[2]"],
    "vehicle_air_data_0": ["baro_alt_meter"],
    "estimator_innovations_0": ["gps_hpos[0]", "gps_hpos[1]", "gps_hvel[0]", "gps_hvel[1]", "baro_vpos",
                                "mag_field[0]", "mag_field[1]", "mag_field[2]"],
    "vehicle_gps_position_0": ["eph", "satellites_used"],
    "battery_status_0": ["voltage_v", "current_a"],
    "vehicle_land_detected_0": ["landed"],
    "rfly_ctrl_lxl_0": ["id", "mode"] + [f"controls[{i}]" for i in range(8)],
}


def _interp(T, t, x, hold=False):
    if t is None or len(t) < 2:
        return np.full(len(T), np.nan)
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.full(len(T), np.nan)
    t, x = t[ok], x[ok]
    if hold:
        i = np.clip(np.searchsorted(t, T, side="right") - 1, 0, len(t) - 1)
        y = x[i]
    else:
        y = np.interp(T, t, x)
    y[(T < t[0]) | (T > t[-1] + 1.0)] = np.nan
    return y


def _rolling_std(x, n):
    s = pd.Series(x)
    return s.rolling(n, min_periods=2).std().to_numpy()


def _quat_angle(q1, q2):
    d = np.abs(np.sum(q1 * q2, 0))
    return 2 * np.arccos(np.clip(d, 0, 1))


def read_case(zf, members):
    """Topic -> DataFrame (needed columns plus time in seconds) for one flight case."""
    L = {}
    for topic, cols in TOPICS.items():
        m = [n for n in members if n.endswith("_" + topic + ".csv")]
        if not m:
            continue
        df = pd.read_csv(io.BytesIO(zf.read(m[0])), usecols=lambda c: c == "timestamp" or c in cols)
        df["t"] = df["timestamp"] * 1e-6
        L[topic] = df
    return L


def fault_info(L):
    """Fault ID, mode, parameters, injection and end times from rfly_ctrl_lxl."""
    d = L.get("rfly_ctrl_lxl_0")
    if d is None:
        return dict(fid=-1, fmode=-1, fpar=np.full(8, np.nan), t_on=np.nan, t_off=np.nan)
    f = d[(d["id"] != 1500) & (d["id"] > 100000)]
    if len(f) == 0:
        return dict(fid=0, fmode=-1, fpar=np.full(8, np.nan), t_on=np.nan, t_off=np.nan)
    on = f["t"].iloc[0]
    after = d[(d["t"] > on) & (d["id"] == 1500)]
    off = after["t"].iloc[0] if len(after) else d["t"].iloc[-1]
    return dict(fid=int(f["id"].iloc[0]), fmode=int(f["mode"].iloc[0]),
                fpar=f[[f"controls[{i}]" for i in range(8)]].iloc[0].to_numpy(float), t_on=on, t_off=off)


def evidence(L):
    """Evidence matrix (K, len(CHANNELS)), grid T (s) and landed flag of a parsed case."""
    lp = L["vehicle_local_position_0"]
    T = np.arange(lp["t"].iloc[0], lp["t"].iloc[-1], 1.0 / RATE)

    def g(topic, name, hold=False):
        d = L.get(topic)
        if d is None or name not in d:
            return np.full(len(T), np.nan)
        return _interp(T, d["t"].to_numpy(), d[name].to_numpy(), hold)

    sp = "vehicle_local_position_setpoint_0"
    ex, ey, ez = (g("vehicle_local_position_0", c) - g(sp, c, True) for c in ("x", "y", "z"))
    ev = np.sqrt(sum((g("vehicle_local_position_0", c) - g(sp, c, True)) ** 2 for c in ("vx", "vy", "vz")))
    q = np.stack([g("vehicle_attitude_0", f"q[{i}]") for i in range(4)])
    qd = np.stack([g("vehicle_attitude_setpoint_0", f"q_d[{i}]", True) for i in range(4)])
    w = np.stack([g("vehicle_angular_velocity_0", f"xyz[{i}]") for i in range(3)])
    wd = np.stack([g("vehicle_rates_setpoint_0", c, True) for c in ("roll", "pitch", "yaw")])
    mot = np.stack([g("actuator_outputs_0", f"output[{i}]") for i in range(4)])
    mn = np.nanmean(mot, 0)
    acc = np.stack([g("sensor_combined_0", f"accelerometer_m_s2[{i}]") for i in range(3)])
    gyr = np.stack([g("sensor_combined_0", f"gyro_rad[{i}]") for i in range(3)])
    accn = np.sqrt((acc ** 2).sum(0)); gyrn = np.sqrt((gyr ** 2).sum(0))
    mag = np.stack([g("vehicle_magnetometer_0", f"magnetometer_ga[{i}]") for i in range(3)])
    magn = np.sqrt((mag ** 2).sum(0))
    inn = lambda *names: np.sqrt(sum(g("estimator_innovations_0", n) ** 2 for n in names))
    baro = g("vehicle_air_data_0", "baro_alt_meter"); z = g("vehicle_local_position_0", "z")
    bd = baro + z
    n1 = int(RATE)
    E = np.stack([
        np.sqrt(ex ** 2 + ey ** 2), np.abs(ez), ev, _quat_angle(q, qd), np.sqrt(((w - wd) ** 2).sum(0)),
        mn, np.nanstd(mot, 0) / (np.abs(mn) + 1e-3), np.nanmax(np.abs(mot - mn), 0) / (np.abs(mn) + 1e-3),
        g("vehicle_attitude_setpoint_0", "thrust_body[2]", True),
        np.abs(accn - 9.81), _rolling_std(accn, n1), _rolling_std(gyrn, n1),
        g("estimator_status_0", "vibe[1]"), g("estimator_status_0", "vibe[0]"),
        magn, _rolling_std(magn, n1), inn("mag_field[0]", "mag_field[1]", "mag_field[2]"),
        bd, np.abs(g("estimator_innovations_0", "baro_vpos")),
        g("vehicle_gps_position_0", "eph", True), g("vehicle_gps_position_0", "satellites_used", True),
        inn("gps_hpos[0]", "gps_hpos[1]"), inn("gps_hvel[0]", "gps_hvel[1]"),
        g("estimator_status_0", "vel_test_ratio"), g("estimator_status_0", "pos_test_ratio"),
        g("estimator_status_0", "hgt_test_ratio"), g("estimator_status_0", "mag_test_ratio"),
        g("battery_status_0", "voltage_v", True), g("battery_status_0", "current_a", True),
    ], 1)
    landed = g("vehicle_land_detected_0", "landed", True)
    return E.astype(np.float32), T, landed.astype(np.float32)


def cases(zf):
    """Case folders of an archive: (status, mechanism folder, case id) -> member names."""
    out = {}
    for n in zf.namelist():
        p = n.split("/")
        if len(p) >= 3 and p[1]:
            out.setdefault((p[0], p[1]), []).append(n)
    return out


def mechanism(archive, top):
    """Mechanism and flight status of a case from the archive name (Real-, HIL- or SIL-) and its folder."""
    name = os.path.basename(archive).lower().replace(" ", "").replace("_", "")
    if "nofault" in name:
        return "no_fault", top
    if "motor" in name:
        return "motor", top
    status, sensor = top.split("-")
    return sensor, status


def archive_tag(archive):
    """File-name tag of an archive: 'HIL-No Fault.zip' -> 'HIL-No_Fault', 'HIL-Motor(1).zip' -> 'HIL-Motor1'."""
    t = os.path.basename(archive)
    t = t[:-4] if t.lower().endswith(".zip") else t
    return t.replace(" ", "_").replace("(", "").replace(")", "")


if __name__ == "__main__":
    arc, out = sys.argv[1], sys.argv[2]
    zf = zipfile.ZipFile(arc)
    cs = sorted(cases(zf).items())
    a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    b = int(sys.argv[4]) if len(sys.argv) > 4 else len(cs)
    os.makedirs(out, exist_ok=True)
    tag = archive_tag(arc)
    for (top, cid), members in cs[a:b]:
        fn = os.path.join(out, f"{tag}__{top}__{cid}.npz")
        if os.path.exists(fn):
            continue
        try:
            L = read_case(zf, members)
            E, T, landed = evidence(L)
            fi = fault_info(L)
            mech, status = mechanism(arc, top)
            np.savez_compressed(fn, E=E, T=T, landed=landed, mech=MECH[mech], status=status, case=cid,
                                **{k: v for k, v in fi.items()})
            print("ok", tag, top, cid, E.shape, fi["fid"], round(float(fi["t_on"] - T[0]), 1) if np.isfinite(fi["t_on"]) else None, flush=True)
        except Exception as e:
            print("FAIL", tag, top, cid, repr(e)[:200], flush=True)
