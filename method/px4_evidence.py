"""Evidence channels from PX4 flight logs (ULog) for the validation on public flight records.

The public records of Section S4 of the supplement are PX4 logs. This module reads the uORB topics
that every PX4 log of these datasets contains and computes, on a 10 Hz grid, the
counterparts of the passive evidence blocks of the benchmark (Table S2):

    dynamics      horizontal and vertical position tracking error, velocity tracking
                  error, attitude error, angular rate error
    actuation     mean motor command, spread of the motor commands, saturation,
                  collective thrust setpoint
    inertial      deviation of the specific force from gravity, accelerometer and gyro
                  variability over the last second
    magnetometer  deviation of the field magnitude from its flight median, variability
    barometer     discrepancy between barometric and estimated altitude
    navigation    GNSS horizontal accuracy, satellites used, receiver noise, jamming
                  indicator, discrepancy between GNSS and estimated velocity, test
                  ratios of the estimator for velocity, position, height and magnetometer
    power         battery voltage and current

Every channel is a fixed function of the log, independent of the label. Topics or
fields absent from a log yield a channel of NaN, which the caller replaces by the
nominal median. Topic and field names follow PX4 v1.11 to v1.13.
"""
import numpy as np

RATE = 10.0
CHANNELS = ["pos_err_xy", "pos_err_z", "vel_err", "att_err", "rate_err",
            "mot_mean", "mot_spread", "mot_sat", "thrust_sp",
            "acc_dev", "acc_std", "gyr_std",
            "mag_dev", "mag_std",
            "baro_dev",
            "gps_eph", "gps_sats", "gps_noise", "gps_jam", "gps_vel_dev",
            "tr_vel", "tr_pos", "tr_hgt", "tr_mag",
            "batt_v", "batt_i"]


def read_ulog(path, topics=None):
    """Topic -> dict of field arrays (and 't' in seconds) of a ULog file; first instance of each topic."""
    from pyulog import ULog
    ul = ULog(path, topics, True)
    out = {}
    for d in ul.data_list:
        if d.name in out:
            continue
        f = {k: np.asarray(v) for k, v in d.data.items()}
        f["t"] = f["timestamp"] * 1e-6
        out[d.name] = f
    return out


def _interp(T, t, x):
    """Linear interpolation of x(t) onto T, NaN outside the support."""
    if t is None or len(t) < 2:
        return np.full(len(T), np.nan)
    y = np.interp(T, t, x.astype(float))
    y[(T < t[0]) | (T > t[-1])] = np.nan
    return y


def _field(L, topic, name):
    d = L.get(topic)
    if d is None or name not in d:
        return None, None
    return d["t"], d[name]


def _get(L, T, topic, name):
    t, x = _field(L, topic, name)
    return _interp(T, t, x) if t is not None else np.full(len(T), np.nan)


def _rolling_std(x, n):
    """Causal standard deviation over the last n samples."""
    out = np.full(len(x), np.nan)
    for k in range(len(x)):
        w = x[max(0, k - n + 1):k + 1]
        w = w[np.isfinite(w)]
        if len(w) > 1:
            out[k] = w.std()
    return out


def _quat_angle(q1, q2):
    """Angle between attitude quaternions (rows w, x, y, z)."""
    d = np.abs(np.sum(q1 * q2, 0))
    return 2 * np.arccos(np.clip(d, 0, 1))


def evidence(L, t0=None, t1=None):
    """Evidence matrix (K, len(CHANNELS)) and grid T (s) of a parsed log L."""
    lp = L.get("vehicle_local_position")
    if lp is None:
        raise ValueError("no vehicle_local_position")
    a = lp["t"][0] if t0 is None else t0
    b = lp["t"][-1] if t1 is None else t1
    T = np.arange(a, b, 1.0 / RATE)
    g = lambda tp, nm: _get(L, T, tp, nm)
    sp = "vehicle_local_position_setpoint" if "vehicle_local_position_setpoint" in L else "trajectory_setpoint"
    ex, ey, ez = g("vehicle_local_position", "x") - g(sp, "x"), g("vehicle_local_position", "y") - g(sp, "y"), \
        g("vehicle_local_position", "z") - g(sp, "z")
    ev = np.sqrt(sum((g("vehicle_local_position", c) - g(sp, c)) ** 2 for c in ("vx", "vy", "vz")))
    q = np.stack([g("vehicle_attitude", f"q[{i}]") for i in range(4)])
    qd = np.stack([g("vehicle_attitude_setpoint", f"q_d[{i}]") for i in range(4)])
    w = np.stack([g("vehicle_angular_velocity", f"xyz[{i}]") for i in range(3)])
    wd = np.stack([g("vehicle_rates_setpoint", c) for c in ("roll", "pitch", "yaw")])
    mot = np.stack([g("actuator_outputs", f"output[{i}]") for i in range(4)])
    mn = np.nanmean(mot, 0)
    acc = np.stack([g("sensor_combined", f"accelerometer_m_s2[{i}]") for i in range(3)])
    gyr = np.stack([g("sensor_combined", f"gyro_rad[{i}]") for i in range(3)])
    mag = np.stack([g("vehicle_magnetometer", f"magnetometer_ga[{i}]") for i in range(3)])
    mag_n = np.sqrt((mag ** 2).sum(0))
    gv = np.stack([g("vehicle_gps_position", c) for c in ("vel_n_m_s", "vel_e_m_s", "vel_d_m_s")])
    lv = np.stack([g("vehicle_local_position", c) for c in ("vx", "vy", "vz")])
    n1 = int(RATE)
    E = np.stack([
        np.sqrt(ex ** 2 + ey ** 2), np.abs(ez), ev,
        _quat_angle(q, qd), np.sqrt(((w - wd) ** 2).sum(0)),
        mn, np.nanstd(mot, 0) / (np.abs(mn) + 1e-3), np.nanmean(mot > 0.95 * np.nanmax(mot), 0),
        g("vehicle_attitude_setpoint", "thrust_body[2]"),
        np.abs(np.sqrt((acc ** 2).sum(0)) - 9.81), _rolling_std(np.sqrt((acc ** 2).sum(0)), n1),
        _rolling_std(np.sqrt((gyr ** 2).sum(0)), n1),
        np.abs(mag_n - np.nanmedian(mag_n)), _rolling_std(mag_n, n1),
        np.abs(g("vehicle_air_data", "baro_alt_meter") - np.nanmedian(g("vehicle_air_data", "baro_alt_meter"))
               + g("vehicle_local_position", "z") - np.nanmedian(g("vehicle_local_position", "z"))),
        g("vehicle_gps_position", "eph"), g("vehicle_gps_position", "satellites_used"),
        g("vehicle_gps_position", "noise_per_ms"), g("vehicle_gps_position", "jamming_indicator"),
        np.sqrt(((gv - lv) ** 2).sum(0)),
        g("estimator_status", "vel_test_ratio"), g("estimator_status", "pos_test_ratio"),
        g("estimator_status", "hgt_test_ratio"), g("estimator_status", "mag_test_ratio"),
        g("battery_status", "voltage_v"), g("battery_status", "current_a"),
    ], 1)
    return E.astype(np.float32), T
