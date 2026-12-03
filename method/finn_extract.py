"""Evidence extraction from the PX4 stealthy GPS spoofing records of Finn et al. (2024).

Runs next to the archive PX4_Simulation_Data.zip: every merged flight log of
the archive (one CSV per flight with the GPS, barometer, IMU and magnetometer
readings of the PX4 SITL vehicle and the flag ``attack_enabled``) is read and
reduced to evidence channels on a 10 Hz grid. Only the onboard readings enter
the evidence; the ground truth of the archive is not used.

Usage: python3 finn_extract.py PX4_Simulation_Data.zip OUT_DIR [START STOP]

Channels (navigation consistency, the counterparts of the navigation block of the benchmark):
    acc_res_h, acc_res_v   horizontal and vertical difference between the GPS
                           acceleration over 1 s and the mean IMU acceleration
                           (body specific force rotated to ENU, gravity removed)
    vel_res_h, vel_res_v   the same difference over 5 s, as a velocity
    pv_res_h               GPS displacement over 1 s minus the integral of the GPS velocity
    alt_res                GPS altitude minus barometric altitude, relative to the first 5 s
    vz_res                 GPS vertical velocity minus the barometric climb rate over 1 s
    spd_res                reported GPS speed minus the norm of the velocity components
    hdg_res                magnetometer heading minus the yaw of the attitude, relative to the first 5 s
    gps_spd, imu_acc, gyr  horizontal GPS speed, horizontal IMU acceleration, angular rate norm (context)
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

CHANNELS = ["acc_res_h", "acc_res_v", "vel_res_h", "vel_res_v", "pv_res_h", "alt_res", "vz_res", "spd_res",
            "hdg_res", "gps_spd", "imu_acc", "gyr"]
DT = 0.1           # frame period (s)
R_E = 6378137.0    # earth radius (m)
G = 9.80665


def rotate(q, v):
    """Rotate body vectors v (K, 3) by unit quaternions q = (x, y, z, w) (K, 4)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def frames(d):
    """Reduce one merged log to 10 Hz frames: last reading of each column, mean of the IMU in the frame."""
    t = (d["time_usec"].values - d["time_usec"].values[0]) / 1e6
    k = np.floor(t / DT).astype(int)
    d = d.assign(k=k)
    last = d.groupby("k").last()
    imu = ["linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z",
           "angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]
    mean = d.groupby("k")[imu].mean()
    full = np.arange(k.max() + 1)
    last = last.reindex(full).ffill().bfill()
    mean = mean.reindex(full).ffill().bfill()
    return last, mean


def lagdiff(x, n):
    """x_k - x_(k-n), with the first n frames differenced against frame 0."""
    return x - x[np.maximum(np.arange(len(x)) - n, 0)]


def lagsum(x, n):
    """Sum of x over the last n frames (causal)."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x]), 0)
    k = np.arange(len(x))
    return c[k + 1] - c[np.maximum(k + 1 - n, 0)]


def evidence(d):
    last, mean = frames(d)
    lat0, lon0 = np.deg2rad(last["latitude_deg"].values[0]), np.deg2rad(last["longitude_deg"].values[0])
    e = (np.deg2rad(last["longitude_deg"].values) - lon0) * np.cos(lat0) * R_E
    n = (np.deg2rad(last["latitude_deg"].values) - lat0) * R_E
    z = last["altitude"].values
    p = np.c_[e, n, z]
    v = last[["velocity_east", "velocity_north", "velocity_up"]].values
    q = last[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].values
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    f = mean[["linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"]].values
    a_imu = rotate(q, f) - np.array([0.0, 0.0, G])
    gyr = np.linalg.norm(mean[["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]].values, axis=1)
    out = {}
    for name, w in (("acc", 10), ("vel", 50)):
        r = lagdiff(v, w) - lagsum(a_imu, w) * DT
        if name == "acc":
            r = r / (w * DT)
        out[f"{name}_res_h"] = np.linalg.norm(r[:, :2], axis=1)
        out[f"{name}_res_v"] = r[:, 2]
    pv = lagdiff(p, 10) - lagsum(v, 10) * DT
    out["pv_res_h"] = np.linalg.norm(pv[:, :2], axis=1)
    base = slice(0, 50)
    ab = z - last["pressure_altitude"].values
    out["alt_res"] = ab - np.median(ab[base])
    out["vz_res"] = v[:, 2] - lagdiff(last["pressure_altitude"].values, 10) / (10 * DT)
    out["spd_res"] = last["velocity"].values - np.linalg.norm(v, axis=1)
    mx, my = last["magnetic_field_x"].values, last["magnetic_field_y"].values
    # heading of the body x axis in ENU from the attitude, and from the horizontal magnetic field in the body frame
    xb = rotate(q, np.tile([1.0, 0.0, 0.0], (len(q), 1)))
    yaw = np.arctan2(xb[:, 1], xb[:, 0])
    hm = -np.arctan2(my, mx)
    h = np.angle(np.exp(1j * (hm - yaw)))
    out["hdg_res"] = np.angle(np.exp(1j * (h - np.angle(np.mean(np.exp(1j * h[base]))))))
    out["gps_spd"] = np.linalg.norm(v[:, :2], axis=1)
    out["imu_acc"] = np.linalg.norm(a_imu[:, :2], axis=1)
    out["gyr"] = gyr
    E = np.stack([out[c] for c in CHANNELS], 1).astype(np.float32)
    y = (last["attack_enabled"].values > 0.5).astype(np.int8)
    return E, y


def main(arc, out_dir, start=0, stop=None):
    os.makedirs(out_dir, exist_ok=True)
    z = zipfile.ZipFile(arc)
    names = sorted(x for x in z.namelist() if "/Merged/" in x and x.endswith(".csv"))[start:stop]
    for m in names:
        traj, cls, fn = m.split("/")[-3:]
        tag = f"{traj}__{cls}__{fn[:-4]}"
        dst = os.path.join(out_dir, tag + ".npz")
        if os.path.exists(dst):
            continue
        d = pd.read_csv(io.BytesIO(z.read(m)))
        E, y = evidence(d)
        np.savez_compressed(dst, E=E, y=y, traj=traj, cls=cls, name=tag)
        print(tag, E.shape, int(y.sum()), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 0, int(a[4]) if len(a) > 4 else None)
