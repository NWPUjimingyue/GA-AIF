"""Evidence extraction from the hardware-in-the-loop (HIL) archives of RflyMAD.

The HIL archives (HIL_Motor_1.zip, HIL_Motor_2.zip, HIL-Sensors.zip, HIL-NoFault.zip) store each flight
as a PX4 ULog file instead of the per-topic CSV files of the real-flight archives. This reader parses
the ULog of every case with pyulog, builds the same topic tables as method/rfly_extract.py and reduces
them with the same evidence and fault functions, so the HIL evidence matches the real-flight evidence
channel by channel. Only the resulting small arrays leave the machine that holds the archives.

Usage: python3 rfly_extract_ulog.py ARCHIVE.zip OUT_DIR [START STOP]
Requires pyulog (pip install pyulog).

Case folders: the component 'TestCase_<n>_<id>' names a flight; the component before it gives the
flight status and, for sensor faults, the sensor ('acce-GPS' is a GNSS fault during acceleration).
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from pyulog import ULog

try:
    from .rfly_extract import TOPICS, MECH, evidence, fault_info
except ImportError:                                   # run as a script next to rfly_extract.py
    from rfly_extract import TOPICS, MECH, evidence, fault_info


def read_ulog(raw):
    """Topic -> DataFrame (needed columns plus time in seconds) from the bytes of one ULog file."""
    names = sorted({t.rsplit("_", 1)[0] for t in TOPICS})
    u = ULog(io.BytesIO(raw), message_name_filter_list=names)
    L = {}
    for d in u.data_list:
        key = f"{d.name}_{d.multi_id}"
        if key not in TOPICS or key in L:
            continue
        cols = ["timestamp"] + [c for c in TOPICS[key] if c in d.data]
        df = pd.DataFrame({c: np.asarray(d.data[c], dtype=float) for c in cols})
        df["t"] = df["timestamp"] * 1e-6
        L[key] = df
    return L


def cases(zf):
    """(status folder, case folder) -> ULog member of every flight case of an archive."""
    out = {}
    for n in zf.namelist():
        if not n.lower().endswith(".ulg"):
            continue
        p = n.split("/")
        j = next((i for i, c in enumerate(p) if c.startswith("TestCase_")), None)
        if j is None or j == 0:
            continue
        key = (p[j - 1], p[j])
        if key not in out or zf.getinfo(n).file_size > zf.getinfo(out[key]).file_size:
            out[key] = n
    return out


def mechanism(archive, top):
    """Mechanism and flight status from the archive name and the status folder."""
    name = os.path.basename(archive).lower().replace(" ", "").replace("_", "").replace("-", "")
    if "nofault" in name:
        return "no_fault", top
    if "motor" in name:
        return "motor", top.split("-")[0]
    status, sensor = top.split("-")
    return sensor, status


if __name__ == "__main__":
    arc, out = sys.argv[1], sys.argv[2]
    zf = zipfile.ZipFile(arc)
    cs = sorted(cases(zf).items())
    a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    b = int(sys.argv[4]) if len(sys.argv) > 4 else len(cs)
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(arc)[:-4].replace(" ", "_")
    for (top, cid), member in cs[a:b]:
        fn = os.path.join(out, f"{tag}__{top}__{cid}.npz")
        if os.path.exists(fn):
            continue
        try:
            L = read_ulog(zf.read(member))
            E, T, landed = evidence(L)
            fi = fault_info(L)
            mech, status = mechanism(arc, top)
            np.savez_compressed(fn, E=E, T=T, landed=landed, mech=MECH[mech], status=status, case=cid,
                                **{k: v for k, v in fi.items()})
            print("ok", tag, top, cid, E.shape, fi["fid"],
                  round(float(fi["t_on"] - T[0]), 1) if np.isfinite(fi["t_on"]) else None, flush=True)
        except Exception as e:                       # noqa: BLE001
            print("FAIL", tag, top, cid, repr(e)[:200], flush=True)
