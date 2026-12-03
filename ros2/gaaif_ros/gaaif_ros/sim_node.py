"""Simulator node: flies a batch of vehicles in closed loop with one GA-AIF assessor node per vehicle.

At every frame the node publishes the evidence of each vehicle on /uav<i>/gaaif/evidence and waits for the
probe commands on /uav<i>/gaaif/probe_cmd. In lockstep mode it waits for every command. In real-time mode
frame k + 1 starts at the wall-clock time T0 + (k + 1) 0.1 s, and a command that has not arrived by then is
dropped (the vehicle flies on without a probe), so the assessors must keep up with the frame rate.

ros2 run gaaif_ros sim --ros-args -p first:=0 -p n:=4 -p clock:=realtime -p out:=/tmp/run.pkl
"""
import pickle
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from . import compat
from . import sil
from .assessor_node import QOS

common = compat.patch_common()
from sim import core as C                                   # noqa: E402


class Proxy:
    """Policy of the simulator: forwards every frame to the assessor nodes and returns their commands."""

    def __init__(self, node, n, K, realtime):
        self.node = node; self.n = n; self.realtime = realtime; self.T0 = None; self.last = None
        self.rx = {}
        z = lambda: np.full((n, K), np.nan)
        self.log = dict(pub=z(), rx=z(), recv=z(), comp=z(), send=z(), miss=np.zeros((n, K), bool),
                        sim=np.full(K, np.nan), late=np.full(K, np.nan))

    def on_cmd(self, i, msg):
        k, cmd, stamp, t_recv, t_comp, t_send = sil.unpack_cmd(msg.data)
        t_rx = time.monotonic()
        self.rx[(i, k)] = cmd
        L = self.log
        if 0 <= k < L["rx"].shape[1]:
            L["rx"][i, k] = t_rx; L["recv"][i, k] = t_recv; L["comp"][i, k] = t_comp; L["send"][i, k] = t_send

    def __call__(self, k, e_k, pr_k, idle):
        now = time.monotonic(); L = self.log
        if self.T0 is None:
            self.T0 = now
        if self.last is not None:
            L["sim"][k] = now - self.last                       # simulation of frame k (physics, camera, detector)
        L["late"][k] = now - (self.T0 + k * C.DTF)              # evidence ready after the tick of frame k
        for i in range(self.n):
            m = Float64MultiArray()
            stamp = time.monotonic()
            m.data = sil.pack_evidence(k, k * C.DTF, pr_k[i], idle[i], stamp, e_k[i])
            self.node.pub_ev[i].publish(m); L["pub"][i, k] = stamp
        deadline = self.T0 + (k + 1) * C.DTF if self.realtime else now + 60.0
        while not all((i, k) in self.rx for i in range(self.n)):
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            rclpy.spin_once(self.node, timeout_sec=min(rem, 0.005))
        if not self.realtime and not all((i, k) in self.rx for i in range(self.n)):
            raise RuntimeError(f"no command for frame {k} within 60 s")
        cmd = dict(type=np.zeros(self.n, int), omega=np.zeros(self.n), amp=np.zeros(self.n), dur=np.zeros(self.n),
                   wave=np.zeros(self.n, int), hold=np.full(self.n, 0.1), cool=np.full(self.n, sil.COOL))
        for i in range(self.n):
            c = self.rx.pop((i, k), None)
            if c is None:
                L["miss"][i, k] = True                          # deadline missed: no probe at this frame
                continue
            for f in cmd:
                cmd[f][i] = c[f]
        if self.realtime:
            while time.monotonic() < deadline:                  # hold the frame rate; late commands are logged
                rclpy.spin_once(self.node, timeout_sec=max(0.0, min(deadline - time.monotonic(), 0.005)))
        self.last = time.monotonic()
        return cmd


class Sim(Node):
    def __init__(self):
        super().__init__("gaaif_sim")
        self.first = self.declare_parameter("first", 0).value
        self.n = self.declare_parameter("n", 4).value
        self.clock = self.declare_parameter("clock", "realtime").value
        self.out = self.declare_parameter("out", "/tmp/gaaif_sil.pkl").value
        self.pub_ev = [self.create_publisher(Float64MultiArray, sil.topic(i, "evidence"), QOS) for i in range(self.n)]
        self.pub_done = self.create_publisher(String, "/gaaif/done", QOS)
        self.proxy = None
        for i in range(self.n):
            self.create_subscription(Float64MultiArray, sil.topic(i, "probe_cmd"),
                                     lambda m, i=i: self.proxy is not None and self.proxy.on_cmd(i, m), QOS)

    def wait_for_graph(self, timeout=120.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            ok = all(p.get_subscription_count() >= 1 for p in self.pub_ev)
            ok &= all(self.count_publishers(sil.topic(i, "probe_cmd")) >= 1 for i in range(self.n))
            ok &= all(self.count_subscribers(sil.topic(i, "belief")) >= 1 for i in range(self.n))
            if ok:
                return time.monotonic() - t0
            rclpy.spin_once(self, timeout_sec=0.1)
        raise RuntimeError("assessor or recorder nodes not found")

    def run(self):
        P, O, _ = common.load_assets(band=0.4)
        ep = compat.load(sil.ros_dir() / "episodes.pkl")
        idx = np.arange(self.first, self.first + self.n)
        sp = sil.batch_spec(ep["spec"], idx)
        K = int(round(C.T_EP / C.DTF))
        t_graph = self.wait_for_graph()
        time.sleep(1.0)                                          # let the matched endpoints settle
        self.proxy = Proxy(self, self.n, K, self.clock == "realtime")
        self.get_logger().info(f"vehicles {idx[0]}-{idx[-1]}: {self.clock} run starts (graph after {t_graph:.1f} s)")
        t0 = time.monotonic()
        o = C.simulate(sp, P, O, policy=self.proxy, rng_seed=ep["seed"] + self.first)
        wall = time.monotonic() - t0
        res = {k: o[k] for k in ("E", "labels", "probe", "cls", "grade", "mission", "minsep")}
        res.update(log=self.proxy.log, wall=wall, idx=idx, clock=self.clock)
        with open(self.out, "wb") as fh:
            pickle.dump(res, fh)
        miss = self.proxy.log["miss"].mean()
        self.get_logger().info(f"done in {wall:.1f} s, missed deadlines {100 * miss:.2f}%")
        m = String(); m.data = self.out
        for _ in range(5):
            self.pub_done.publish(m); rclpy.spin_once(self, timeout_sec=0.2)


def main():
    rclpy.init()
    node = Sim()
    try:
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
