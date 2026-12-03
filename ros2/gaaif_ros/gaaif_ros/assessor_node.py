"""GA-AIF assessor node of one vehicle.

Subscribes to /uav<i>/gaaif/evidence, updates the belief of the vehicle with each frame, decides on a probe by
expected free energy and publishes the probe command and the belief.

ros2 run gaaif_ros assessor --ros-args -p vehicle:=0 -p mode:=efe -p seed:=460300 -p kappa:=0.25
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64MultiArray

from . import sil

QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)


class Assessor(Node):
    def __init__(self):
        super().__init__("gaaif_assessor")
        self.i = self.declare_parameter("vehicle", 0).value
        mode = self.declare_parameter("mode", "efe").value
        seed = self.declare_parameter("seed", 0).value
        kappa = self.declare_parameter("kappa", sil.KAPPA).value
        self.pol = sil.make_policy(mode, seed, kappa)
        import copy
        import numpy as np
        self.np = np
        w = copy.deepcopy(self.pol)                    # warm-up on a copy: first calls load modules and caches
        for k in range(3):
            w(k, np.ones((1, sil.NE)), np.zeros(1, int), np.ones(1, bool))
        self.pub_cmd = self.create_publisher(Float64MultiArray, sil.topic(self.i, "probe_cmd"), QOS)
        self.pub_bel = self.create_publisher(Float64MultiArray, sil.topic(self.i, "belief"), QOS)
        self.create_subscription(Float64MultiArray, sil.topic(self.i, "evidence"), self.on_evidence, QOS)
        self.get_logger().info(f"vehicle {self.i}: GA-AIF assessor ready ({mode}, kappa {kappa})")

    def on_evidence(self, msg):
        t_recv = time.monotonic()
        k, _, pi, idle, stamp, e = sil.unpack_evidence(msg.data)
        np = self.np
        c0 = time.perf_counter()
        cmd = self.pol(k, e[None], np.array([pi]), np.array([idle]))
        t_comp = time.perf_counter() - c0
        out = Float64MultiArray()
        out.data = sil.pack_cmd(k, cmd, stamp, t_recv, t_comp, time.monotonic())
        self.pub_cmd.publish(out)
        b = Float64MultiArray()
        qM = np.exp(self.pol.f.lqM[0]) if hasattr(self.pol.f, "lqM") else self.pol.Q[-1][0]
        b.data = [float(k)] + [float(x) for x in self.pol.Q[-1][0]] + [float(x) for x in qM]
        self.pub_bel.publish(b)


def main():
    rclpy.init()
    node = Assessor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
