"""Recorder node: stores the beliefs of all vehicles and writes them next to the output of the simulator node.

ros2 run gaaif_ros recorder --ros-args -p n:=4
"""
import pickle
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from . import sil
from .assessor_node import QOS

K_MAX = 400


class Recorder(Node):
    def __init__(self):
        super().__init__("gaaif_recorder")
        self.n = self.declare_parameter("n", 4).value
        self.Q = np.full((self.n, K_MAX, sil.NSTATE), np.nan)
        self.QM = np.full((self.n, K_MAX, sil.NSTATE), np.nan)
        self.t = np.full((self.n, K_MAX), np.nan)
        self.done = None
        for i in range(self.n):
            self.create_subscription(Float64MultiArray, sil.topic(i, "belief"), lambda m, i=i: self.on_belief(i, m), QOS)
        self.create_subscription(String, "/gaaif/done", self.on_done, QOS)

    def on_belief(self, i, msg):
        d = np.asarray(msg.data, float); k = int(d[0])
        self.Q[i, k] = d[1:1 + sil.NSTATE]; self.QM[i, k] = d[1 + sil.NSTATE:]; self.t[i, k] = time.monotonic()

    def on_done(self, msg):
        self.done = msg.data


def main():
    rclpy.init()
    node = Recorder()
    try:
        while rclpy.ok() and node.done is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        t_end = time.monotonic() + 1.0                    # beliefs of the last frame still in flight
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.05)
        with open(node.done.replace(".pkl", "_belief.pkl"), "wb") as fh:
            pickle.dump(dict(Q=node.Q, QM=node.QM, t=node.t), fh)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
