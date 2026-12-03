"""One batch of the software-in-the-loop test: recorder, n assessor nodes and the simulator node.

ros2 launch gaaif_ros sil.launch.py n:=4 first:=0 mode:=efe clock:=realtime out:=/tmp/run.pkl
(GAAIF_ROOT must point to the repository and GAAIF_RESULTS to its results directory.)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    n = int(LaunchConfiguration("n").perform(context)); first = int(LaunchConfiguration("first").perform(context))
    mode = LaunchConfiguration("mode").perform(context); seed = 4603 + first
    out = [Node(package="gaaif_ros", executable="recorder", parameters=[{"n": n}])]
    out += [Node(package="gaaif_ros", executable="assessor", parameters=[{"vehicle": i, "mode": mode,
                                                                          "seed": seed * 100 + i, "kappa": 0.25}])
            for i in range(n)]
    out.append(Node(package="gaaif_ros", executable="sim", parameters=[{
        "first": first, "n": n, "clock": LaunchConfiguration("clock").perform(context),
        "out": LaunchConfiguration("out").perform(context)}]))
    return out


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("n", default_value="4"), DeclareLaunchArgument("first", default_value="0"),
                              DeclareLaunchArgument("mode", default_value="efe"),
                              DeclareLaunchArgument("clock", default_value="realtime"),
                              DeclareLaunchArgument("out", default_value="/tmp/gaaif_sil.pkl"),
                              OpaqueFunction(function=nodes)])
