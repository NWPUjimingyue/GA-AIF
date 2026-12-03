# gaaif_ros: ROS 2 software-in-the-loop test of GA-AIF

The simulator and the assessor of the repository run unchanged as ROS 2 Humble nodes (Section V-F of the paper,
Section S7-F of the supplement). Each vehicle `i` has three `std_msgs/Float64MultiArray` topics in `/uav<i>/gaaif`:
`evidence` (simulator to assessor, 10 Hz), `probe_cmd` (assessor to simulator) and `belief` (assessor to recorder);
the layouts are documented in `gaaif_ros/sil.py`. In real time, frame k+1 starts 0.1 s after frame k and a later
command is dropped.

## Environment

ROS 2 Humble from RoboStack (conda-forge) on Linux, with the scientific packages of the repository:

    micromamba create -p ./ros-env -c robostack-staging -c conda-forge python=3.11 ros-humble-ros-base \
        ros-humble-rclpy ros-humble-std-msgs numpy=1.26 scipy scikit-learn jax jaxlib optax
    export GAAIF_ROOT=/path/to/GA-AIF GAAIF_RESULTS=/path/to/results
    export PYTHONPATH=$GAAIF_ROOT/ros2/gaaif_ros:$GAAIF_ROOT

ROS 2 Humble uses NumPy 1.26; `gaaif_ros.compat` reads the pickles of the repository, written under NumPy 2.

## Steps (about 25 minutes on two cores)

    python -m gaaif_ros.prepare assessor,episodes      # assessor with belief reasoning and the 28 test episodes
    python -m gaaif_ros.run_sil realtime efe 4 0,4,8,12,16,20,24
    python -m gaaif_ros.run_sil realtime passive 4 0,4,8,12,16,20,24
    for n in 1 2 8 12 16; do python -m gaaif_ros.run_sil realtime efe $n 0; done
    python -m gaaif_ros.analyse                       # agreement with offline runs, timing, figures/data/fig_ros.json

`run_sil` starts every node as its own process in its own DDS domain; `lockstep` instead of `realtime` waits for
every command. With colcon, `colcon build` in a workspace that contains this folder installs the executables `sim`,
`assessor` and `recorder` and the launch file `sil.launch.py`. Run on an otherwise idle machine, since the timing
depends on the load.
