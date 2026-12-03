"""Runs of the software-in-the-loop test: one simulator node, one assessor node per vehicle and a recorder node,
started as separate processes for every batch of vehicles.

usage: python -m gaaif_ros.run_sil lockstep|realtime passive|efe <n vehicles> <first episodes, comma separated>
Outputs: <results>/ros/run_<clock>_<mode>_n<n>_f<first>.pkl (simulator) and ..._belief.pkl (recorder)
"""
import os
import signal
import subprocess
import sys
import time

from . import sil


def launch(args, log, domain):
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain))          # every run in its own DDS domain
    return subprocess.Popen([sys.executable, "-m"] + args, stdout=log, stderr=subprocess.STDOUT, env=env)


def one_run(clock, mode, n, first):
    out = str(sil.ros_dir() / f"run_{clock}_{mode}_n{n}_f{first}.pkl")
    logdir = sil.ros_dir() / "logs"; logdir.mkdir(exist_ok=True)
    log = open(logdir / f"run_{clock}_{mode}_n{n}_f{first}.log", "w")
    env_seed = 4603 + first                       # noise seed of the batch, as in gaaif_ros.prepare.offline
    domain = 1 + (n * 37 + first + (0 if mode == "efe" else 101)) % 200
    procs = [launch(["gaaif_ros.recorder_node", "--ros-args", "-p", f"n:={n}"], log, domain)]
    for i in range(n):
        procs.append(launch(["gaaif_ros.assessor_node", "--ros-args", "-p", f"vehicle:={i}", "-p", f"mode:={mode}",
                             "-p", f"seed:={sil.policy_seed(env_seed, i)}", "-p", f"kappa:={sil.KAPPA}"], log, domain))
    t0 = time.time()
    sim = launch(["gaaif_ros.sim_node", "--ros-args", "-p", f"first:={first}", "-p", f"n:={n}", "-p", f"clock:={clock}",
                  "-p", f"out:={out}"], log, domain)
    rc = sim.wait()
    try:
        procs[0].wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    for p in procs[1:] + procs[:1]:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    log.close()
    print(f"{clock} {mode} n={n} first={first}: exit {rc}, {time.time() - t0:.0f} s", flush=True)
    return rc


def main():
    clock, mode, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    firsts = [int(x) for x in sys.argv[4].split(",")]
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
    for first in firsts:
        if one_run(clock, mode, n, first) != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
