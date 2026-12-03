"""Repository path and file loading for the ROS 2 nodes.

The nodes import the simulator and the assessor of the repository unchanged. ROS 2 Humble is built against
NumPy 1.26, whereas the shipped pickles were written under NumPy 2, so :func:`load` maps the module path
``numpy._core`` of NumPy 2 to ``numpy.core`` when the running NumPy lacks it.
"""
import os
import pickle
import sys

ROOT = os.environ.get("GAAIF_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")          # one thread per node, so every node computes the same floating point


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            try:
                import numpy._core  # noqa: F401
            except ImportError:
                module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def load(path):
    """Load a pickle written under NumPy 1 or NumPy 2."""
    with open(path, "rb") as fh:
        return _Unpickler(fh).load()


def patch_common():
    """Route the pickle loading of experiments.common through :func:`load`."""
    from experiments import common
    common.load_pickle = lambda name: load(common.find(name))
    return common
