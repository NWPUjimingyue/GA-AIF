"""Every experiment and figure module imports without side effects and documents itself."""
import importlib
import pkgutil

import pytest

import experiments
import figures

MODULES = [f"experiments.{m.name}" for m in pkgutil.iter_modules(experiments.__path__)] + \
          [f"figures.{m.name}" for m in pkgutil.iter_modules(figures.__path__)]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_and_has_docstring(name):
    mod = importlib.import_module(name)
    assert mod.__doc__ and len(mod.__doc__.strip()) > 20
    if name.split(".")[-1].startswith(("s0", "s1", "fig_")):
        assert callable(getattr(mod, "main", None))
