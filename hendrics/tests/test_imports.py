"""Check that all modules can be imported, and that the commands start without slow packages."""

import importlib
import pkgutil
import subprocess
import sys

import pytest

import hendrics

MODULES = [
    m.name
    for m in pkgutil.iter_modules(hendrics.__path__, "hendrics.")
    if m.name not in ("hendrics.conftest", "hendrics.tests")
]

IMPORT_MAIN_MODULES = """
import sys
from hendrics import base, efsearch, fold, fspec, io, lcurve, modeling, plot, quicklook
from hendrics import read_events, rebin

slow = ["astropy.modeling", "imageio", "matplotlib", "pandas", "pint", "scipy.interpolate",
        "scipy.optimize", "scipy.stats", "skimage", "stingray.modeling", "stingray.pulse"]
print([name for name in slow if name in sys.modules])
"""


def test_main_modules_do_not_import_slow_packages():
    """Each command is a new Python session: packages loaded at the start slow down all of them.

    The slow packages must be imported inside the functions that use them.
    """
    proc = subprocess.run(
        [sys.executable, "-c", IMPORT_MAIN_MODULES], capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip().splitlines()[-1] == "[]"


@pytest.mark.parametrize("module", MODULES)
def test_module_can_be_imported(module):
    """Every module can be imported with only the required dependencies installed."""
    importlib.import_module(module)
