import sys
import tomllib
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import stingray
from stingray import EventList

from hendrics import io
from hendrics.base import hen_root

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def _scripts():
    """Read the command line scripts from pyproject.toml, as ``(name, target)`` pairs."""
    with PYPROJECT.open("rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    return sorted(scripts.items())


@pytest.mark.parametrize("name,target", _scripts(), ids=[name for name, _ in _scripts()])
def test_script_function_exists_and_is_callable(name, target):
    """Every command in pyproject.toml points to a function that exists and can be called."""
    module_name, function_name = target.split(":")
    function = getattr(import_module(module_name), function_name)
    assert callable(function), f"{name} does not point to a function"


def _run_script_as_shell_would(function, monkeypatch, command, args):
    """Run a command the way the installed script does, and return its exit code.

    The installed scripts run ``sys.exit(function())``. A value of ``None`` means
    exit code 0 for the shell, so that is what we return here.
    """
    monkeypatch.setattr(sys, "argv", [command, *args])
    with pytest.raises(SystemExit) as exc:
        sys.exit(function())
    return 0 if exc.value.code is None else exc.value.code


def test_zsearch_script_exits_with_zero(tmp_path, monkeypatch, capsys):
    """The HENzsearch script exits with 0 and prints its output file, not an error code."""
    from hendrics.scripts import zsearch

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 2000)), gti=[[0, 1000]], mjdref=55000)
    evfile = str(tmp_path / ("ev" + io.HEN_FILE_EXTENSION))
    io.save_events(events, evfile)

    code = _run_script_as_shell_would(
        zsearch, monkeypatch, "HENzsearch", [evfile, "-f", "1.2", "-F", "1.22", "-N", "2"]
    )
    assert code == 0
    assert "Output files:" in capsys.readouterr().out


def test_lags_script_exits_with_zero(tmp_path, monkeypatch, capsys):
    """The HENlags script exits with 0 and prints its output file, not an error code."""
    from hendrics.scripts import lags

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events1 = EventList(np.sort(rng.uniform(0, 1000, 1000)), gti=[[0, 1000]])
    events2 = EventList(np.sort(rng.uniform(0, 1000, 1000)), gti=[[0, 1000]])
    cross = stingray.AveragedCrossspectrum(
        events1, events2, segment_size=100, dt=0.1, norm="leahy", silent=True
    )
    cpdsfile = str(tmp_path / ("cpds" + io.HEN_FILE_EXTENSION))
    io.save_pds(cross, cpdsfile)

    code = _run_script_as_shell_would(lags, monkeypatch, "HENlags", [cpdsfile])
    assert code == 0
    assert hen_root(cpdsfile) + "_lags.qdp" in capsys.readouterr().out
