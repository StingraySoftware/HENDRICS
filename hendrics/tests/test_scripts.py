import sys
from importlib.metadata import entry_points

import numpy as np
import pytest
import stingray
from stingray import EventList

from hendrics import io
from hendrics.base import hen_root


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


def test_single_output_file_is_printed_in_one_line(tmp_path, monkeypatch, capsys):
    """HENscramble returns one name, not a list: it must not be printed one letter per line."""
    from hendrics.scripts import scramble

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 1000)), gti=[[0, 1000]], mjdref=55000)
    evfile = "ev" + io.HEN_FILE_EXTENSION
    io.save_events(events, evfile)

    assert _run_script_as_shell_would(scramble, monkeypatch, "HENscramble", [evfile]) == 0
    printed = capsys.readouterr().out.splitlines()
    names = printed[printed.index("Output files:") + 1 :]
    assert len(names) == 1
    assert (tmp_path / names[0]).exists()


def test_all_commands_check_the_log_level(monkeypatch, capsys):
    """All commands accept --loglevel, and a wrong level gives a short error, not a traceback."""
    scripts = [
        script
        for script in entry_points(group="console_scripts")
        if script.value.startswith("hendrics.")
    ]
    assert len(scripts) > 0
    for script in scripts:
        code = _run_script_as_shell_would(
            script.load(), monkeypatch, script.name, ["--loglevel", "wrong"]
        )
        assert code == 2, script.name
        assert "argument --loglevel: invalid choice" in capsys.readouterr().err, script.name
