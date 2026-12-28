# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Test the history of the commands that is saved in the files."""

import importlib
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from stingray import AveragedPowerspectrum, EventList

from astropy import log
from hendrics import calibrate, create_gti, fspec, history, io, read_events, rebin, sum_fspec
from hendrics.history import HISTORY_KEY, get_history, remove_folders

ALL_FORMATS = [
    pytest.param(".h5", marks=pytest.mark.skipif(not io.HAS_H5PY, reason="needs h5py")),
    pytest.param(".nc", marks=pytest.mark.skipif(not io.HAS_NETCDF, reason="needs netCDF4")),
    ".p",
]
pytestmark = pytest.mark.filterwarnings("ignore")
needs_h5py = pytest.mark.skipif(not io.HAS_H5PY, reason="needs h5py")


def commands(fname):
    """Get only the commands from the history of a file."""
    return [line.split(" | ")[3] for line in get_history(io.get_file_type(str(fname))[1])]


def make_events(instr="fpma", seed=1):
    """Make a short event list, without a history."""
    times = np.sort(np.random.default_rng(seed).uniform(0, 64, 2000))
    pi = np.full(times.size, 100)
    return EventList(times, pi=pi, gti=[[0, 64]], mjdref=55000, instr=instr, mission="nustar")


def write_like_an_old_version(events, fname):
    """Write a file without history: this is how version 8.6 wrote event lists."""
    events.write(str(fname), fmt="hdf5")


@pytest.fixture(autouse=True)
def restore_log_level():
    """The commands change the level of the log messages, which other tests need."""
    level = log.level
    yield
    log.setLevel(level)


@pytest.fixture
def event_files(tmp_path):
    """Two event files, made by two commands with different names, and with their dates."""
    files = []
    for i, instr in enumerate(["fpma", "fpmb"]):
        events = make_events(instr, seed=i)
        line = (
            f"2020-01-0{i + 1} 00:00:00 UTC | HENDRICS 8.6 | Stingray 2.2 | HENreadevents {i}.evt"
        )
        setattr(events, HISTORY_KEY, line + "\n")
        files.append(str(tmp_path / f"{instr}_ev.h5"))
        write_like_an_old_version(events, files[-1])
    return files


@needs_h5py
def test_history_of_a_chain(event_files, tmp_path, capsys):
    """Event list, spectrum, rebinned spectrum: each step adds a line, and HENreadfile shows it."""
    fspec.main([event_files[0], "-b", "0.5", "-f", "16"])
    rebin.main([str(tmp_path / "fpma_0d5_16_leahy_pds.h5"), "-r", "2"])

    final = tmp_path / "fpma_0d5_16_leahy_pds_rebin2.h5"
    expected = [
        "HENreadevents 0.evt",
        "HENfspec fpma_ev.h5 -b 0.5 -f 16",
        "HENrebin fpma_0d5_16_leahy_pds.h5 -r 2",
    ]
    assert commands(final) == expected

    last_line = get_history(io.load_pds(str(final)))[-1]
    assert re.match(
        r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC \| HENDRICS \S+ \| Stingray \S+ \|", last_line
    )

    capsys.readouterr()
    io.main([str(final)])
    output = capsys.readouterr().out
    assert HISTORY_KEY not in output
    positions = [output.index(text) for text in ["History:", *expected]]
    assert positions == sorted(positions)


@needs_h5py
def test_history_with_two_inputs(event_files, tmp_path):
    """Joined files, cross spectra and sums have the steps of all inputs, only once.

    The spectra of the single files, made by the same command, only have their own.
    """
    joint = tmp_path / "joint.h5"
    read_events.main_join([*event_files[::-1], "-o", str(joint)])
    steps = ["HENreadevents 0.evt", "HENreadevents 1.evt"]
    assert commands(joint) == [*steps, "HENjoinevents fpmb_ev.h5 fpma_ev.h5 -o joint.h5"]

    fspec.main([*event_files, "-b", "0.5", "-f", "16"])
    this_step = "HENfspec fpma_ev.h5 fpmb_ev.h5 -b 0.5 -f 16"
    assert commands(tmp_path / "fpma_0d5_16_leahy_pds.h5") == [steps[0], this_step]
    assert commands(tmp_path / "fpmb_0d5_16_leahy_pds.h5") == [steps[1], this_step]
    (cross_file,) = tmp_path.glob("*cpds.h5")
    assert commands(cross_file) == [*steps, this_step]

    total = tmp_path / "total.h5"
    sum_fspec.main(
        [str(tmp_path / f"fpm{i}_0d5_16_leahy_pds.h5") for i in "ab"] + ["-o", str(total)]
    )
    assert commands(total) == [
        *steps,
        this_step,
        "HENsumfspec fpma_0d5_16_leahy_pds.h5 fpmb_0d5_16_leahy_pds.h5 -o total.h5",
    ]


@needs_h5py
def test_history_in_a_loop(event_files, tmp_path):
    """A command that treats many files, one by one, does not mix their histories."""
    io.main_filter_events([*event_files, "--emin", "10", "--emax", "200"])
    for i, instr in enumerate(["fpma", "fpmb"]):
        steps = commands(tmp_path / f"{instr}_10-200keV.h5")
        assert len(steps) == 2
        assert steps[0] == f"HENreadevents {i}.evt"


@needs_h5py
def test_history_includes_the_gti_file(event_files, tmp_path):
    """The file with the good times is also an input, for all the files that use it."""
    create_gti.main([event_files[0], "-f", "time/2 > 3", "-c"])
    create_gti.main([*event_files, "-a", str(tmp_path / "fpma_gti.h5")])
    filtered = commands(tmp_path / "fpmb_ev_gtifilt.h5")
    assert filtered == [
        "HENreadevents 0.evt",
        "HENreadevents 1.evt",
        "HENcreategti fpma_ev.h5 -f 'time/2 > 3' -c",
        "HENcreategti fpma_ev.h5 fpmb_ev.h5 -a fpma_gti.h5",
    ]


@needs_h5py
def test_history_with_parallel_processes(event_files, tmp_path):
    """The processes started with ``--nproc`` also know the command, and their own inputs."""
    rmf = str(Path(__file__).parent / "data" / "test.rmf")
    calibrate.main([*event_files, "--nproc", "2", "-r", rmf])
    for i, instr in enumerate(["fpma", "fpmb"]):
        assert commands(tmp_path / f"{instr}_ev_calib.h5") == [
            f"HENreadevents {i}.evt",
            "HENcalibrate fpma_ev.h5 fpmb_ev.h5 --nproc 2 -r test.rmf",
        ]


@needs_h5py
def test_file_without_history(tmp_path, capsys):
    """Files from older versions are read as before, and their history starts from now."""
    old = tmp_path / "old_ev.h5"
    write_like_an_old_version(make_events(), old)
    io.main([str(old)])
    assert "History: not available" in capsys.readouterr().out

    fspec.main([str(old), "-b", "0.5", "-f", "16"])
    assert commands(tmp_path / "old_0d5_16_leahy_pds.h5") == ["HENfspec old_ev.h5 -b 0.5 -f 16"]


@pytest.mark.parametrize("ext", ALL_FORMATS)
def test_call_from_python(ext, tmp_path, monkeypatch):
    """Without a command, the history does not contain the program that is running.

    The history of the input is kept, and the object that is saved does not change.
    """
    monkeypatch.setattr(sys, "argv", ["jupyter", "secret.json"])
    first, second = str(tmp_path / f"first{ext}"), str(tmp_path / f"second{ext}")
    events = make_events()
    io.save_events(events, first)
    assert not hasattr(events, HISTORY_KEY)
    assert commands(first) == [history.FROM_PYTHON]

    loaded = io.load_events(first)
    loaded.hen_history = loaded.hen_history.replace("20", "19", 1)
    io.save_events(loaded, second)
    assert commands(second) == [history.FROM_PYTHON] * 2

    spectrum = AveragedPowerspectrum(loaded, segment_size=16, dt=0.5, norm="leahy")
    io.save_pds(spectrum, str(tmp_path / f"pds{ext}"))
    assert commands(tmp_path / f"pds{ext}") == [history.FROM_PYTHON]

    if ext == ".h5":  # HENDRICS cannot read back a search in the old formats
        periodogram = io.EFPeriodogram(np.arange(3.0), np.arange(3.0), segment_size=16)
        io.save_folding(periodogram, str(tmp_path / f"folding{ext}"))
        assert commands(tmp_path / f"folding{ext}") == [history.FROM_PYTHON]

    io.save_lcurve(loaded.to_lc(1), str(tmp_path / f"lc{ext}"))
    assert commands(tmp_path / f"lc{ext}") == [history.FROM_PYTHON]


@needs_h5py
def test_function_called_from_python_keeps_the_inputs(event_files, tmp_path):
    """The functions behind the commands keep the history of their input files."""
    outfile = fspec.calc_pds(event_files[0], 16, bintime=0.5)
    assert commands(outfile) == ["HENreadevents 0.evt", history.FROM_PYTHON]


@needs_h5py
def test_command_is_forgotten(event_files, tmp_path):
    """The command does not remain in memory at the end, also if it stops with an error."""
    with pytest.raises(SystemExit):
        fspec.main(["--this-option-does-not-exist"])
    with pytest.raises(TypeError, match="not recognized"):
        io.main_filter_events([str(tmp_path / "missing.h5")])
    io.save_events(make_events(), str(tmp_path / "new.h5"))
    assert commands(tmp_path / "new.h5") == [history.FROM_PYTHON]


@needs_h5py
def test_no_private_data(event_files, tmp_path, monkeypatch):
    """The names of folders, also inside options, and of the user are not in the file."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    outfile = tmp_path / "joint.h5"
    read_events.main_join([*event_files, f"--output={outfile}"])
    text = getattr(io.load_events(str(outfile)), HISTORY_KEY)
    assert "--output=joint.h5" in text
    assert "/" not in text
    assert "\\" not in text
    assert tmp_path.name not in text


def test_remove_folders(tmp_path, monkeypatch):
    """Only the name of a file remains; formulas, numbers and simple options do not change."""
    monkeypatch.setenv("HOME", "/home/marie")
    monkeypatch.setenv("USERPROFILE", "/home/marie")
    folder = tmp_path / "private (old)"
    folder.mkdir()
    for path in ["/home/marie/a b.evt", "../marie/a b.evt", "~/a b.evt", r"C:\marie\a b.evt"]:
        assert remove_folders(path) == "a b.evt"
        for option in ["--out=", "-o", "-o="]:
            assert remove_folders(option + path) == option + "a b.evt"
    assert remove_folders(str(folder / "new.h5")) == "new.h5"
    for path in ["/home/marie", "/home/marie/", "-d/home/marie", f"{tmp_path}", f"{folder}/"]:
        assert remove_folders(path) in ["FOLDER", "-dFOLDER"]
    for argument in ["-0.5", "--norm", "leahy", "(counts/2 > 3) & (time/3 < 4)", "a.evt"]:
        assert remove_folders(argument) == argument


def test_all_commands_that_save_files_are_registered():
    """The main function of each command that saves HENDRICS files has its decorator.

    If this test fails for a new command, add ``@history.command("HENname")``.
    """
    tomllib = pytest.importorskip("tomllib")
    pyproject = Path(history.__file__).parent.parent / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("Only for the source code")
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]
    # These save FITS files and tables, not HENDRICS files
    exceptions = {"HENaccelsearch", "HENz2vspf", "HENfake", "HENfold"}
    save = r"\bsave_(data|events|timeseries|lcurve|folding|pds|model)\("
    for name, script in scripts.items():
        module, function = script.split(":")
        if module == "hendrics.scripts":
            # These functions only call the main function of the command, in another module
            script = getattr(importlib.import_module(module), function)
            target = inspect.getclosurevars(script).nonlocals
            module, function = target["module_name"], target["function_name"]
        module = importlib.import_module(module)
        if name in exceptions or not re.search(save, inspect.getsource(module)):
            continue
        source = inspect.getsource(getattr(module, function))
        assert f'@history.command("{name}")' in source, name
