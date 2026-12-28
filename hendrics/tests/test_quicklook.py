"""Test HENquicklook, that runs many commands and writes a page with the results."""

import html
import os
import re
import shlex
import shutil
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import yaml
from stingray.events import EventList
from stingray.lightcurve import Lightcurve

from astropy import log
from astropy.io import fits
from astropy.table import Table
from hendrics.history import get_history
from hendrics.io import get_file_type, save_events, save_lcurve
from hendrics.quicklook import (
    CHECKS,
    COMMANDS,
    DEFAULTS,
    HELP,
    MISSION_DEFAULTS,
    _choose_colors,
    _link,
    _rms_rows,
    _Steps,
    choose_settings,
    describe_observation,
    main,
    read_settings,
    settings_to_text,
)

DATA = Path(__file__).parent / "data"


def simulate(fname, detector="FPMA", length=640, mission="nustar", energy=True, **header):
    """Save an event list with constant count rate."""
    rng = np.random.default_rng(len(str(fname)) + len(detector))
    n = 40 * length
    events = EventList(
        np.sort(rng.uniform(0, length, n)) + 1e8,
        energy=rng.uniform(3, 79, n) if energy else None,
        gti=[[1e8, 1e8 + length]],
        mission=mission,
        instr=detector,
        mjdref=55197,
    )
    if header:
        events.header = fits.Header(header).tostring()
    save_events(events, str(fname))
    return str(fname)


def list_files(folder):
    """List all files in a folder and in the folders inside it."""
    return sorted(str(f.relative_to(folder)) for f in Path(folder).rglob("*") if f.is_file())


def read_page(outdir):
    """Read the page, without the images (their text could contain any short word)."""
    (page,) = Path(outdir).glob("*_quicklook.html")
    text = page.read_text(encoding="utf-8")
    return re.sub(r"data:image/png;base64,[\w+/=]+", "IMAGE", text)


def write_settings(folder, **settings):
    """Write a file with some settings."""
    fname = Path(folder) / "settings.yaml"
    fname.write_text(yaml.safe_dump(settings))
    return str(fname)


@pytest.fixture(scope="module")
def nustar(tmp_path_factory):
    """Analyze two real FITS files, twice. All the names contain spaces."""
    base = tmp_path_factory.mktemp("quicklook")
    folder = base / "secret folder"
    folder.mkdir()
    files = [folder / f"my {name}.evt" for name in ("testA", "testB")]
    for f in files:
        shutil.copyfile(DATA / f"monol_{f.name[3:]}", f)
    before = {f: (f.read_bytes(), f.stat().st_mtime_ns) for f in files}

    outdir = base / "secret output"
    config = write_settings(base, dynamical_spectrum=True)
    args = [*map(str, files), "-o", str(outdir), "-c", config]
    status = [main(args)]
    first = list_files(outdir)
    status.append(main(args))
    return dict(
        folder=folder, files=files, before=before, outdir=outdir, first=first, status=status
    )


def test_commands_in_the_page_give_the_same_files(nustar, tmp_path, monkeypatch):
    """The commands in the page, run in a folder with only the event files, make the same files."""
    for f in nustar["files"]:
        shutil.copy(f, tmp_path)
    monkeypatch.chdir(tmp_path)
    commands = re.search(r'<pre id="commands">(.*?)</pre>', read_page(nustar["outdir"]), re.DOTALL)
    for line in html.unescape(commands[1]).splitlines():
        command, *args = shlex.split(line)
        module, function = COMMANDS[command].split(":")
        assert not getattr(import_module(f"hendrics.{module}"), function)(args)

    inputs = [f.name for f in nustar["files"]]
    files = [f for f in list_files(tmp_path) if f not in inputs]
    assert files == [f for f in nustar["first"] if f != "my test_quicklook.html"]
    assert len(files) > 20
    for f in files:
        if f.endswith((".png", ".ecsv")):
            assert (tmp_path / f).read_bytes() == (nustar["outdir"] / f).read_bytes()
        elif "__pds" not in f:
            _, one = get_file_type(str(tmp_path / f))
            _, two = get_file_type(str(nustar["outdir"] / f))
            for attr in ("time", "counts", "energy", "freq", "power", "gti"):
                if getattr(one, attr, None) is not None:
                    np.testing.assert_array_equal(getattr(one, attr), getattr(two, attr))


def test_two_runs_and_untouched_inputs(nustar):
    """The second run gives the same files, and the folder of the event files does not change."""
    assert nustar["status"] == [None, None]
    assert list_files(nustar["outdir"]) == nustar["first"]
    # No links to the input files, and no temporary folders
    assert not [f for f in nustar["outdir"].iterdir() if f.is_symlink() or f.name[:4] == "tmp_"]
    assert list_files(nustar["folder"]) == sorted(f.name for f in nustar["files"])
    for f, before in nustar["before"].items():
        assert (f.read_bytes(), f.stat().st_mtime_ns) == before


def test_page_is_private_and_has_no_links(nustar):
    """The page has no names of folders, and does not need other files or the network."""
    page = read_page(nustar["outdir"])
    for word in ("secret", nustar["folder"].parent.name, str(Path.home()), "tmp_", "http"):
        assert word not in page
    assert not re.search(r"<script|<link|@import|url\(|href=", page)
    images = re.findall(r"<img[^>]*>", page)
    # Two light curves, two hardness ratios, four spectra, and a dynamical spectrum
    assert len(images) == 9
    assert all(re.match(r'<img alt="[^"]{10,}" src="IMAGE">', image) for image in images)
    assert page.count("<figcaption>") == 9


def test_history_has_the_single_steps(nustar):
    """In the history of the files there are the single commands, and not HENquicklook."""
    _, spectrum = get_file_type(str(nustar["outdir"] / "my test_fad_cpds_rebin0.03.h5"))
    commands = [line.split(" | ")[-1].split()[0] for line in get_history(spectrum)]
    assert commands == ["HENreadevents", "HENfspec", "HENrebin"]


def test_numbers_in_the_page(tmp_path):
    """The photons and the count rate in the page are those of the simulated event list."""
    outdir = tmp_path / "out"
    assert main([simulate(tmp_path / "a_ev.h5"), "-o", str(outdir)]) is None
    page = read_page(outdir)
    for number in ("25600", "640.0", "40", "2013-03-03 09:46"):
        assert f"<td>{number}" in page


def test_text_is_escaped(tmp_path):
    """The name of the source in the event file cannot add tags to the page."""
    fname = simulate(tmp_path / "a_ev.h5", OBJECT="<b>X&Y</b>")
    assert main([fname, "-o", str(tmp_path / "out")]) is None
    page = read_page(tmp_path / "out")
    assert "&lt;b&gt;X&amp;Y&lt;/b&gt;" in page
    assert "<b>X" not in page


@pytest.mark.parametrize("mission", ["nustar", "nicer", "unknown"])
def test_written_settings_are_the_defaults(tmp_path, mission):
    """The file from --write-config has the default settings, and is never overwritten."""
    files = [simulate(tmp_path / f"{d}_ev.h5", d, 5120, mission) for d in "ab"]
    config = tmp_path / "new.yaml"
    assert main([*files, "--write-config", str(config)]) is None
    assert read_settings(config) == {**DEFAULTS, **MISSION_DEFAULTS.get(mission, {})}
    assert not list(tmp_path.glob("*quicklook"))
    text = config.read_text()
    with pytest.raises(SystemExit):
        main([*files, "--write-config", str(config)])
    assert config.read_text() == text


def test_all_settings_are_documented_and_valid():
    """Each setting has a comment and a check, and the default values pass the check."""
    assert list(DEFAULTS) == list(HELP) == list(CHECKS)
    for changes in [{}, *MISSION_DEFAULTS.values()]:
        settings = {**DEFAULTS, **changes}
        assert all(CHECKS[name][0](value) for name, value in settings.items())
        assert yaml.safe_load(settings_to_text(settings)) == settings


@pytest.mark.parametrize(
    "text,message",
    [
        ("segment_lenght: 128", "Unknown setting: segment_lenght"),
        ("segment_length: long", "segment_length: 'long' is not valid"),
        ("sampling_time: -1", "sampling_time: -1 is not valid"),
        ("rebin: true", "rebin: True is not valid"),
        ("energy_band: [30, 3]", "energy_band: .* is not valid"),
        ("energy_band: [-1, 3]", "energy_band: .* is not valid"),
        ("hardness_bands: [[3, 10]]", "hardness_bands: .* is not valid"),
        ("frequency_bands: [1, 10]", "frequency_bands: .* is not valid"),
        # A frequency band must start above 0
        ("frequency_bands: [[0, 10]]", "frequency_bands: .* is not valid"),
        ("normalization: [leahy]", "normalization: .* is not valid"),
        ("deadtime_correction: yes", "deadtime_correction: True is not valid"),
        ("just some words", "one setting per line"),
        ("a: [", "Cannot read the settings"),
    ],
)
def test_wrong_settings(tmp_path, capsys, text, message):
    """Wrong settings stop the program at the start, with a clear message."""
    config = tmp_path / "settings.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit) as error:
        main([simulate(tmp_path / "a_ev.h5"), "-c", str(config), "-o", str(tmp_path / "out")])
    assert error.value.code == 2
    assert re.search(message, capsys.readouterr().err)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "settings,message",
    [
        (dict(deadtime_correction="fad"), "two different detectors"),
        (dict(segment_length=1000), "shorter than the segments"),
        (dict(lightcurve_bin=1000), "no good time interval is longer"),
        (dict(frequency_bands=[[1, 1000]]), "the spectra go from"),
        (dict(deadtime_correction="model", deadtime=None), "also needs the setting deadtime"),
        (dict(segment_length=0.005), "at least two times sampling_time"),
    ],
)
def test_settings_of_the_user_are_never_changed(tmp_path, capsys, settings, message):
    """If the data do not allow a setting written by the user, stop instead of changing it."""
    config = write_settings(tmp_path, **settings)
    with pytest.raises(SystemExit) as error:
        main([simulate(tmp_path / "a_ev.h5"), "-c", config, "-o", str(tmp_path / "out")])
    assert error.value.code == 2
    assert message in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "out").exists()


def test_defaults_adapt_to_the_data(tmp_path):
    """If a default setting cannot be used with the data, there is another one and a note."""

    def choose(*files, **user_settings):
        return choose_settings([describe_observation(f) for f in files], user_settings)

    a, b = (simulate(tmp_path / f"{d}_ev.h5", d) for d in "ab")
    # Two detectors: 30 segments of 16 s are possible, 30 of 32 s are not
    settings, notes = choose(a, b)
    assert (settings["deadtime_correction"], settings["segment_length"]) == ("fad", 16)
    assert any("at least 30 segments" in note for note in notes)
    # The user wants longer segments, so there are not enough for FAD
    settings, notes = choose(a, b, segment_length=128)
    assert (settings["deadtime_correction"], settings["segment_length"]) == ("model", 128)
    # The user wants segments that are too short for FAD
    settings, notes = choose(a, b, segment_length=8)
    assert (settings["deadtime_correction"], settings["segment_length"]) == ("model", 8)
    assert any("segments of at least" in note for note in notes)
    # One detector
    settings, notes = choose(a)
    assert (settings["deadtime_correction"], settings["segment_length"]) == ("model", 128)
    assert any("two files" in note for note in notes)
    # Short observation
    settings, _ = choose(simulate(tmp_path / "s_ev.h5", length=50))
    assert (settings["segment_length"], settings["lightcurve_bin"]) == (32, 50)
    assert settings["frequency_bands"][0] == [0.5 / 32, 1]
    # A detector that is only read every 0.07 s
    settings, _ = choose(simulate(tmp_path / "x_ev.h5", "EPN", mission="xmm", TIMEDEL=0.07))
    assert settings["sampling_time"] == 0.07
    assert settings["frequency_bands"] == [[0.01, 1], [1, 0.5 / 0.07]]


def test_detectors_at_different_times(tmp_path):
    """If the two detectors never observe together, there are only their power spectra."""
    observations = [
        describe_observation(simulate(tmp_path / f"{det}_ev.h5", det)) for det in ("FPMA", "FPMB")
    ]
    observations[1]["mjdref"] += 1
    settings, notes = choose_settings(observations)
    assert settings["segment_length"] == DEFAULTS["segment_length"]
    assert settings["deadtime_correction"] == "model"
    assert any("at the same time" in note for note in notes)
    with pytest.raises(ValueError, match="at the same time"):
        choose_settings(observations, {"deadtime_correction": "fad"})


def test_no_energies(tmp_path):
    """Without energies there is no hardness ratio. The page says it, and nothing fails."""
    fname = simulate(tmp_path / "a_ev.h5", energy=False)
    assert main([fname, "-o", str(tmp_path / "out")]) is None
    page = read_page(tmp_path / "out")
    assert "The hardness ratio was not calculated" in page
    assert "HENcolors" not in page
    config = write_settings(tmp_path, hardness_bands=[[3, 10], [10, 30]])
    with pytest.raises(SystemExit):
        main([fname, "-o", str(tmp_path / "out"), "-c", config])


def test_energy_bands_can_start_at_zero(tmp_path):
    """Energy bands starting at 0 keV are accepted, and all the commands run with them."""
    fname = simulate(tmp_path / "a_ev.h5")
    config = write_settings(
        tmp_path,
        energy_band=[0, 10],
        hardness_bands=[[0, 10], [10, 79]],
        dynamical_spectrum=True,
    )
    assert read_settings(config)["energy_band"] == [0, 10]
    assert main([fname, "-o", str(tmp_path / "out"), "-c", config]) is None
    page = read_page(tmp_path / "out")
    assert "Light curve of a (0–10 keV)" in page
    assert "Some steps failed" not in page
    assert "The hardness ratio was not calculated" not in page


@pytest.mark.parametrize("mission", ["nustar", "", "new"])
def test_default_hardness_ratio(tmp_path, mission):
    """For any mission, also unknown, use the whole band and divide it at the median energy."""
    fname = simulate(tmp_path / "a_ev.h5", mission=mission)
    assert main([fname, "-o", str(tmp_path / "out")]) is None
    page = read_page(tmp_path / "out")
    assert "Light curve of a (all energies)" in page
    bands = re.search(r"photons at (.+?)–(.+?) keV, divided by photons at (.+?)–(.+?) keV", page)
    middle, highest, lowest, same_middle = map(float, bands.groups())
    assert (lowest, highest) == (3, 79)
    assert middle == same_middle == pytest.approx(41, abs=1)
    assert "Some steps failed" not in page


def test_hardness_ratio_with_pi_channels(tmp_path):
    """If the energies are not known, as in unknown missions, use the median PI channel."""
    pi = np.random.default_rng(1).integers(30, 1000, 20000)
    time = np.linspace(1e8, 1e8 + 640, pi.size)
    events = EventList(time, pi=pi, gti=[[1e8, 1e8 + 640]], mission="new", mjdref=55197)
    fname = str(tmp_path / "a_ev.h5")
    save_events(events, fname)
    assert main([fname, "-o", str(tmp_path / "out")]) is None
    page = read_page(tmp_path / "out")
    assert re.search(
        r"photons at PI channels 5\d\d–1000, divided by photons at PI .* 30–5\d\d", page
    )
    assert "The hardness ratio uses the PI channels" in page
    assert "Some steps failed" not in page


def test_median_depends_on_mission_and_energy_band(tmp_path):
    """Each mission has its own median, of the photons in the energy band."""
    files = [simulate(tmp_path / f"{m}_ev.h5", mission=m) for m in ("nustar", "nicer")]
    _, nicer = get_file_type(files[1])
    nicer.energy = nicer.energy / 10
    save_events(nicer, files[1])
    observations = [describe_observation(f) for f in files]
    settings, _ = choose_settings(observations)
    (_, one, _), (_, two, _) = _choose_colors(files, observations, settings)
    assert (one[0], one[3], two[0], two[3]) == (3, 79, 0, 8)
    assert one[1] == pytest.approx(41, abs=1)
    assert two[1] == pytest.approx(4.1, abs=0.1)
    settings, _ = choose_settings(observations[:1], {"energy_band": [10, 20]})
    ((_, limits, _),) = _choose_colors(files[:1], observations[:1], settings)
    assert (limits[0], limits[3]) == (10, 20)
    assert limits[1] == pytest.approx(15, abs=0.5)


@pytest.mark.parametrize(
    "energy,message",
    [
        (np.linspace(3, 30, 30), "not enough photons. There are 15 at 3-16.5 keV and 15 at"),
        (np.full(30, 5.0), "it was not possible to divide the photons in two energy bands"),
    ],
)
def test_faint_source(tmp_path, energy, message):
    """If the photons are not enough for the hardness ratio, the page says it. Nothing fails."""
    time = np.sort(np.random.default_rng(1).uniform(0, 640, energy.size)) + 1e8
    events = EventList(time, energy=energy, gti=[[1e8, 1e8 + 640]], mission="nustar", mjdref=55197)
    fname = str(tmp_path / "a_ev.h5")
    save_events(events, fname)
    assert main([fname, "-o", str(tmp_path / "out")]) is None
    page = read_page(tmp_path / "out")
    assert message in page
    assert "<h2>Hardness ratio</h2>" not in page


def test_failed_step(tmp_path):
    """If a step fails, the page says why, the other steps continue, and the exit code is 1."""
    config = write_settings(tmp_path, energy_band=[100, 200])  # No photons here
    fname = simulate(tmp_path / "a_ev.h5")
    folder = Path.cwd()
    assert main([fname, "-c", config, "-o", str(tmp_path / "out")]) == 1
    assert Path.cwd() == folder
    page = read_page(tmp_path / "out")
    assert "<b>HENfspec</b>: " in page
    assert "<h2>Light curve</h2>" in page
    assert "<h2>Frequency spectra</h2>" not in page


def test_file_that_cannot_be_read(tmp_path):
    """If one of the event files is corrupt, the analysis continues with the other."""
    (tmp_path / "in").mkdir()
    files = [tmp_path / "in" / "a.evt", tmp_path / "in" / "b.evt"]
    shutil.copyfile(DATA / "monol_testA.evt", files[0])
    files[1].write_text("This is not a FITS file")
    outdir = tmp_path / "out"
    assert main([*map(str, files), "-o", str(outdir)]) == 1
    page = read_page(outdir)
    assert "<b>HENreadevents</b>: Unknown error: b.evt" in page
    assert "Power spectrum of FPMA" in page

    # The default settings depend on the content of the files, so here we have to stop
    with pytest.raises(SystemExit) as error:
        main([str(files[1]), "--write-config", str(tmp_path / "new.yaml")])
    assert error.value.code == 2

    # Now there is nothing to analyze
    assert main([str(files[1]), "-o", str(tmp_path / "out2")]) == 1
    assert "Some steps failed" in read_page(tmp_path / "out2")


def test_wrong_files(tmp_path, capsys, monkeypatch):
    """Refuse the files that could be overwritten, or that are not event lists."""
    monkeypatch.chdir(tmp_path)
    ready = simulate("a_ev.h5")
    Path("other").mkdir()
    save_lcurve(Lightcurve([1, 2, 3], [4, 5, 6], dt=1), "lc_ev.h5")
    _, events = get_file_type(ready)
    save_events(events.filter_energy_range([100, 200]), "empty_ev.h5")
    for files, outdir, message in [
        (["missing.evt"], "out", "does not exist"),
        ([ready], ".", "contains the event files"),
        ([ready, shutil.copy(ready, "other")], "out", "different names"),
        ([ready, shutil.copy(DATA / "monol_testA.evt", "a.evt")], "out", "only files made by"),
        ([shutil.copy(ready, "a_lc.h5")], "out", "end with _ev.h5"),
        ([ready], ready, "is not a folder"),
        (["lc_ev.h5"], "out", "is not a list of events"),
        (["empty_ev.h5"], "out", "has no photons"),
    ]:
        with pytest.raises(SystemExit):
            main([*files, "-o", outdir])
        assert message in " ".join(capsys.readouterr().err.split())
    assert not Path("out").exists()
    # The default folder is in the current one
    os.chdir("other")
    main([str(tmp_path / ready), "--write-config", "a.yaml"])
    assert list_files(".") == ["a.yaml", "a_ev.h5"]


def test_same_detector_and_other_units(tmp_path):
    """Two files of one detector have no cross spectrum. The captions explain the chosen units."""
    files = [simulate(tmp_path / f"{name}_ev.h5") for name in "ab"]
    config = write_settings(tmp_path, normalization="frac", segment_length=16)
    level = log.level
    try:
        assert main([*files, "-c", config, "-o", str(tmp_path / "out"), "--debug"]) is None
    finally:
        log.setLevel(level)
    page = read_page(tmp_path / "out")
    assert "No cross spectrum" in page
    assert "Cross spectrum of" not in page
    assert page.count("power above the noise, multiplied by the frequency") == 2
    assert page.count("Ignore the dashed line") == 2
    assert "--loglevel DEBUG" in page


def test_empty_settings_file(tmp_path):
    """A file that only contains comments changes nothing."""
    config = tmp_path / "settings.yaml"
    config.write_text("# segment_length: 128")
    assert read_settings(config) == {}


@pytest.mark.parametrize(
    "command,arguments,message",
    [
        # Exception, exit code, and message instead of the exit code
        ("HENcolors", ["a_ev.h5", "-e", "3", "10", "10", "30"], "ValueError: Energy information"),
        ("HENcolors", ["a_ev.h5", "-e", "3"], "Exit code 2"),
        ("HENrms", ["a_ev.h5", "-f", "1", "10"], "HENrms: "),
    ],
)
def test_all_kinds_of_errors(tmp_path, monkeypatch, command, arguments, message):
    """The commands can stop in different ways: we always know that they failed, and why."""
    monkeypatch.chdir(tmp_path)
    simulate("a_ev.h5", energy=False)
    steps = _Steps()
    assert steps.run(command, arguments, ".h5", n_files=0) == []
    ((name, reason),) = steps.failures
    assert name == command
    assert message in reason


def test_rms_that_cannot_be_measured(tmp_path):
    """If not even the upper limit is a number, the table of the page says why."""
    table = Table({"file": ["a_pds.h5"], "fmin": [1.0], "fmax": [10.0], "rms": [np.nan]})
    table["rms_err"] = table["rms_upper_limit"] = np.nan
    table["significance"], table["detected"] = -8.0, False
    table.write(tmp_path / "rms.ecsv")
    ((_, _, result, _),) = _rms_rows(tmp_path / "rms.ecsv", [])
    assert "lower than the noise" in result


def test_disk_without_links(tmp_path, monkeypatch):
    """Some disks, e.g. many USB ones, cannot contain links: the files are copied."""

    def no_links(*args):
        raise OSError("Operation not supported")

    monkeypatch.setattr(Path, "symlink_to", no_links)
    monkeypatch.chdir(tmp_path)
    Path("a.txt").write_text("photons")
    _link("a.txt", "b.txt")
    assert Path("b.txt").read_text() == "photons"
