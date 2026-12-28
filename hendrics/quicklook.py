# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""A first look at an observation: run the usual commands, and write a page with the results.

There are no new calculations here. ``HENquicklook`` calls the main functions of the other
commands, each with a list of arguments, and the page shows these same lists: whoever runs the
commands by hand gets the same files.

All the commands run in a temporary folder that contains only links to the input files. So, they
never write anything beside the input files, and there are no folders in their arguments. At the
end, the results are moved to the output folder.
"""

import base64
import contextlib
import html
import math
import re
import shlex
import shutil
import tempfile
import traceback
import warnings
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import yaml
from stingray.gti import cross_gtis, time_intervals_from_gtis

from astropy import log

from .base import common_name, hen_root
from .colors import DEFAULT_MIN_COUNTS, split_at_median
from .fspec import FAD_MIN_SEGMENT_LENGTH, FAD_MIN_SEGMENTS
from .history import remove_folders
from .io import HEN_FILE_EXTENSION, get_file_type, load_events

# The commands that we use, and their main functions
COMMANDS = {
    "HENreadevents": "read_events:main",
    "HENlcurve": "lcurve:main",
    "HENcolors": "colors:main",
    "HENfspec": "fspec:main",
    "HENrebin": "rebin:main",
    "HENrms": "rms:main",
    "HENdynspec": "dynspec:main",
    "HENplot": "plot:main",
}
# What we need for the cross spectrum and for FAD
PAIR = "two files, from two different detectors that observed at the same time"
# What is in the page: images, except for "spectra" and "rms" that are used for the tables
RESULTS = ("lightcurves", "colors", "spectra", "rms", "plots", "dynspec")
# The names of the event files made by HENreadevents and HENcalibrate
EVENT_FILE_ENDINGS = tuple(f"{end}{HEN_FILE_EXTENSION}" for end in ("_ev", "_ev_calib"))

DEFAULTS = {
    "energy_band": None,
    "hardness_bands": "median",
    "lightcurve_bin": 100.0,
    "sampling_time": 1 / 256,
    "segment_length": 128.0,
    "rebin": 0.03,
    "frequency_bands": [[0.01, 1.0], [1.0, 10.0], [10.0, 100.0]],
    "normalization": "leahy",
    "deadtime_correction": "none",
    "deadtime": None,
    "dynamical_spectrum": False,
}
# What is different for each mission (the names are those written in the event files). There are no
# energies here: by default we use all the photons of the file, and this works for any mission
MISSION_DEFAULTS = {"nustar": {"deadtime_correction": "fad", "deadtime": 0.0025}}
# The comments in the settings file
HELP = {
    "energy_band": "Energies of the photons to use, in keV: [E1, E2]. null: all of them",
    "hardness_bands": (
        "The hardness ratio is the number of photons in the second band, divided by the number\n"
        "in the first. Energies in keV: [[E1, E2], [E3, E4]]. median: divide the whole band\n"
        "in two, at the median energy of the photons. null: do not calculate it"
    ),
    "lightcurve_bin": "Length of each point of the light curve and of the hardness ratio, in s",
    "sampling_time": (
        "For the frequency spectra, count the photons in time bins of this length, in s.\n"
        "The highest frequency is 1 / (2 x this number)"
    ),
    "segment_length": (
        "Cut the observation in segments of this length, in s, and average their spectra.\n"
        "The lowest frequency is 1 / this number"
    ),
    "rebin": (
        "Average nearby frequencies. An integer is how many of them to join. With 0.03, each\n"
        "frequency bin is 1.03 times wider than the previous one"
    ),
    "frequency_bands": (
        "Measure the strength of the variability (r.m.s. amplitude) between these frequencies, in Hz"
    ),
    "normalization": (
        "Units of the spectra: leahy (the noise of the photons is 2), frac (square of the\n"
        "fractional r.m.s. per Hz), abs (the same, not divided by the count rate), none"
    ),
    "deadtime_correction": (
        "Dead time is the short time after each photon when the detector is blind. Correction:\n"
        "none, fad (compares two identical detectors) or model (calculated from deadtime)"
    ),
    "deadtime": "Dead time in s, only used by the correction called model. null: unknown",
    "dynamical_spectrum": "Also plot how the spectrum changes with time: true or false",
}


class QuicklookError(ValueError):
    """The files or the settings cannot be used.

    The message is for the user, who has to change something.
    """


# ----- Settings


def _is_number(value):
    """Tell if a value is a positive number."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and 0 < value < math.inf


def _is_band(value):
    """Tell if a value is a pair of positive numbers, the second larger than the first."""
    is_pair = isinstance(value, list) and len(value) == 2 and all(map(_is_number, value))
    return is_pair and value[0] < value[1]


def _is_list_of_bands(value):
    return isinstance(value, list) and len(value) > 0 and all(map(_is_band, value))


def _is_energy(value):
    """Tell if a value is a number that is 0 or larger, as an energy can be."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and 0 <= value < math.inf


def _is_energy_band(value):
    """Tell if a value is an energy band: two numbers, the first can be 0, the second is larger."""
    is_pair = isinstance(value, list) and len(value) == 2 and all(map(_is_energy, value))
    return is_pair and value[0] < value[1]


def _is_list_of_energy_bands(value):
    return isinstance(value, list) and len(value) > 0 and all(map(_is_energy_band, value))


NUMBER = "a number larger than 0 (0.001 or 1.0e-3, not 1e-3)"
BAND = "two numbers larger than 0, and the first must be smaller than the second"
ENERGY_BAND = "two numbers, the first can be 0, and the second must be larger than the first"
# For each setting: how to check it, and what we expect
CHECKS = {
    "energy_band": (lambda v: v is None or _is_energy_band(v), f"null, or [E1, E2]: {ENERGY_BAND}"),
    "hardness_bands": (
        lambda v: v in (None, "median") or (_is_list_of_energy_bands(v) and len(v) == 2),
        f"median, null, or two bands: [[E1, E2], [E3, E4]]. Each band is {ENERGY_BAND}",
    ),
    "lightcurve_bin": (_is_number, NUMBER),
    "sampling_time": (_is_number, NUMBER),
    "segment_length": (_is_number, NUMBER),
    "rebin": (_is_number, NUMBER),
    "frequency_bands": (
        _is_list_of_bands,
        f"a list of bands: [[0.1, 1], [1, 10]]. Each band is {BAND}",
    ),
    "normalization": (lambda v: v in ("leahy", "frac", "abs", "none"), "leahy, frac, abs or none"),
    "deadtime_correction": (lambda v: v in ("none", "fad", "model"), "none, fad or model"),
    "deadtime": (lambda v: v is None or _is_number(v), f"null, or {NUMBER}"),
    "dynamical_spectrum": (lambda v: isinstance(v, bool), "true or false"),
}


def read_settings(fname):
    """Read a file with the settings, and check their names and values.

    Parameters
    ----------
    fname : str
        Name of the file, in YAML format

    Returns
    -------
    settings : dict
        Only the settings that are in the file. The others will have the default value
    """
    try:
        settings = yaml.safe_load(Path(fname).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise QuicklookError(f"Cannot read the settings in {fname}: {e}") from e
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise QuicklookError(f"{fname}: write one setting per line, as in 'segment_length: 128'")

    for name, value in settings.items():
        if name not in CHECKS:
            raise QuicklookError(
                f"Unknown setting: {name}. The known ones are: {', '.join(CHECKS)}"
            )
        is_valid, expected = CHECKS[name]
        if not is_valid(value):
            raise QuicklookError(f"{name}: {value!r} is not valid. It must be {expected}")
    return settings


def _to_yaml(value):
    """Write a value in one line of a YAML file."""
    text = yaml.safe_dump(value, default_flow_style=True, width=math.inf)
    return text.removesuffix("...\n").strip()


def settings_to_text(settings, comments=True):
    """Write the settings in YAML format.

    Examples
    --------
    >>> print(settings_to_text({"deadtime": 0.0025, "rebin": 0.03}, comments=False), end="")
    deadtime: 0.0025
    rebin: 0.03
    """
    text = ""
    for name, value in settings.items():
        if comments:
            text += "\n" + "".join(f"# {line}\n" for line in HELP[name].splitlines())
        text += f"{name}: {_to_yaml(value)}\n"
    return text


def describe_observation(fname):
    """Get from an event file what we need to choose the settings, and to describe the data.

    Parameters
    ----------
    fname : str
        An event file, of a mission or made by ``HENreadevents``

    Returns
    -------
    observation : dict
        The information about the observation
    """
    from astropy.io.fits import Header

    if _is_hendrics_file(fname):
        file_type, events = get_file_type(fname)
        if file_type != "events":
            raise QuicklookError(f"{Path(fname).name} is not a list of events")
    else:
        events = load_events(fname)
    if events.time is None or events.time.size == 0 or len(events.gti) == 0:
        raise QuicklookError(f"{Path(fname).name} has no photons, or no good time intervals")
    header = Header.fromstring(getattr(events, "header", None) or "")
    resolution = header.get("TIMEDEL", 0)
    return {
        "file": Path(fname).name,
        "object": str(header.get("OBJECT", "")),
        "mission": (events.mission or "").lower(),
        "detector": events.instr or "",
        "photons": events.time.size,
        "exposure": float(events.exposure),
        "gti": np.asarray(events.gti, dtype=float),
        "mjdref": float(events.mjdref or 0),
        "time_system": (getattr(events, "timesys", None) or "").upper(),
        "has_energy": events.energy is not None,
        "has_pi": events.pi is not None,
        # How precise the arrival times are. Some detectors are only read every few seconds
        "time_resolution": resolution if _is_number(resolution) else 0.0,
    }


def _is_hendrics_file(fname):
    return str(fname).endswith(HEN_FILE_EXTENSION)


def _common_intervals(observations):
    """Get the good time intervals when both detectors were observing."""
    mjdref = observations[0]["mjdref"]
    gtis = [obs["gti"] + (obs["mjdref"] - mjdref) * 86400 for obs in observations]
    return np.asarray(cross_gtis(gtis))


def _is_pair(observations):
    """Tell if there are two event files, from two detectors that observed at the same time."""
    return (
        len(observations) == 2
        and observations[0]["detector"] != observations[1]["detector"]
        and len(_common_intervals(observations)) > 0
    )


def _good_intervals(observations):
    """Get the good time intervals of the spectra: one list, or one for each detector."""
    if _is_pair(observations):
        return [_common_intervals(observations)]
    return [obs["gti"] for obs in observations]


def _count_segments(gtis, length):
    """Count the segments that fit in the good time intervals (the lowest number, if many)."""
    numbers = []
    for gti in gtis:
        good = [interval for interval in gti if interval[1] - interval[0] >= length]
        numbers.append(len(time_intervals_from_gtis(np.array(good), length)[0]) if good else 0)
    return min(numbers)


def choose_settings(observations, user_settings=None):
    """Join the settings of the user and the default ones, and check them with the data.

    If a default setting cannot be used with these data, choose another value. The settings
    of the user are never changed: if they cannot be used, raise a ``QuicklookError``.

    Parameters
    ----------
    observations : list of dict
        From :func:`describe_observation`

    Other Parameters
    ----------------
    user_settings : dict
        The settings chosen by the user

    Returns
    -------
    settings : dict
        All the settings
    notes : list of str
        Which default settings were changed, and why
    """
    user_settings = user_settings or {}
    missions = {obs["mission"] for obs in observations}
    # With different missions, we use the generic values
    defaults = MISSION_DEFAULTS.get(missions.pop(), {}) if len(missions) == 1 else {}
    settings = {**DEFAULTS, **defaults, **user_settings}
    notes = []

    def change(name, value, reason):
        if name in user_settings:
            raise QuicklookError(
                f"The setting '{name}: {_to_yaml(settings[name])}' cannot be used: {reason}. "
                "Change it, or delete it from the settings file"
            )
        old, new = _to_yaml(settings[name]), _to_yaml(value)
        notes.append(f"{name} is {new}, and not {old} as usual: {reason}")
        settings[name] = value

    if not all(obs["has_energy"] for obs in observations):
        reason = "the energy of the photons is not known. Try HENcalibrate"
        if settings["energy_band"] is not None:
            change("energy_band", None, reason)
        # We can find the median of the PI channels, too
        if settings["hardness_bands"] == "median" and all(obs["has_pi"] for obs in observations):
            notes.append(
                "The hardness ratio uses the PI channels, and not the energies in keV: " + reason
            )
        elif settings["hardness_bands"] is not None:
            change("hardness_bands", None, reason)

    resolution = max(obs["time_resolution"] for obs in observations)
    if resolution > settings["sampling_time"]:
        change(
            "sampling_time", resolution, f"the detector only measures times every {resolution} s"
        )

    longest = min(np.diff(obs["gti"]).max() for obs in observations)
    if settings["lightcurve_bin"] > longest:
        value = settings["lightcurve_bin"]
        while value > longest:
            value /= 2
        change("lightcurve_bin", value, f"no good time interval is longer than {longest:g} s")

    gtis = _good_intervals(observations)
    if settings["deadtime_correction"] == "fad":
        length = settings["segment_length"]
        if "segment_length" not in user_settings:
            while (
                _count_segments(gtis, length) < FAD_MIN_SEGMENTS
                and length / 2 >= FAD_MIN_SEGMENT_LENGTH
            ):
                length /= 2
        n_segments = _count_segments(gtis, length)
        reason = None
        if not _is_pair(observations):
            reason = f"fad needs {PAIR}"
        elif length < FAD_MIN_SEGMENT_LENGTH:
            reason = f"fad needs segments of at least {FAD_MIN_SEGMENT_LENGTH} s"
        elif n_segments < FAD_MIN_SEGMENTS:
            reason = (
                f"fad needs at least {FAD_MIN_SEGMENTS} segments of data, and there are "
                f"{n_segments} of {length:g} s"
            )
        if reason is not None:
            change("deadtime_correction", "model" if settings["deadtime"] else "none", reason)
        elif length != settings["segment_length"]:
            change(
                "segment_length", length, f"fad needs at least {FAD_MIN_SEGMENTS} segments of data"
            )
    if settings["deadtime_correction"] == "model" and settings["deadtime"] is None:
        raise QuicklookError("'deadtime_correction: model' also needs the setting deadtime, in s")

    if _count_segments(gtis, settings["segment_length"]) == 0:
        length = settings["segment_length"]
        # A spectrum with fewer frequencies than this would not be useful
        while _count_segments(gtis, length) == 0 and length / 2 >= 16 * settings["sampling_time"]:
            length /= 2
        change("segment_length", length, "the good time intervals are shorter than the segments")

    # The first frequency bin is centered on 1 / segment_length
    lowest, highest = 0.5 / settings["segment_length"], 0.5 / settings["sampling_time"]
    if highest < 2 * lowest:
        raise QuicklookError("segment_length must be longer than at least two times sampling_time")
    bands = [[max(low, lowest), min(high, highest)] for low, high in settings["frequency_bands"]]
    bands = [band for band in bands if band[0] < band[1]] or [[lowest, highest]]
    if bands != settings["frequency_bands"]:
        change("frequency_bands", bands, f"the spectra go from {lowest:g} to {highest:g} Hz")
    return settings, notes


# ----- Analysis


def _number(value):
    """Write a number as an argument of a command.

    Examples
    --------
    >>> _number(3.0), _number(1 / 256)
    ('3', '0.00390625')
    """
    return f"{value:.10g}"


class _Steps:
    """Run the commands, and remember what they were and what happened."""

    def __init__(self, loglevel="WARNING"):
        self.loglevel = loglevel
        # Lists such as ["HENrebin", "a_pds.h5", "-r", "0.03"]
        self.commands = []
        # Command and reason, for the ones that failed
        self.failures = []
        # Command and text of the warnings
        self.messages = []

    def run(self, command, arguments, ending, n_files=1):
        """Run a command in the current folder.

        The commands tell that something went wrong in different ways: an exception, an exit
        code, or just a message. So, we also check that the new files are there.

        Parameters
        ----------
        command : str
            The name of the command
        arguments : list of str
            Its arguments
        ending : str
            How the names of the files that we need end
        n_files : int
            How many of these files the command should make

        Returns
        -------
        files : list of str
            The new files with this ending
        """
        if self.loglevel != "WARNING" and command != "HENplot":
            arguments = [*arguments, "--loglevel", self.loglevel]
        self.commands.append([command, *arguments])
        module, function = COMMANDS[command].split(":")
        before = {f.name for f in Path().iterdir()}
        error, status = "", None

        with warnings.catch_warnings(record=True) as caught, log.log_to_list() as records:
            warnings.simplefilter("default")
            # These are for programmers
            for category in (DeprecationWarning, ResourceWarning):
                warnings.simplefilter("ignore", category)
            # Astropy says it every time that we save a spectrum
            warnings.filterwarnings("ignore", message="table path was not set")
            try:
                status = getattr(import_module(f"hendrics.{module}"), function)(arguments)
            except SystemExit as e:
                status = e.code
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                log.debug(traceback.format_exc())
        if isinstance(status, str):
            error = status

        levels = {"WARNING": [], "ERROR": []}
        for record in records:
            levels.get(record.levelname, []).append(record.getMessage())
        for text in dict.fromkeys(str(warning.message) for warning in caught):
            log.warning(f"{command}: {text}")
            levels["WARNING"].append(text)
        self.messages += [(command, text) for text in dict.fromkeys(levels["WARNING"])]

        files = sorted(f for f in {f.name for f in Path().iterdir()} - before if f.endswith(ending))
        if error or status or len(files) < n_files:
            reasons = [error] if error else list(dict.fromkeys(levels["ERROR"]))
            if len(files) < n_files:
                reasons.append(f"Files *{ending} expected: {n_files}, found: {len(files)}")
            self.failures.append((command, ". ".join(reasons) or f"Exit code {status}"))
            log.error(f"{command} failed. {self.failures[-1][1]}")
        return files


def _choose_colors(event_files, observations, settings):
    """Choose the files and the energies for each run of ``HENcolors``.

    Returns
    -------
    colors : list of (list of str, list of float, bool)
        The event files, the limits of the two bands, and if they are PI channels. With the
        median, there is one element for each mission: the same bands are not good for all of them
    """
    if settings["hardness_bands"] is None:
        return []
    if settings["hardness_bands"] != "median":
        limits = [limit for band in settings["hardness_bands"] for limit in band]
        return [(event_files, limits, False)]

    use_pi = not all(obs["has_energy"] for obs in observations)
    colors = []
    for mission in dict.fromkeys(obs["mission"] for obs in observations):
        files = [f for f, obs in zip(event_files, observations) if obs["mission"] == mission]
        limits = split_at_median(files, band=settings["energy_band"], use_pi=use_pi)
        if limits is not None:
            colors.append((files, limits, use_pi))
    return colors


def _describe_color_bands(fname):
    """Get the two bands from the name of a file with the hardness ratio.

    Examples
    --------
    >>> _describe_color_bands("a_E_79-8.25_over_8.25-1.png")
    ('1–8.25 keV', '8.25–79 keV')
    >>> _describe_color_bands("a_PI_1909-210_over_210-35.png")
    ('PI channels 35–210', 'PI channels 210–1909')
    """
    number = r"(\d+(?:\.\d+)?(?:e[+-]\d+)?)"
    match = re.search(f"_(E|PI)_{number}-{number}_over_{number}-{number}", fname)
    unit, *limits = match.groups()
    text = "{}–{} keV" if unit == "E" else "PI channels {}–{}"
    return text.format(limits[3], limits[2]), text.format(limits[1], limits[0])


def _analyze(steps, event_files, observations, settings, colors, root):
    """Run all the commands after ``HENreadevents``.

    ``colors`` comes from :func:`_choose_colors`.

    Returns
    -------
    results : dict
        The names of the files to show in the page, for each kind of result
    """
    results = {kind: [] for kind in RESULTS}
    n_files = len(event_files)

    # Light curve
    energies = settings["energy_band"]
    arguments = [*event_files, "-b", _number(settings["lightcurve_bin"])]
    ending = f"_lc{HEN_FILE_EXTENSION}"
    if energies is not None:
        arguments += ["-e", *map(_number, energies)]
        # HENlcurve also writes another light curve, with all the energies
        ending = f"_E{energies[0]:g}-{energies[1]:g}{ending}"
    if files := steps.run("HENlcurve", arguments, ending, n_files):
        results["lightcurves"] = steps.run(
            "HENplot", [*files, "--fromstart", "--noplot"], ".png", len(files)
        )

    # Hardness ratio
    for color_files, limits, use_pi in colors:
        ending = f"_over_{limits[1]:g}-{limits[0]:g}{HEN_FILE_EXTENSION}"
        arguments = [*color_files, "-e", *map(_number, limits)]
        arguments += ["-b", _number(settings["lightcurve_bin"])]
        if use_pi:
            arguments.append("--use-pi")
        # With too few photons, there is a warning and no file: this is not a failure
        if files := steps.run("HENcolors", arguments, ending, n_files=0):
            results["colors"] += steps.run("HENplot", [*files, "--noplot"], ".png", len(files))

    # Frequency spectra. We use the events, and not the light curves, because the corrections
    # for dead time need the photons of all energies
    is_pair = _is_pair(observations)
    correction = settings["deadtime_correction"]
    arguments = [*event_files, "-b", _number(settings["sampling_time"])]
    arguments += ["-f", _number(settings["segment_length"]), "--norm", settings["normalization"]]
    if energies is not None:
        arguments += ["--emin", _number(energies[0]), "--emax", _number(energies[1])]
    dynspec_arguments = arguments[n_files:]
    arguments += ["-k", "PDS,CPDS" if is_pair else "PDS"]
    if correction != "none":
        arguments += ["--deadtime-correct", correction]
    if correction == "model":
        arguments += ["--deadtime", _number(settings["deadtime"])]
    if is_pair:
        arguments += ["-o", root]
    # The cross spectrum. FAD also calculates the spectrum of the sum of the two detectors
    n_spectra = n_files + is_pair + (correction == "fad")
    ending = f"pds{HEN_FILE_EXTENSION}"
    if files := steps.run("HENfspec", arguments, ending, n_spectra):
        results["spectra"] = files
        bands = [_number(limit) for band in settings["frequency_bands"] for limit in band]
        results["rms"] = steps.run(
            "HENrms", [*files, "-f", *bands, "-o", f"{root}_rms.ecsv"], ".ecsv"
        )
        rebin = ["-r", _number(settings["rebin"])]
        if files := steps.run("HENrebin", [*files, *rebin], HEN_FILE_EXTENSION, len(files)):
            results["plots"] = steps.run("HENplot", [*files, "--noplot"], ".png", len(files))

    if settings["dynamical_spectrum"]:
        for files in [event_files] if is_pair else [[f] for f in event_files]:
            name = root if is_pair else hen_root(files[0])
            arguments = [*files, *dynspec_arguments, "--freq-log", "--noplot", "-o", name]
            results["dynspec"] = results["dynspec"] + steps.run("HENdynspec", arguments, ".png")
    return results


# ----- Page

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 70em; margin: auto; padding: 1em; }}
h1, h2 {{ line-height: 1.2; overflow-wrap: anywhere; }}
h2 {{ margin-top: 2em; }}
.figures {{ display: grid; gap: 1.5em; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24em), 1fr)); }}
figure {{ margin: 0; max-width: 45em; }}
img {{ width: 100%; height: auto; background: white; }}
figcaption, li, td, p {{ overflow-wrap: anywhere; }}
.table {{ overflow-x: auto; margin-bottom: 1.5em; }}
table {{ border-collapse: collapse; }}
th, td {{ border-bottom: 1px solid gray; padding: 0.3em 0.8em; text-align: left; }}
td {{ min-width: 5em; }}
pre {{ border: 1px solid gray; padding: 1em; white-space: pre-wrap; overflow-wrap: anywhere; }}
.failed {{ border-left: 0.4em solid #c33; padding-left: 1em; }}
.notes {{ border-left: 0.4em solid #c90; padding-left: 1em; }}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
</body>
</html>
"""


def _clean(text, folders=()):
    """Prepare a text for the page: no names of folders, and no HTML tags.

    Examples
    --------
    >>> _clean("Cannot open /home/me/data/a.evt: <10 photons/s")
    'Cannot open a.evt: &lt;10 photons/s'
    >>> _clean("No file '/home/me/my data/b.evt'", folders=["/home/me/my data"])
    'No file &#x27;b.evt&#x27;'
    """
    # First the known folders, because their names can contain spaces
    for folder in sorted(map(str, folders), key=len, reverse=True):
        # In Windows, both separators are possible
        text = re.sub(re.escape(folder.rstrip("/\\")) + r"[/\\]", "", text)
    text = re.sub(
        r"(?<![\w)])(~|[A-Za-z]:)?[/\\][^\s'\",;:()]+", lambda m: remove_folders(m[0]), str(text)
    )
    return html.escape(text)


def _table(header, rows):
    """Write a table in HTML."""
    lines = ["".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)]
    lines += ["".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) for row in rows]
    return (
        '<div class="table"><table>' + "".join(f"<tr>{x}</tr>\n" for x in lines) + "</table></div>"
    )


def _list(items):
    """Write a list in HTML.

    The items must already be clean.
    """
    return "<ul>" + "".join(f"<li>{item}</li>\n" for item in items) + "</ul>"


def _figures(files, describe):
    """Write figures in HTML, with the images inside.

    ``describe`` is a function that gets the name of a file, and returns the alternative text
    and the caption.
    """
    text = '<div class="figures">'
    for fname in files:
        alt, caption = (html.escape(words) for words in describe(fname))
        image = base64.b64encode(Path(fname).read_bytes()).decode()
        text += (
            f'<figure><img alt="{alt}" src="data:image/png;base64,{image}">'
            f"<figcaption>{caption}</figcaption></figure>\n"
        )
    return text + "</div>"


def _kind_of_spectrum(fname, observations):
    """Describe a spectrum, from the name of its file."""
    if "_cpds" in fname:
        return "Cross spectrum of the two detectors"
    if "_total_pds" in fname:
        return "Power spectrum of the sum of the two detectors"
    # The longest name, because a name can be the start of another one
    names = [obs for obs in observations if fname.startswith(hen_root(obs["file"]) + "_")]
    detector = max(names, key=lambda obs: len(obs["file"]))["detector"] if names else ""
    return f"Power spectrum of {detector or fname}"


def _describe_spectrum(fname, settings, observations):
    """Write the alternative text and the caption of the plot of a spectrum."""
    kind = _kind_of_spectrum(fname, observations)
    norm = settings["normalization"]
    unit = {
        "leahy": "Leahy units",
        "frac": "units of (r.m.s. / mean)² per Hz",
        "abs": "units of r.m.s.² per Hz",
        "none": "no normalization",
    }[norm]
    # HENplot uses logarithmic axes if the bins have different widths
    is_log = settings["rebin"] != int(settings["rebin"])
    caption = (
        f"{kind}. It tells how strong the changes of brightness are at each frequency, in Hz. "
    )
    if "_cpds" in fname:
        caption += (
            f"The vertical axis is the cospectrum ({unit})"
            + (", multiplied by the frequency. " if is_log else ". ")
            + "The noise of the photons is different in the two detectors, so on average it is zero, "
            "and only the variability of the source remains. "
        )
        if is_log:
            caption += (
                "This type of axis cannot show negative values, so the noise looks like spikes. "
            )
    else:
        if norm == "frac" and is_log:
            caption += (
                "The vertical axis is the power above the noise, multiplied by the frequency "
            )
        else:
            caption += "The vertical axis is the power "
        caption += f"({unit}). "
        if norm == "leahy":
            caption += (
                "The noise of the photons has a power of about 2. If there was only noise, in 98.5% "
                "of the cases all the points would be below the dashed line. "
            )
        else:
            caption += "Ignore the dashed line: it is only correct in Leahy units. "
    caption += "A wide bump is random variability, a peak is a (quasi-)periodic signal."
    return f"{kind}: power against frequency", caption


def _rms_rows(fname, observations):
    """Get the rows of the table with the r.m.s.

    from the file made by ``HENrms``.
    """
    from astropy.table import Table

    table = Table.read(fname, format="ascii.ecsv")
    for row in table:
        if row["detected"]:
            result = f"{100 * row['rms']:.2f} ± {100 * row['rms_err']:.2f}"
        elif np.isfinite(row["rms_upper_limit"]):
            result = f"< {100 * row['rms_upper_limit']:.2f}"
        else:
            result = "not measured: the power is much lower than the noise"
        yield (
            _kind_of_spectrum(row["file"], observations),
            f"{row['fmin']:.4g}–{row['fmax']:.4g}",
            result,
            # Adding 0 transforms -0.0 in 0.0
            f"{round(row['significance'], 1) + 0:.1f}",
        )


def _data_table(observations):
    """Write the table with the main numbers of the observation, one column per file."""
    from astropy.time import Time

    names = ["Source", "Mission", "Detector", "Photons", "Exposure (s)", "Photons/s"]
    columns = [[*names, "Start", "End", "Time system"]]
    for obs in observations:
        column = [obs[name] or "unknown" for name in ("object", "mission", "detector")]
        column += [obs["photons"], f"{obs['exposure']:.1f}"]
        column += [f"{obs['photons'] / obs['exposure']:.4g}"]
        for time in (obs["gti"][0, 0], obs["gti"][-1, 1]):
            date = Time(obs["mjdref"] + time / 86400, format="mjd")
            column += [f"{date.strftime('%Y-%m-%d %H:%M')} (MJD {date.mjd:.5f})"]
        columns.append([*column, obs["time_system"] or "unknown"])
    return _table(["File", *(obs["file"] for obs in observations)], zip(*columns))


def make_page(title, steps, observations, settings, notes, results, folders=()):
    """Write the page, reading the files made by the commands in the current folder.

    Parameters
    ----------
    title : str
        The title of the page
    steps : :class:`_Steps`
        The commands that were executed
    observations : list of dict
        From :func:`describe_observation`
    settings : dict or None
        The settings that were used, or None if there were no data
    notes : list of str
        What the reader should know about the settings
    results : dict
        From :func:`_analyze`
    folders : list of str
        Names of folders, to be removed from the messages of the commands

    Returns
    -------
    page : str
        The page, in HTML
    """
    import stingray

    from . import __version__

    body = "<p>A first look at an observation, made with HENquicklook. The settings are only a "
    body += "starting point: change them if your source needs something different.</p>\n"

    if steps.failures:
        body += '<div class="failed"><h2>Some steps failed</h2>\n'
        body += _list(f"<b>{name}</b>: {_clean(why, folders)}" for name, why in steps.failures)
        body += "<p>The steps that need their results are missing, or only use part of the data."
        body += "</p></div>\n"
    if notes:
        body += '<div class="notes"><h2>Please note</h2>\n'
        body += _list(_clean(note, folders) for note in notes) + "</div>\n"

    if observations:
        body += "<h2>The data</h2>\n"
        body += _data_table(observations)
        body += "<p>Photons of all energies. The exposure is the sum of the good time intervals, "
        body += "when the detector was observing the source.</p>\n"

    if results["lightcurves"]:
        energies = settings["energy_band"]
        band = "all energies" if energies is None else f"{energies[0]:g}–{energies[1]:g} keV"

        def describe_lightcurve(fname):
            name = re.sub(r"(_E[^_]*)?_lc\.png$", "", fname)
            return "Light curve: number of photons against time", (
                f"Light curve of {name} ({band}): photons in each bin of "
                f"{settings['lightcurve_bin']:g} s. "
                "The red areas, if any, are times without good data: ignore the lines there."
            )

        body += "<h2>Light curve</h2>\n" + _figures(results["lightcurves"], describe_lightcurve)

    if results["colors"]:

        def describe_color(fname):
            soft, hard = _describe_color_bands(fname)
            name = re.split("_(?:E|PI)_", fname)[0]
            return "Hardness ratio against time", (
                f"Hardness ratio of {name}: photons at {hard}, divided by photons "
                f"at {soft}. When it is higher, the source emits a larger fraction of its photons at "
                "high energy. Some bins are longer than those of the light curve, if they are needed "
                f"to have at least {DEFAULT_MIN_COUNTS} photons in both bands."
            )

        body += "<h2>Hardness ratio</h2>\n" + _figures(results["colors"], describe_color)

    if results["spectra"]:
        body += "<h2>Frequency spectra</h2>\n"
        rows = [
            (_kind_of_spectrum(f, observations), int(np.max(get_file_type(f)[1].m)))
            for f in results["spectra"]
        ]
        body += _table(["Spectrum", f"Segments of {settings['segment_length']:g} s averaged"], rows)
        body += _figures(
            results["plots"], lambda fname: _describe_spectrum(fname, settings, observations)
        )

    if results["rms"]:
        body += "<h2>Strength of the variability</h2>\n"
        header = ["Spectrum", "Frequency (Hz)", "R.m.s. amplitude (%)", "Significance (σ)"]
        body += _table(header, _rms_rows(results["rms"][0], observations))
        body += "<p>The r.m.s. amplitude is how much the brightness changes on average, as a "
        body += (
            "percentage of the mean brightness. The symbol &lt; means that the variability was not "
        )
        body += "detected (less than 3σ above the noise): the number is the upper limit, with 95% "
        body += "confidence.</p>\n"

    if results["dynspec"]:

        def describe_dynspec(fname):
            return "Dynamical spectrum: power against time and frequency", (
                "Dynamical spectrum: each column is the spectrum of one segment of data. Yellow "
                "means strong variability at that time and frequency. A horizontal line is a signal that "
                "lasts for a long time. It is not corrected for dead time."
            )

        body += "<h2>Dynamical spectrum</h2>\n" + _figures(results["dynspec"], describe_dynspec)

    if settings is not None:
        body += "<h2>Settings</h2>\n<p>To use them again, save them in a file, and give it to "
        body += "HENquicklook with the option -c.</p>\n"
        body += f'<pre id="settings">{html.escape(settings_to_text(settings))}</pre>\n'

    body += "<h2>The same results, one command at a time</h2>\n"
    body += "<p>Run these commands in the folder with the event files.</p>\n"
    commands = "\n".join(shlex.join(command) for command in steps.commands)
    body += f'<pre id="commands">{html.escape(commands)}</pre>\n'

    if steps.messages:
        body += "<details><summary>Warnings of the commands</summary>\n"
        body += _list(f"<b>{name}</b>: {_clean(text, folders)}" for name, text in steps.messages)
        body += "</details>\n"
    body += f"<p>Made on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC with HENDRICS "
    body += f"{html.escape(__version__ or 'unknown')} and Stingray {html.escape(stingray.__version__)}.</p>"
    return PAGE.format(title=html.escape(title), body=body)


# ----- Command line


def _link(source, name):
    """Make an input file visible in the current folder, without copying it if possible."""
    try:
        Path(name).symlink_to(source)
    except OSError:
        # Some file systems have no links
        shutil.copyfile(source, name)


def _move_results(source, destination, inputs):
    """Move the files and folders made by the commands, replacing the ones of a previous run."""
    for path in source.iterdir():
        if path.name in inputs:
            continue
        if path.is_dir():
            shutil.copytree(path, destination / path.name, dirs_exist_ok=True)
        else:
            path.replace(destination / path.name)


def quicklook(files, outdir, user_settings=None, loglevel="WARNING"):
    """Analyze an observation, and write a page with the results.

    Parameters
    ----------
    files : list of str
        Event files, all of a mission or all made by ``HENreadevents``
    outdir : str
        Folder for all the output files. It must exist

    Other Parameters
    ----------------
    user_settings : dict
        From :func:`read_settings`
    loglevel : str
        Which messages to show

    Returns
    -------
    page_file : :class:`pathlib.Path`
        The file with the page
    failures : list of (str, str)
        Name of the command and reason, for each step that failed
    """
    files, outdir = [Path(f).absolute() for f in files], Path(outdir).absolute()
    names = [f.name for f in files]
    root = _output_root(names)
    steps = _Steps(loglevel)
    settings, notes, results = None, [], {kind: [] for kind in RESULTS}

    with tempfile.TemporaryDirectory(prefix="tmp_", dir=outdir) as workdir:
        with contextlib.chdir(workdir):
            for f in files:
                _link(f, f.name)
            event_files = names
            if not _is_hendrics_file(names[0]):
                # One output file per input file, also if it has the data of many detectors
                event_files = steps.run(
                    "HENreadevents",
                    [*names, "--ignore-detectors"],
                    f"_ev{HEN_FILE_EXTENSION}",
                    len(names),
                )
            observations = [describe_observation(f) for f in event_files]
            if observations:
                settings, notes = choose_settings(observations, user_settings)
                for note in notes:
                    log.warning(note)
                if settings["hardness_bands"] is None:
                    notes.append("The hardness ratio was not calculated: hardness_bands is null")
                if len(observations) > 1 and not _is_pair(observations):
                    notes.append(f"No cross spectrum: it needs {PAIR}")
                colors = _choose_colors(event_files, observations, settings)
                if settings["hardness_bands"] == "median" and not colors:
                    notes.append(
                        "The hardness ratio was not calculated: it was not possible to divide the "
                        "photons in two energy bands"
                    )
                results = _analyze(steps, event_files, observations, settings, colors, root)
            folders = {workdir, outdir, *(f.parent for f in files), Path.cwd(), Path.home()}
            folders |= {Path(folder).resolve() for folder in folders}
            page = make_page(root, steps, observations, settings, notes, results, folders)
        _move_results(Path(workdir), outdir, names)

    page_file = outdir / f"{root}_quicklook.html"
    page_file.write_text(page, encoding="utf-8")
    return page_file, steps.failures


def _output_root(names):
    """Choose the start of the names of the output files.

    Examples
    --------
    >>> _output_root(["002A.evt", "002B.evt"])
    '002'
    >>> _output_root(["a_nustar_fpma_ev.h5"])
    'a_nustar_fpma'
    >>> _output_root(["one.evt", "three.evt"])
    'one'
    """
    first = hen_root(names[0])
    return common_name(*names, default=first) if len(names) == 2 else first


def _check_files(files, outdir):
    """Raise a ``QuicklookError`` if we cannot use these files together."""
    for f in files:
        if not Path(f).is_file():
            raise QuicklookError(f"The file {f} does not exist")
        if Path(f).parent.resolve() == Path(outdir).resolve():
            raise QuicklookError(
                "The output folder contains the event files. Please choose another one with -o"
            )
    if len({Path(f).name for f in files}) < len(files):
        raise QuicklookError("The event files must have different names")
    # Otherwise, the output of HENreadevents could have the name of another input file
    n_ready = sum(_is_hendrics_file(f) for f in files)
    if n_ready not in (0, len(files)):
        raise QuicklookError(
            "Use only event files of a mission, or only files made by HENreadevents"
        )
    if n_ready > 0 and not all(str(f).endswith(EVENT_FILE_ENDINGS) for f in files):
        raise QuicklookError(
            f"The names of the files made by HENreadevents end with {EVENT_FILE_ENDINGS[0]}"
        )
    if Path(outdir).exists() and not Path(outdir).is_dir():
        raise QuicklookError(f"{outdir} is not a folder")


# Do not add ``@history.command`` here: HENquicklook would be the only command in the history of
# the files. Without it, each step writes its own line, as when one runs the commands by hand
def main(args=None):
    """Main function called by the `HENquicklook` command line script."""
    import argparse

    from .base import _add_default_args

    description = (
        "A first look at an observation, with one command: light curve, hardness ratio, frequency "
        "spectra and r.m.s. amplitude. The results are in a web page, that also contains the list "
        "of the commands to do the same step by step"
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "files",
        help=(
            "Event files of an observation, one for each detector. With two detectors, also "
            "calculate the cross spectrum"
        ),
        nargs="+",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        metavar="FILE",
        help=(
            "File with the settings, in YAML format. The settings that are not in the file have the "
            "default value, that depends on the mission"
        ),
    )
    parser.add_argument(
        "--write-config",
        default=None,
        metavar="FILE",
        help="Write the default settings for these event files in a new file, and stop",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        default=None,
        help=(
            "Folder for all the output files. Default: a new folder in the current one, whose name "
            "ends with _quicklook"
        ),
    )
    _add_default_args(parser, ["loglevel", "debug"])
    args = parser.parse_args(args)

    if args.debug:
        args.loglevel = "DEBUG"
    log.setLevel(args.loglevel)

    outdir = Path(args.outdir or _output_root([Path(f).name for f in args.files]) + "_quicklook")
    try:
        _check_files(args.files, outdir)
        user_settings = {} if args.config is None else read_settings(args.config)
        if args.write_config is not None:
            if Path(args.write_config).exists():
                raise QuicklookError(f"The file {args.write_config} already exists")
            try:
                observations = [describe_observation(f) for f in args.files]
            except Exception as e:
                raise QuicklookError(f"Cannot read the event files: {e}") from e
            settings, notes = choose_settings(observations, user_settings)
            text = "# Settings for HENquicklook. If you delete a line, HENquicklook chooses the value\n"
            text += "".join(f"# Note: {note}\n" for note in notes)
            with open(args.write_config, "x", encoding="utf-8") as fobj:
                fobj.write(text + settings_to_text(settings))
            print(f"Settings saved in {args.write_config}")
            return None
        is_new = not outdir.exists()
        outdir.mkdir(parents=True, exist_ok=True)
        try:
            page_file, failures = quicklook(args.files, outdir, user_settings, args.loglevel)
        except QuicklookError:
            if is_new:
                outdir.rmdir()
            raise
    except QuicklookError as e:
        log.debug(traceback.format_exc())
        parser.error(str(e))
    finally:
        _close_figures()

    print(f"Results saved in {page_file}")
    if failures:
        log.error(f"Some steps failed: {', '.join(name for name, _ in failures)}")
        return 1
    return None


def _close_figures():
    """Close the figures of ``HENplot``, that are still in the memory."""
    import sys

    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
