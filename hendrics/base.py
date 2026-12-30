# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""A miscellaneous collection of basic functions."""

from __future__ import annotations

import atexit
import contextlib
import copy
import functools
import importlib.util
import os
import shutil
import sys
import tempfile
import urllib.error
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from stingray.gti import get_total_gti_length as gti_len
from stingray.io import mkdir_p
from stingray.loggingconfig import setup_logger
from stingray.stats import (
    fold_detection_level,
    fold_profile_probability,
    pds_detection_level,
    pds_probability,
    z2_n_detection_level,
    z2_n_probability,
)
from stingray.utils import assign_value_if_none as _assign_value_if_none
from stingray.utils import (
    compute_bin,
    hist1d_numba_seq,
    hist1d_numba_seq_weight,
    hist2d_numba_seq,
    hist2d_numba_seq_weight,
    hist3d_numba_seq,
    hist3d_numba_seq_weight,
    histnd_numba_seq,
    is_string,
    optimal_bin_time,
)
from stingray.utils import histogram as stingray_histogram
from stingray.utils import histogram2d as stingray_histogram2d
from stingray.utils import order_list_of_arrays as _order_list_of_arrays
from tqdm import tqdm as show_progress

from astropy import log
from astropy.io.registry import identify_format
from astropy.logger import StreamHandler as AstropyStreamHandler
from astropy.table import Table

from . import (
    HAS_NUMBA,
    njit,
    prange,
)
from .gpu import histogram2d_gpu, histogram_gpu


def cached_njit(**kwargs):
    """Like ``njit``, with ``cache=True``, but work also where Numba cannot write a cache.

    Use it as ``@cached_njit(parallel=True, fastmath=True)``. The compiled code is saved
    to disk, so that a new Python session does not compile it again. If there is no
    folder where Numba can write (e.g. in a read-only container), Numba raises a
    ``RuntimeError`` as soon as the function is defined. In this case, the function is
    compiled again in each session. Any other error is raised as it is.

    Parameters
    ----------
    **kwargs
        Options for ``numba.njit``, e.g. ``parallel=True``. Do not pass ``cache``.

    Returns
    -------
    decorator : function
        The decorator to apply to the function.
    """

    def decorator(func):
        try:
            return njit(cache=True, **kwargs)(func)
        except RuntimeError as error:
            if "cannot cache function" not in str(error):
                raise
            return njit(**kwargs)(func)

    return decorator


__all__ = [
    "_add_default_args",
    "_assign_value_if_none",
    "_order_list_of_arrays",
    "adjust_dt_for_power_of_two",
    "adjust_dt_for_small_power",
    "cached_njit",
    "check_negative_numbers_in_args",
    "common_name",
    "compute_bin",
    "deorbit_events",
    "fold_detection_level",
    "fold_profile_probability",
    "get_bin_edges",
    "get_list_of_small_powers",
    "gti_len",
    "hen_root",
    "hist1d_numba_seq",
    "hist1d_numba_seq_weight",
    "hist2d_numba_seq",
    "hist2d_numba_seq_weight",
    "hist3d_numba_seq",
    "hist3d_numba_seq_weight",
    "histnd_numba_seq",
    "histogram",
    "histogram2d",
    "interpret_bintime",
    "is_string",
    "log_x",
    "memmapped_arange",
    "mkdir_p",
    "nchars_in_int_value",
    "njit",
    "optimal_bin_time",
    "pds_detection_level",
    "pds_probability",
    "prange",
    "print_log_to_stderr",
    "r_det",
    "r_in",
    "scratch_file_name",
    "set_log_level",
    "set_up_logging",
    "show_progress",
    "show_warnings_as_log_messages",
    "touch",
    "z2_n_detection_level",
    "z2_n_probability",
]


@functools.cache
def _pint_get_model():
    """Get the ``get_model`` function of PINT, or None if PINT cannot be imported.

    PINT is slow to import, and few commands need it: import it only at the
    first use.
    """
    try:
        from pint.models import get_model
    except (ImportError, urllib.error.URLError):
        return None
    return get_model


def __getattr__(name):
    """Import PINT when some code asks for ``HAS_PINT`` or ``get_model``, not before."""
    if name == "get_model":
        return _pint_get_model()
    if name == "HAS_PINT":
        return _pint_get_model() is not None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None

HENDRICS_STAR_VALUE = "**" if os.name != "nt" else "XX"

DEFAULT_PARSER_ARGS = {}
DEFAULT_PARSER_ARGS["loglevel"] = dict(
    args=["--loglevel"],
    kwargs=dict(
        help=(
            "use given logging level (one between INFO, "
            "WARNING, ERROR, CRITICAL, DEBUG; "
            "default:WARNING)"
        ),
        default="WARNING",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        metavar="LOGLEVEL",
    ),
)
DEFAULT_PARSER_ARGS["nproc"] = dict(
    args=["--nproc"],
    kwargs=dict(help=("Number of processors to use"), default=1, type=int),
)
DEFAULT_PARSER_ARGS["debug"] = dict(
    args=["--debug"],
    kwargs=dict(help=("set DEBUG logging level"), default=False, action="store_true"),
)
DEFAULT_PARSER_ARGS["colormap"] = dict(
    args=["--colormap"],
    kwargs=dict(
        help=("Change the color map of the image. Any matplotlib colormap is valid"),
        default="cubehelix",
        type=str,
    ),
)
DEFAULT_PARSER_ARGS["dynprofnorm"] = dict(
    args=["--norm"],
    kwargs=dict(
        help=(
            "Normalization for the dynamical phase plot. Can be:\n"
            "  'to1' (each profile normalized from 0 to 1);\n"
            "  'std' (subtract the mean and divide by the standard "
            "deviation);\n"
            "  'sub' (just subtract the mean of each profile);\n"
            "  'ratios' (divide by the average profile, to highlight "
            "changes).\n"
            "Prepending 'median' to any of those options uses the median "
            "in place of the mean. Appending '_smooth' smooths the 2d "
            "array with a Gaussian filter.\n"
            "E.g. mediansub_smooth subtracts the median and smooths the "
            "image. "
            "Default None"
        ),
        default=None,
        type=str,
    ),
)
DEFAULT_PARSER_ARGS["bintime"] = dict(
    args=["-b", "--bintime"],
    kwargs=dict(help="Bin time", type=np.longdouble, default=1),
)
DEFAULT_PARSER_ARGS["energies"] = dict(
    args=["-e", "--energy-interval"],
    kwargs=dict(
        help="Energy interval used for filtering",
        nargs=2,
        type=float,
        default=None,
    ),
)
DEFAULT_PARSER_ARGS["pi"] = dict(
    args=["--pi-interval"],
    kwargs=dict(
        help="PI interval used for filtering",
        nargs=2,
        type=int,
        default=[-1, -1],
    ),
)
DEFAULT_PARSER_ARGS["deorbit"] = dict(
    args=["-p", "--deorbit-par"],
    kwargs=dict(
        help=("Deorbit data with this parameter file (requires PINT installed)"),
        default=None,
        type=str,
    ),
)
DEFAULT_PARSER_ARGS["output"] = dict(
    args=["-o", "--outfile"],
    kwargs=dict(help="Output file", default=None, type=str),
)
DEFAULT_PARSER_ARGS["usepi"] = dict(
    args=["--use-pi"],
    kwargs=dict(
        help="Use the PI channel instead of energies",
        default=False,
        action="store_true",
    ),
)
DEFAULT_PARSER_ARGS["test"] = dict(
    args=["--test"],
    kwargs=dict(help="Only used for tests", default=False, action="store_true"),
)
DEFAULT_PARSER_ARGS["pepoch"] = dict(
    args=["--pepoch"],
    kwargs=dict(
        type=float,
        required=False,
        help="Reference epoch for timing parameters (MJD)",
        default=None,
    ),
)


def r_in(td, r_0):
    """Calculate incident countrate given dead time and detected countrate."""
    tau = 1 / r_0
    return 1.0 / (tau - td)


def r_det(td, r_i):
    """Calculate detected countrate given dead time and incident countrate."""
    tau = 1 / r_i
    return 1.0 / (tau + td)


def common_name(str1, str2, default="common"):
    """Strip two strings of the letters not in common.

    Filenames must be of same length and only differ by a few letters.

    Parameters
    ----------
    str1 : str
    str2 : str

    Returns
    -------
    common_str : str
        A string containing the parts of the two names in common

    Other Parameters
    ----------------
    default : str
        The string to return if common_str is empty

    Examples
    --------
    >>> common_name('strAfpma', 'strBfpmb')
    'strfpm'
    >>> common_name('strAfpma', 'strBfpmba')
    'common'
    >>> common_name('asdfg', 'qwerr')
    'common'
    >>> common_name('A_3-50_A.nc', 'B_3-50_B.nc')
    '3-50'
    >>> # Stripping the HENDRICS suffixes can change the relative lengths
    >>> common_name('bbbbbb.nc', 'aaa_ev.nc')
    'common'
    """
    # Extract the HEN root of the name (in case they're event files) *before*
    # comparing the lengths: stripping the suffixes can make two equally long
    # names differ in length, and vice versa.
    str1 = hen_root(str1)
    str2 = hen_root(str2)
    if not len(str1) == len(str2):
        return default
    common_str = ""
    for i, letter in enumerate(str1):
        if str2[i] == letter:
            common_str += letter
    # Remove leading and trailing underscores and dashes
    common_str = common_str.rstrip("_").rstrip("-")
    common_str = common_str.lstrip("_").lstrip("-")
    if common_str == "":
        common_str = default
    # log.debug('common_name: %s %s -> %s', str1, str2, common_str)
    return common_str


def hen_root(filename):
    """Return the root file name (without _ev, _lc, etc.).

    Parameters
    ----------
    filename : str

    Examples
    --------
    >>> fname = "blabla_ev_calib.nc"
    >>> hen_root(fname)
    'blabla'
    >>> fname = "blablu_ev_bli.fits.gz"
    >>> hen_root(fname)
    'blablu_ev_bli'
    >>> fname = "blablu_ev_lc.nc"
    >>> hen_root(fname)
    'blablu'
    >>> fname = "blablu_lc_asrd_ev_lc.nc"
    >>> hen_root(fname)
    'blablu_lc_asrd'
    """
    fname, _ = splitext_improved(filename)
    todo = True
    while todo:
        todo = False
        for ending in ["_ev", "_lc", "_pds", "_cpds", "_calib"]:
            if fname.endswith(ending):
                fname = fname[: -len(ending)]
                todo = True

    return fname


def simple_orbit_fun_from_parfile(
    mjdstart, mjdstop, parfile, ntimes=1000, ephem="DE421", invert=False
):
    """Get a correction for orbital motion from pulsar parameter file.

    Parameters
    ----------
    mjdstart, mjdstop : float
        Start and end of the time interval where we want the orbital solution
    parfile : str
        Any parameter file understood by PINT (Tempo or Tempo2 format)

    Other Parameters
    ----------------
    ntimes : int
        Number of time intervals to use for interpolation. Default 1000
    invert : bool
        Invert the solution (e.g. to apply an orbital model instead of
        subtracting it)

    Returns
    -------
    correction_mjd : function
        Function that accepts times in MJDs and returns the deorbited times.

    .. deprecated:: 9.0
        The precision depends on ``ntimes``. Use :func:`deorbit_events` instead.
    """
    warnings.warn(
        "simple_orbit_fun_from_parfile is deprecated; use deorbit_events instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    get_model = _pint_get_model()
    if get_model is None:
        raise ImportError(
            "You need the optional dependency PINT to use this "
            "functionality: github.com/nanograv/pint"
        )

    from scipy.interpolate import interp1d
    from stingray.pulse.pulsar import load_and_prepare_TOAs

    from astropy import units

    mjds = np.linspace(mjdstart, mjdstop, ntimes)
    toalist = load_and_prepare_TOAs(mjds, ephem=ephem)
    m = get_model(parfile)
    delays = m.delay(toalist)
    if invert:
        delays = -delays

    correction = interp1d(
        mjds,
        (toalist.table["tdbld"] * units.d - delays).to(units.d).value,
        fill_value="extrapolate",
    )

    return correction


def _orbit_size(model):
    """Orbital period (s), projected semi-major axis (light-seconds) and eccentricity.

    ``model`` is a PINT timing model. Returns None if it has no orbit.
    """
    if getattr(model, "PB", None) is not None and model.PB.value:
        period = float(model.PB.value) * 86400
    elif getattr(model, "FB0", None) is not None and model.FB0.value:
        period = 1 / float(model.FB0.value)
    else:
        return None

    def value(name):
        return float(getattr(getattr(model, name, None), "value", None) or 0)

    ecc = max(value("ECC"), np.hypot(value("EPS1"), value("EPS2")))
    return period, abs(value("A1")), min(ecc, 0.99)


def _orbital_delay_fun(model, tstart, tstop, mjdref, ephem="DE421", precision=1e-7):
    """Function that gives the orbital delay, in seconds, at a given time of arrival.

    PINT is slow for many photons, so we calculate the delay at regular intervals, and draw a
    smooth curve (a cubic spline) through these points. We choose the interval from the size of
    the orbit, and then check the curve halfway between the points.

    Parameters
    ----------
    model : `pint.models.TimingModel`
        Timing model with an orbit
    tstart, tstop : float
        First and last time needed, in seconds from ``mjdref``
    mjdref : float
        Reference MJD of the times

    Other Parameters
    ----------------
    ephem : str
        Solar system ephemeris
    precision : float
        The maximum error on the delay, in seconds
    """
    from scipy.interpolate import CubicSpline
    from stingray.pulse.pulsar import load_and_prepare_TOAs

    period, asini, ecc = _orbit_size(model)

    def pint_delay(times):
        toas = load_and_prepare_TOAs(times / 86400 + float(mjdref), ephem=ephem)
        return np.asarray(model.delay(toas).to_value("s"), dtype=float)

    # The times with and without the orbit differ by the delay.
    margin = 10 + 3 * asini
    tstart, tstop = float(tstart) - margin, float(tstop) + margin

    # The error of a spline through a sinusoid is A (2 pi step / period)^4 * 5 / 384.
    # Close to periastron, eccentric orbits are faster.
    step = (0.3 * precision * 384 / 5 / max(asini, 1e-6)) ** 0.25 * period / (2 * np.pi)
    step *= (1 - ecc) ** 1.5
    ntimes = max(100, int((tstop - tstart) / step) + 2)

    for _ in range(4):
        times = np.linspace(tstart, tstop, ntimes)
        log.info(f"Interpolating orbital solution with {ntimes} points")
        delay_fun = CubicSpline(times, pint_delay(times))
        halfway = (times[1:] + times[:-1]) / 2
        halfway = halfway[:: max(1, halfway.size // 1000)]
        error = np.max(np.abs(delay_fun(halfway) - pint_delay(halfway)))
        if error <= precision:
            break
        ntimes *= 2
    else:
        warnings.warn(f"The orbital delays are only precise to {error:.1g} s")

    return delay_fun


def deorbit_events(events, parameter_file=None, invert=False, ephem=None):
    """Refer arrival times to the center of mass of binary system.

    The orbital delays are precise to about 0.1 microseconds.

    Parameters
    ----------
    events : `stingray.events.EventList` object
        The event list
    parameter_file : str
        The parameter file, in Tempo-compatible format, containing
        the orbital solution (e.g. a BT model)

    Other Parameters
    ----------------
    invert : bool
        Do the opposite: from the times in the binary system to the times of arrival.
    ephem : str
        Solar system ephemeris. By default, the one of the event list, or DE421.
    """
    events = copy.deepcopy(events)
    if parameter_file is None:
        warnings.warn("No parameter file specified for deorbit. Returning unaltered event list")
        return events
    if not os.path.exists(parameter_file):
        raise FileNotFoundError(f"Parameter file {parameter_file} does not exist")

    if events.mjdref < 33282.0:
        raise ValueError("MJDREF is very low (<01-01-1950), this is unsupported.")

    get_model = _pint_get_model()
    if get_model is None:
        raise ImportError(
            "You need the optional dependency PINT to use this "
            "functionality: github.com/nanograv/pint"
        )

    model = get_model(parameter_file)
    if _orbit_size(model) is None:
        warnings.warn(f"There is no orbit in {parameter_file}. Returning unaltered event list")
        return events

    if ephem is None and hasattr(events, "ephem") and events.ephem is not None:
        ephem = events.ephem
        log.info(f"Using default ephemeris: {ephem}")

    elif ephem is None:
        ephem = "DE421"

    delay_fun = _orbital_delay_fun(
        model,
        min(np.min(events.time), np.min(events.gti)),
        max(np.max(events.time), np.max(events.gti)),
        events.mjdref,
        ephem=ephem,
    )

    def correct(times):
        # Subtract the delay in seconds: MJDs in double precision only resolve 0.6 microseconds.
        if not invert:
            return times - delay_fun(np.asarray(times, dtype=float))
        # The delay is known at the time of arrival, which is what we are looking for:
        # start from the time of emission, and repeat until it does not change.
        arrival = np.asarray(times, dtype=float)
        for _ in range(50):
            previous = arrival
            arrival = times + delay_fun(np.asarray(previous, dtype=float))
            if np.max(np.abs(arrival - previous)) < 1e-9:
                break
        return arrival

    events.time = correct(events.time)
    events.gti = correct(events.gti)
    return events


def _add_default_args(parser, list_of_args):
    for key in list_of_args:
        arg = DEFAULT_PARSER_ARGS[key]
        a = arg["args"]
        k = arg["kwargs"]
        parser.add_argument(*a, **k)

    return parser


def set_log_level(level):
    """Choose which messages are printed, from both HENDRICS and Stingray.

    Parameters
    ----------
    level : str or int
        The lowest level of the messages to print, e.g. ``"INFO"``
    """
    log.setLevel(level)
    # Stingray has its own logger
    setup_logger().setLevel(level)


def _show_warning(message, category, filename, lineno, file=None, line=None):
    """Show a warning as a log message.

    The arguments are those of ``warnings.showwarning``.
    """
    path = Path(filename)
    log.warning(str(message), extra={"origin": f"{path.parent.name}.{path.stem}"})
    log.debug(f"{category.__name__} from {filename}, line {lineno}")


def show_warnings_as_log_messages():
    """Print each warning in a single line, only if the log level allows it.

    Do nothing if something else, such as ``warnings.catch_warnings(record=True)`` or
    pytest, is already treating the warnings in a special way.
    """
    # This is the function that Astropy uses, when nobody else changed it
    if warnings.showwarning == getattr(log, "_showwarning", None):
        warnings.showwarning = _show_warning


class _StderrHandler(AstropyStreamHandler):
    """Like the handler of Astropy, but print all messages to the standard error.

    Astropy prints INFO and DEBUG to the standard output, together with the
    results.
    """

    def emit(self, record):
        """Print a message."""
        with contextlib.redirect_stdout(sys.stderr):
            super().emit(record)


def print_log_to_stderr():
    """Keep the log messages apart from the results, that go to the standard output."""
    for handler in list(log.handlers):
        if type(handler) is AstropyStreamHandler:
            log.removeHandler(handler)
            log.addHandler(_StderrHandler())


def set_up_logging(args):
    """Set the log level from the options of a command, and use it for the warnings too.

    Parameters
    ----------
    args : argparse.Namespace
        The options, including ``loglevel`` and ``debug``. If ``debug`` is True,
        ``loglevel`` becomes ``"DEBUG"``
    """
    if args.debug:
        args.loglevel = "DEBUG"
    set_log_level(args.loglevel)
    show_warnings_as_log_messages()
    print_log_to_stderr()


def check_negative_numbers_in_args(args):
    """If there are negative numbers in args, prepend a space.

    Examples
    --------
    >>> args = ['events.nc', '-f', '103', '--fdot', '-2e-10']
    >>> newargs = check_negative_numbers_in_args(args)
    >>> assert args[:4] == newargs[:4]
    >>> assert newargs[4] == ' -2e-10'
    """
    if args is None:
        args = sys.argv[1:]
    newargs = []
    for arg in args:
        arg = str(arg)
        try:
            # Has to be a number, has to be negative
            assert -float(arg) > 0
        except (ValueError, AssertionError):
            newargs.append(arg)
            continue

        newargs.append(" " + arg)

    return newargs


def interpret_bintime(bintime):
    """If bin time is negative, interpret as power of two.

    Examples
    --------
    >>> assert interpret_bintime(2) == 2
    >>> assert interpret_bintime(-2) == 0.25
    >>> interpret_bintime(0)
    Traceback (most recent call last):
        ...
    ValueError: Bin time cannot be = 0
    """
    if bintime < 0:
        return 2**bintime
    elif bintime > 0:
        return bintime
    raise ValueError("Bin time cannot be = 0")


def get_bin_edges(a, bins):
    """Edges of ``bins`` equal bins going from the minimum to the maximum of an array.

    Examples
    --------
    >>> array = np.array([0., 10.])
    >>> bins = 2
    >>> assert np.allclose(get_bin_edges(array, bins), [0, 5, 10])
    """
    return np.linspace(np.min(a), np.max(a), bins + 1)


def _as_float_array(a):
    """Convert to a 1D float64 array, without copying if it already is one."""
    return np.asarray(a, dtype=np.float64).ravel()


def _histogram_like_numba(a, bins, ranges, weights=None):
    """Compute a 1D histogram with NumPy, with the same results as the Numba one.

    Used when Numba is not installed. The bin of each value is computed with the
    same arithmetic as
    :func:`stingray.utils.hist1d_numba_seq`, values on the upper edge of the range are
    excluded (unlike :func:`numpy.histogram`), and the weights are added in the same
    order, so the results are identical.

    Parameters
    ----------
    a : array-like
        Input values
    bins : int
        Number of bins
    ranges : (float, float)
        Lower and upper edge of the histogram

    Other Parameters
    ----------------
    weights : array-like, optional
        Weight of each value

    Returns
    -------
    hist : `np.ndarray`
        Histogram (float64)
    """
    lo, hi = ranges
    index = (np.asarray(a, dtype=np.float64).ravel() - lo) * (1 / ((hi - lo) / bins))
    good = (index >= 0) & (index < bins)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).ravel()[good]
    hist = np.bincount(index[good].astype(np.int64), weights=weights, minlength=bins)
    return hist.astype(np.float64)


def _histogram2d_like_numba(x, y, bins, ranges, weights=None):
    """Compute a 2D histogram with NumPy, with the same results as the Numba one.

    Used when Numba is not installed. As :func:`stingray.utils.hist2d_numba_seq`: same bin arithmetic,
    values on the upper edge of either range excluded (unlike
    :func:`numpy.histogram2d`), and the same output types.

    Parameters
    ----------
    x, y : array-like
        Values along the first and second axis
    bins : (int, int)
        Number of bins along each axis
    ranges : [[float, float], [float, float]]
        Lower and upper edges along each axis

    Other Parameters
    ----------------
    weights : array-like, optional
        Weight of each value

    Returns
    -------
    hist : `np.ndarray`
        Histogram of shape ``bins``: unsigned 64-bit integers if unweighted, float64
        if weighted
    """
    (xlo, xhi), (ylo, yhi) = ranges
    nx, ny = bins
    i = (np.asarray(x, dtype=np.float64).ravel() - xlo) * (1 / ((xhi - xlo) / nx))
    j = (np.asarray(y, dtype=np.float64).ravel() - ylo) * (1 / ((yhi - ylo) / ny))
    good = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    flat_index = i[good].astype(np.int64) * ny + j[good].astype(np.int64)
    if weights is None:
        hist = np.bincount(flat_index, minlength=nx * ny).astype(np.uint64)
    else:
        weights = np.asarray(weights, dtype=np.float64).ravel()[good]
        hist = np.bincount(flat_index, weights=weights, minlength=nx * ny)
    return hist.reshape(nx, ny)


def histogram2d(x, y, bins, ranges=None, weights=None, use_gpu=False, **kwargs):
    """Compute a 2D histogram, returning only the histogram values.

    On the CPU, this is :func:`stingray.utils.histogram2d`. Values equal to the upper
    edge of the range are excluded (unlike in :func:`numpy.histogram2d`), with or without
    Numba and on the GPU.

    Parameters
    ----------
    x, y : array-like
        Values along the first and second axis
    bins : (int, int)
        Number of bins along each axis
    ranges : [[float, float], [float, float]]
        Lower and upper edges along each axis. Can also be called ``range``

    Other Parameters
    ----------------
    weights : array-like, optional
        Weight of each value
    use_gpu : bool, default False
        Compute the histogram on the GPU with :func:`hendrics.gpu.histogram2d_gpu`.
        Requires CuPy and a CUDA device.
    use_memmap, tmp
        Passed to :func:`stingray.utils.histogram2d`, ignored without Numba or on the GPU.

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> weights = np.random.uniform(0, 1, 100)
    >>> args = {"bins": (5, 5), "range": [[0., 1.], [2., 3.]]}
    >>> H, _, _ = np.histogram2d(x, y, weights=weights, **args)
    >>> assert np.allclose(H, histogram2d(x, y, weights=weights, **args))
    """
    ranges = kwargs.pop("range", ranges)
    if use_gpu:
        return histogram2d_gpu(x, y, bins, ranges, weights=weights)
    if not HAS_NUMBA:
        return _histogram2d_like_numba(x, y, bins, ranges, weights=weights)
    return stingray_histogram2d(
        _as_float_array(x), _as_float_array(y), bins=bins, range=ranges, weights=weights, **kwargs
    )


def histogram(a, bins, ranges=None, weights=None, use_gpu=False, **kwargs):
    """Compute a 1D histogram, returning only the histogram values.

    On the CPU, this is :func:`stingray.utils.histogram`. Values equal to the upper edge
    of the range are excluded (unlike in :func:`numpy.histogram`), with or without Numba
    and on the GPU.

    Parameters
    ----------
    a : array-like
        Input values
    bins : int
        Number of bins
    ranges : (float, float)
        Lower and upper edge of the histogram. Can also be called ``range``

    Other Parameters
    ----------------
    weights : array-like, optional
        Weight of each value
    use_gpu : bool, default False
        Compute the histogram on the GPU with :func:`hendrics.gpu.histogram_gpu`.
        Requires CuPy and a CUDA device.
    use_memmap, tmp
        Passed to :func:`stingray.utils.histogram`, ignored without Numba or on the GPU.

    Returns
    -------
    hist : `np.ndarray`
        Histogram (always float64)

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> weights = np.random.uniform(0, 1, 100)
    >>> H, _ = np.histogram(x, bins=5, range=[0., 1.], weights=weights)
    >>> assert np.allclose(H, histogram(x, weights=weights, bins=5, range=[0., 1.]))
    """
    ranges = kwargs.pop("range", ranges)
    if use_gpu:
        return histogram_gpu(a, bins, ranges, weights=weights)
    if not HAS_NUMBA:
        return _histogram_like_numba(a, bins, ranges, weights=weights)
    # Some versions of Stingray count using the type of the input: with 32-bit numbers, a
    # bin would stop counting at 2**24 events. Others return integers, that would be
    # rounded when smoothing or subtracting the mean.
    hist = stingray_histogram(
        _as_float_array(a), bins=bins, range=ranges, weights=weights, **kwargs
    )
    return hist.astype(np.float64, copy=False)


def touch(fname):
    """Mimic the same shell command.

    Examples
    --------
    >>> touch('bububu')
    >>> assert os.path.exists('bububu')
    >>> os.unlink('bububu')
    """
    Path(fname).touch()


def log_x(a, base):
    # Logb x = Loga x/Loga b
    return np.log(a) / np.log(base)


def get_list_of_small_powers(maxno=100000000000):
    powers_of_two = 2 ** np.arange(0, np.ceil(np.log2(maxno)))
    powers_of_three = 3 ** np.arange(0, np.ceil(log_x(maxno, 3)))
    powers_of_five = 5 ** np.arange(0, np.ceil(log_x(maxno, 5)))
    list_of_powers = []
    for p2 in powers_of_two:
        for p3 in powers_of_three:
            for p5 in powers_of_five:
                newno = p2 * p3 * p5
                if newno > maxno:
                    break
                list_of_powers.append(p2 * p3 * p5)
    return sorted(list_of_powers)


def adjust_dt_for_power_of_two(dt, length, strict=False):
    """
    Examples
    --------
    >>> length, dt = 10, 0.1
    >>> # There are 100 bins there. I want them to be 128.
    >>> new_dt = adjust_dt_for_power_of_two(dt, length)
    INFO: ...
    INFO: ...
    >>> assert np.isclose(new_dt, 0.078125)
    >>> assert length / new_dt == 128
    >>> length, dt = 6.5, 0.1
    >>> # There are 100 bins there. I want them to be 128.
    >>> new_dt = adjust_dt_for_power_of_two(dt, length)
    INFO: ...
    INFO: Too many ...
    INFO: ...
    >>> assert length / new_dt == 72
    """
    log.info("Adjusting bin time to closest power of 2 of bins.")
    nbin = length / dt
    closest_to_pow2 = 2 ** np.ceil(np.log2(nbin))
    if closest_to_pow2 > 1.5 * nbin and not strict:
        log.info("Too many bins: using powers of 2, 3, and 5.")
        return adjust_dt_for_small_power(dt, length)
    new_dt = length / closest_to_pow2
    log.info(f"New bin time: {new_dt} (nbin {nbin} -> {closest_to_pow2})")
    return new_dt


def adjust_dt_for_small_power(dt, length):
    """
    Examples
    --------
    >>> length, dt = 9.9, 0.1
    >>> # There are 99 bins there. I want them to be 100 (2**2 * 5**2).
    >>> new_dt = adjust_dt_for_small_power(dt, length)
    INFO:...
    >>> assert np.isclose(new_dt, 0.099)
    >>> assert np.isclose(length / new_dt, 100)
    """
    nbin = length / dt
    losp = get_list_of_small_powers(2 * nbin)
    nbin_new = np.searchsorted(losp, nbin)
    if losp[nbin_new] < nbin:
        nbin_new += 1

    new_dt = length / losp[nbin_new]
    log.info(f"New bin time: {new_dt} (nbin {nbin} -> {losp[nbin_new]})")
    return new_dt


_SCRATCH_DIR = None


def scratch_file_name(suffix=".npy"):
    """Get the name of a new, empty scratch file.

    The file goes into a single directory, created the first time this
    function is called and deleted when the interpreter exits. Scratch
    files here back memory-mapped arrays that get handed out to the caller,
    sometimes as views; there is no point in the code at which an
    individual one is provably safe to delete, so they all go away together
    at the end of the process.
    """
    global _SCRATCH_DIR

    if _SCRATCH_DIR is None:
        _SCRATCH_DIR = tempfile.mkdtemp(prefix="hendrics_")
        atexit.register(shutil.rmtree, _SCRATCH_DIR, True)

    file_descriptor, fname = tempfile.mkstemp(suffix=suffix, dir=_SCRATCH_DIR)
    os.close(file_descriptor)
    return fname


def memmapped_arange(i0, i1, istep, fname=None, nbin_threshold=10**7, dtype=float):
    """Arange plus memory mapping.

    Examples
    --------
    >>> i0, i1, istep = 0, 10, 1e-2
    >>> assert np.allclose(np.arange(i0, i1, istep), memmapped_arange(i0, i1, istep))
    >>> i0, i1, istep = 0, 10, 1e-7
    >>> assert np.allclose(np.arange(i0, i1, istep), memmapped_arange(i0, i1, istep))
    """
    chunklen = 10**6
    Nbins = int(np.ceil((i1 - i0) / istep))
    if Nbins < nbin_threshold:
        return np.arange(i0, i1, istep)
    if fname is None:
        fname = scratch_file_name()

    hist_arr = np.lib.format.open_memmap(fname, mode="w+", dtype=dtype, shape=(Nbins,))

    for start in range(0, Nbins, chunklen):
        stop = min(start + chunklen, Nbins)
        hist_arr[start:stop] = i0 + np.arange(start, stop) * istep

    return hist_arr


def nchars_in_int_value(value):
    """Number of characters to write an integer number.

    Examples
    --------
    >>> assert nchars_in_int_value(2) == 1
    >>> assert nchars_in_int_value(1356) == 4
    >>> assert nchars_in_int_value(9999) == 4
    >>> assert nchars_in_int_value(10000) == 5
    """
    #  "+1" because, e.g., 10000 would return 4
    return int(np.ceil(np.log10(value + 1)))


def find_peaks_in_image(image, n=5, rough=False, **kwargs):
    """

    Parameters
    ----------
    image : :class:`np.array`
        An image

    Other Parameters
    ----------------
    n: int
        Number of best peaks to find
    kwargs: dict
        Additional parameters to be passed to skimage

    Returns
    -------
    idxs : list of tuples
        List of indices of the maxima

    Examples
    --------
    >>> image = np.random.normal(0, 0.01, (10, 10))
    >>> image[5, 5] = 2
    >>> image[7, 2] = 1
    >>> image[8, 1] = 3
    >>> idxs = find_peaks_in_image(image, n=2)
    >>> assert np.allclose(idxs, [(8, 1), (5, 5)])
    >>> idxs = find_peaks_in_image(image, n=2, rough=True)
    >>> assert np.allclose(idxs, [(8, 1), (5, 5)])
    """
    if not HAS_SKIMAGE or rough:
        best_cands = [
            np.unravel_index(idx, image.shape) for idx in np.argpartition(image.flatten(), -n)[-n:]
        ]
        __best_stats = [image[bci] for bci in best_cands]
        best_cands = np.asarray(best_cands)[np.argsort(__best_stats)][::-1]
        return best_cands

    from skimage.feature import peak_local_max

    # By default, ``skimage`` ignores the peaks on the edge of the image. But the best
    # candidate of a search can be there
    kwargs.setdefault("exclude_border", False)
    return peak_local_max(image, num_peaks=n, **kwargs)


def force_iterable(val):
    """Force a number to become an array with one element.

    Arrays are preserved.

    Examples
    --------
    >>> val = 5.
    >>> assert force_iterable(val)[0] == val
    >>> val = None
    >>> assert force_iterable(val) is None
    >>> val = np.array([5., 5])
    >>> assert np.all(force_iterable(val) == val)
    """
    if val is None:
        return val

    if not isinstance(val, Iterable):
        return np.array([val])

    return np.asarray(val)


def normalize_dyn_profile(dynprof, norm):
    """Normalize a dynamical profile (e.g. a phaseogram).

    Parameters
    ----------
    dynprof : np.ndarray
        The dynamical profile has to be a 2d array structured as:
        `dynprof = [profile0, profile1, profile2, ...]`
        where each `profileX` is a pulse profile.
    norm : str
        The chosen normalization. If it ends with `_smooth`, a
        simple Gaussian smoothing is applied to the image.
        Besides the smoothing string, the options are:
        1. to1: make each profile normalized between 0 and 1
        2. std: subtract the mean and divide by standard deviation
            in each row
        3. ratios: divide by the average profile (particularly
            useful in energy vs phase plots)
        4. mediansub, meansub: just subtract the median or the mean
            from each profile
        5. mediannorm, meannorm: subtract the median or the norm
            and divide by it to get fractional amplitude

    Examples
    --------
    >>> hist = [[1, 2], [2, 3], [3, 4]]
    >>> hnorm = normalize_dyn_profile(hist, "meansub")
    >>> assert np.allclose(hnorm[0], [-0.5, 0.5])
    >>> hnorm = normalize_dyn_profile(hist, "meannorm")
    >>> assert np.allclose(hnorm[0], [-1/3, 1/3])
    >>> hnorm = normalize_dyn_profile(hist, "ratios")
    >>> assert np.allclose(hnorm[1], [1, 1])
    """
    dynprof = np.array(dynprof, dtype=float)

    if norm is None:
        norm = ""

    if norm.endswith("_smooth"):
        from scipy.ndimage import gaussian_filter

        dynprof = gaussian_filter(dynprof, 1, mode=("constant", "wrap"))
        norm = norm.replace("_smooth", "")

    if norm.startswith("median"):
        y_mean = np.median(dynprof, axis=1)
        prof_mean = np.median(dynprof, axis=0)
        norm = norm.replace("median", "")
    else:
        y_mean = np.mean(dynprof, axis=1)
        prof_mean = np.mean(dynprof, axis=0)
        norm = norm.replace("mean", "")

    if "ratios" in norm:
        dynprof /= prof_mean[np.newaxis, :]
        norm = norm.replace("ratios", "")
        y_mean = np.mean(dynprof, axis=1)

    y_min = np.min(dynprof, axis=1)
    y_max = np.max(dynprof, axis=1)
    y_std = np.std(np.diff(dynprof, axis=0)) / np.sqrt(2)

    if norm in ("", "none"):
        pass
    elif norm == "to1":
        dynprof -= y_min[:, np.newaxis]
        dynprof /= (y_max - y_min)[:, np.newaxis]
    elif norm == "std":
        dynprof -= y_mean[:, np.newaxis]
        dynprof /= y_std
    elif norm == "sub":
        dynprof -= y_mean[:, np.newaxis]
    elif norm == "norm":
        dynprof -= y_mean[:, np.newaxis]
        dynprof /= y_mean[:, np.newaxis]
    else:
        warnings.warn(f"Profile normalization {norm} not known. Using default")
    return dynprof


def get_file_extension(fname):
    """Get the file extension, including (if any) the compression format.

    Examples
    --------
    >>> get_file_extension('bu.p')
    '.p'
    >>> get_file_extension('bu.nc')
    '.nc'
    >>> get_file_extension('bu.evt.Z')
    '.evt.Z'
    >>> get_file_extension('bu.ecsv')
    '.ecsv'
    >>> get_file_extension('bu.fits.Gz')
    '.fits.Gz'
    """
    if not isinstance(fname, Path):
        fname = Path(fname)
    ext = fname.suffix
    if ext.lower() in [".gz", ".bz", ".z", ".bz2"]:
        ext = "".join(fname.suffixes[-2:])
    return ext


def splitext_improved(fname):
    """Get the file name and extension, including compression format.

    Examples
    --------
    >>> splitext_improved('bu.p')
    ('bu', '.p')
    >>> splitext_improved('bu.nc')
    ('bu', '.nc')
    >>> splitext_improved('bu.evt.Z')
    ('bu', '.evt.Z')
    >>> splitext_improved('bu.ecsv')
    ('bu', '.ecsv')
    >>> splitext_improved('bu.fits.Gz')
    ('bu', '.fits.Gz')
    >>> path = splitext_improved(Path('bu.fits.Gz'))
    >>> assert str(path[0]) == 'bu'
    >>> assert path[1] == '.fits.Gz'
    """
    is_path = isinstance(fname, Path)
    ext = get_file_extension(fname)
    root = str(fname).removesuffix(ext)
    if is_path:
        root = Path(root)
    return root, ext


def get_file_format(fname):
    """Decide the file format of the file.

    Examples
    --------
    >>> get_file_format('bu.p')
    'pickle'
    >>> get_file_format('bu.nc')
    'nc'
    >>> get_file_format('bu.evt')
    'ogip'
    >>> get_file_format('bu.ecsv')
    'ascii.ecsv'
    >>> get_file_format('bu.fits.gz')
    'ogip'
    >>> # The extension is matched case-insensitively...
    >>> get_file_format('bu.FITS')
    'ogip'
    >>> # ...and a compression suffix does not change the format underneath
    >>> get_file_format('bu.evt.Z')
    'ogip'
    >>> get_file_format('bu.fits.bz2')
    'ogip'
    >>> get_file_format('bu.pdfghj')
    Traceback (most recent call last):
        ...
    RuntimeError: File format pdfghj not recognized
    """
    ext = get_file_extension(fname).lower()

    # The compression format does not change the format underneath it: strip it
    # so that, e.g., bu.evt.Z is treated exactly like bu.evt
    for compression in (".gz", ".bz2", ".bz", ".z"):
        if ext.endswith(compression):
            ext = ext.removesuffix(compression)
            break

    if ext in [".p", ".pickle"]:
        return "pickle"

    if ext == ".nc":
        return "nc"

    if ext in [".evt", ".fits"]:
        return "ogip"

    # For the rest of formats, use Astropy. Astropy's identifiers match the
    # extension case-sensitively, so hand them a lower-cased name.
    fmts = identify_format("write", Table, str(fname).lower(), None, [], {})
    if len(fmts) > 0:
        return fmts[0]

    raise RuntimeError(f"File format {ext[1:]} not recognized")
