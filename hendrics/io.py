# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Functions to perform input/output operations."""

from __future__ import annotations

import copy
import glob
import importlib
import os
import os.path
import pickle
import shutil
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from stingray.base import StingrayObject, StingrayTimeseries
from stingray.crossspectrum import AveragedCrossspectrum, Crossspectrum
from stingray.events import EventList
from stingray.io import (
    TIME_LIKE_ATTRS,
    from_portable_table,
    high_precision_keyword_read,
    mkdir_p,
    read_header_key,  # noqa: F401 (kept for scripts that import it from here)
    ref_mjd,  # noqa: F401 (kept for scripts that import it from here)
    to_portable_table,
)
from stingray.lightcurve import Lightcurve
from stingray.powerspectrum import AveragedPowerspectrum, Powerspectrum
from stingray.utils import assign_value_if_none, is_sorted, is_string

from astropy import log
from astropy.logger import AstropyUserWarning
from astropy.table import Table
from hendrics.base import get_file_format, splitext_improved

from . import history
from .base import find_peaks_in_image, hen_root
from .history import HISTORY_KEY

# netCDF4 is optional: it is only needed to read (or write) old .nc products
try:
    import netCDF4 as nc

    HAS_NETCDF = True
except ImportError:
    HAS_NETCDF = False

HEN_FILE_EXTENSION = ".h5"
HAS_H5PY = importlib.util.find_spec("h5py") is not None

PICKLE_WARNING = (
    "Loading a pickle file can run arbitrary code. Only read pickle files that you "
    "produced yourself with HENDRICS or Stingray."
)

try:
    _ = np.complex256
    HAS_C256 = True
except Exception:
    HAS_C256 = False

# netCDF has no 128-bit float (its primitive types stop at ``f8``), so there is
# no ``cpl256`` counterpart to this: a complex256 gets split into its real and
# imaginary parts by ``_save_data_nc`` instead.
cpl128 = np.dtype([("real", np.double), ("imag", np.double)])


class EFPeriodogram:
    def __init__(
        self,
        freq=None,
        stat=None,
        kind=None,
        nbin=None,
        N=None,
        oversample=None,
        M=None,
        pepoch=None,
        mjdref=None,
        peaks=None,
        peak_stat=None,
        best_fits=None,
        fdots=0,
        fddots=0,
        segment_size=1e32,
        filename="",
        parfile=None,
        emin=None,
        emax=None,
        ncounts=None,
        upperlim=None,
        known_freq=np.nan,
        known_fdot=np.nan,
        known_freq_err=0.0,
        known_fdot_err=0.0,
        local_fdot_err=None,
        exposure=None,
    ):
        self.freq = freq
        self.stat = stat
        self.kind = kind
        self.nbin = nbin
        self.oversample = oversample
        self.N = N
        self.peaks = peaks
        self.peak_stat = peak_stat
        self.best_fits = best_fits
        self.fdots = fdots
        self.fddots = fddots
        self.M = M
        self.segment_size = segment_size
        self.filename = filename
        self.parfile = parfile
        self.emin = emin
        self.emax = emax
        self.pepoch = pepoch
        self.mjdref = mjdref
        self.upperlim = upperlim
        self.ncounts = ncounts
        # Total length of the good time intervals, in seconds
        self.exposure = exposure
        # Spin solution expected at ``pepoch`` from a previously known
        # ephemeris, used to charge a targeted search fewer trials than a
        # blind one. NaN when no prior was given.
        self.known_freq = known_freq
        self.known_fdot = known_fdot
        # Their uncertainties (one standard deviation) at ``pepoch``. Every
        # cell inside the uncertainty region is charged the same trials.
        self.known_freq_err = known_freq_err
        self.known_fdot_err = known_fdot_err
        # Uncertainty on the fdot expected in *this* observation. None unless
        # the user declared one: the fdot of an ephemeris is a secular value,
        # and does not predict the fdot measured over a single observation.
        self.local_fdot_err = local_fdot_err

    def find_peaks(self, conflevel=99.0):
        from .base import fold_detection_level, z2_n_detection_level

        ntrial = self.stat.size
        if hasattr(self, "oversample") and self.oversample is not None:
            ntrial /= self.oversample
            ntrial = int(ntrial)

        epsilon = 1 - conflevel / 100
        if self.kind == "Z2n":
            threshold = z2_n_detection_level(
                epsilon=epsilon,
                n=self.N,
                ntrial=ntrial,
                n_summed_spectra=int(self.M),
            )
        else:
            threshold = fold_detection_level(nbin=int(self.nbin), epsilon=epsilon, ntrial=ntrial)

        if len(self.stat.shape) == 1:
            from stingray.pulse.search import search_best_peaks

            best_peaks, best_stat = search_best_peaks(self.freq, self.stat, threshold)
        else:
            best_cands = find_peaks_in_image(self.stat, n=10, threshold_abs=threshold)
            best_peaks = []
            best_stat = []
            for i, idx in enumerate(best_cands):
                f, fdot = (
                    self.freq[idx[0], idx[1]],
                    self.fdots[idx[0], idx[1]],
                )
                best_peaks.append([f, fdot])
                best_stat.append(self.stat[idx[0], idx[1]])
        best_peaks = np.asarray(best_peaks)
        best_stat = np.asarray(best_stat)
        if len(best_peaks) > 0:
            self.peaks = best_peaks
            self.peak_stat = best_stat
        return best_peaks, best_stat


def get_energy_from_events(ev):
    if hasattr(ev, "energy") and ev.energy is not None:
        energy = ev.energy
        elabel = "Energy"
    elif hasattr(ev, "pi") and ev.pi is not None:
        energy = ev.pi
        elabel = "PI"
        ev.energy = energy
    else:
        energy = np.ones_like(ev.time)
        elabel = ""
    return elabel, energy


def filter_energy(ev: EventList, emin: float, emax: float) -> tuple[EventList, str]:
    """Filter event list by energy (or PI)

    If an ``energy`` attribute is present, uses it. Otherwise, it switches
    automatically to ``pi``

    Examples
    --------
    >>> import doctest
    >>> from contextlib import redirect_stderr
    >>> import sys
    >>> time = np.arange(5)
    >>> energy = np.array([0, 0, 30, 4, 1])
    >>> events = EventList(time=time, energy=energy)
    >>> ev_out, elabel = filter_energy(events, 3, None)
    >>> assert np.all(ev_out.time == [2, 3])
    >>> assert elabel == 'Energy'
    >>> events = EventList(time=time, pi=energy)
    >>> with warnings.catch_warnings(record=True) as w:
    ...     ev_out, elabel = filter_energy(events, None, 20)  # doctest: +ELLIPSIS
    >>> assert "No energy information in event list" in str(w[-1].message)
    >>> assert np.all(ev_out.time == [0, 1, 3, 4])
    >>> assert elabel == 'PI'
    >>> events = EventList(time=time, pi=energy)
    >>> ev_out, elabel = filter_energy(events, None, None)  # doctest: +ELLIPSIS
    >>> assert np.all(ev_out.time == time)
    >>> assert elabel == 'PI'
    >>> events = EventList(time=time)
    >>> with redirect_stderr(sys.stdout):
    ...     ev_out, elabel = filter_energy(events, 3, None)  # doctest: +ELLIPSIS
    ERROR:...No Energy or PI...
    >>> assert np.all(ev_out.time == time)
    >>> assert elabel == ''
    """
    times = ev.time

    elabel, energy = get_energy_from_events(ev)
    # For some reason the doctest doesn't work if I don't do this instead
    # of using warnings.warn
    if elabel == "":
        log.error("No Energy or PI information available. No energy filter applied to events")
        return ev, ""

    if emax is None and emin is None:
        return ev, elabel
    # For some reason the doctest doesn't work if I don't do this instead
    # of using warnings.warn
    if elabel.lower() == "pi" and (emax is not None or emin is not None):
        warnings.warn(
            f"No energy information in event list "
            f"while filtering between {emin} and {emax}. "
            f"Definition of events.energy is now based on PI."
        )
    if emin is None:
        emin = np.min(energy) - 1
    if emax is None:
        emax = np.max(energy) + 1

    good = (energy >= emin) & (energy <= emax)
    ev.apply_mask(good, inplace=True)
    # ev.time = times[good]
    # ev.energy = energy[good]
    return ev, elabel


def _get_key(dict_like, key):
    """
    Examples
    --------
    >>> a = dict(b=1)
    >>> assert _get_key(a, 'b') == 1
    >>> _get_key(a, 'c') == ""
    True
    """
    try:
        return dict_like[key]
    except KeyError:
        return ""


# ---- Base function to save NetCDF4 files
def save_as_netcdf(vars, varnames, formats, fname):
    """Save variables in a NetCDF4 file."""
    # Use as a context manager: if writing a variable raises partway through
    # (see the `except Exception: raise` below), the file must still be closed.
    # Otherwise the open, half-written HDF5 handle can be left dangling, and if
    # this path is deleted and recreated by a later call (as HENDRICS test and
    # analysis code routinely do), HDF5's file-open cache can key the new file
    # to the stale handle and corrupt reads of it, up to segfaulting.
    with nc.Dataset(fname, "w", format="NETCDF4") as rootgrp:
        for iv, v in enumerate(vars):
            dims = {}
            dimname = varnames[iv] + "dim"
            dimspec = (varnames[iv] + "dim",)

            if formats[iv] == "c32":
                # netCDF cannot store a 128-bit float, so this low-level writer
                # can only decrease the precision. ``_save_data_nc`` splits
                # complex256 into real and imaginary parts instead, and never
                # gets here.
                warnings.warn("complex256 yet unsupported", AstropyUserWarning)
                formats[iv] = "c16"

            if formats[iv] == "c16":
                v = np.asarray(v)
                # unicode_literals breaks something, I need to specify str.
                if "cpl128" not in rootgrp.cmptypes.keys():
                    complex128_t = rootgrp.createCompoundType(cpl128, "cpl128")
                vcomp = np.empty(v.shape, dtype=cpl128)
                vcomp["real"] = v.real.astype(np.float64)
                vcomp["imag"] = v.imag.astype(np.float64)
                v = vcomp
                formats[iv] = complex128_t

            unsized = False
            try:
                len(v)
            except TypeError:
                unsized = True

            is_array = isinstance(v, Iterable) and formats[iv] != str and not unsized
            if is_array:
                dim = len(v)
                dims[dimname] = dim

                if isinstance(v[0], Iterable):
                    dim = len(v[0])
                    dims[dimname + "_2"] = dim
                    dimspec = (dimname, dimname + "_2")
            else:
                dims[dimname] = 1

            for dimname, dimlen in dims.items():
                rootgrp.createDimension(dimname, dimlen)
            vnc = rootgrp.createVariable(varnames[iv], formats[iv], dimspec)
            if is_array:
                # A one-element array is stored like a scalar. Mark it, so that
                # it is read back as an array.
                vnc.setncattr("hen_is_array", 1)
            try:
                if formats[iv] == str:
                    vnc[0] = v
                else:
                    vnc[:] = v
            except Exception:
                log.error(f"Bad variable: {varnames[iv]}, {formats[iv]}, {dimspec}, {v}")
                raise


def read_from_netcdf(fname):
    """Read from a netCDF4 file."""
    # See the comment in save_as_netcdf: always close the file, even if an
    # unexpected variable/dtype below raises partway through.
    with nc.Dataset(fname) as rootgrp:
        # By default, netCDF4 applies `_FillValue`/`valid_range` masking to integer
        # variables, returning `np.ma.MaskedArray` instead of plain `np.ndarray`.
        # We never write fill values, and masked arrays are not drop-in
        # replacements for ndarrays (e.g. `MaskedArray.tofile` is not implemented).
        rootgrp.set_auto_mask(False)
        out = {}
        for k in rootgrp.variables.keys():
            dum = rootgrp.variables[k]
            values = np.asarray(dum.__array__())
            # Handle special case of complex
            if dum.dtype == cpl128:
                arr = np.empty(values.shape, dtype=np.complex128)
                arr.real = values["real"]
                arr.imag = values["imag"]
                values = arr

            if dum.dtype == str or (dum.size == 1 and "hen_is_array" not in dum.ncattrs()):
                to_save = values[0]
            else:
                to_save = values
            if isinstance(to_save, bytes):
                to_save = to_save.decode()
            if isinstance(to_save, str) and to_save.startswith("__bool__"):
                # Boolean single value. Never eval() it: the file may come
                # from anyone, and eval would run arbitrary code.
                flag = to_save.removeprefix("__bool__")
                if flag not in ("True", "False"):
                    raise ValueError(f"Invalid boolean value for {k} in {fname}")
                to_save = flag == "True"
            # Boolean array
            elif k.startswith("__bool__"):
                to_save = to_save.astype(bool)
                k = k.replace("__bool__", "")

            out[k] = to_save

    return out


def _dum(x):
    return x


def recognize_stingray_table(obj):
    """

    Examples
    --------
    >>> obj = AveragedCrossspectrum()
    >>> obj.freq = np.arange(10)
    >>> obj.power = np.random.random(10)
    >>> recognize_stingray_table(obj.to_astropy_table())
    'AveragedPowerspectrum'
    >>> obj.pds1 = obj.power
    >>> recognize_stingray_table(obj.to_astropy_table())
    'AveragedCrossspectrum'
    >>> obj = EventList(np.arange(10))
    >>> recognize_stingray_table(obj.to_astropy_table())
    'EventList'
    >>> obj = Lightcurve(np.arange(10), np.arange(10))
    >>> recognize_stingray_table(obj.to_astropy_table())
    'Lightcurve'
    >>> obj = Table()
    >>> recognize_stingray_table(obj)
    Traceback (most recent call last):
    ...
    ValueError: Object not recognized...
    """
    if "hue" in obj.colnames:
        return "Powercolors"
    if "power" in obj.colnames:
        if np.iscomplex(obj["power"][1]) or "pds1" in obj.colnames:
            return "AveragedCrossspectrum"
        return "AveragedPowerspectrum"
    if "counts" in obj.colnames:
        return "Lightcurve"
    if any(c.lower() == "time" for c in obj.colnames):
        return "EventList"
    raise ValueError(f"Object not recognized:\n{obj}")


# ----- Functions to handle file types
def get_file_type(fname, raw_data=False):
    """Return the file type and its contents.

    Only works for hendrics-format pickle or netcdf files, or stingray
    outputs.
    """
    contents_raw = load_data(fname)
    if isinstance(contents_raw, Table):
        ftype_raw = recognize_stingray_table(contents_raw)
        if raw_data:
            contents = {col: contents_raw[col] for col in contents_raw.colnames}
            contents.update(contents_raw.meta)
    elif "__sr__class__type__" in contents_raw:
        ftype_raw = contents_raw["__sr__class__type__"]
        contents = contents_raw
    else:
        ftype_raw = type(contents_raw).__name__
        return ftype_raw, contents_raw

    if "Lightcurve" in ftype_raw:
        ftype = "lc"
        fun = load_lcurve
    elif ("Powercolor" in ftype_raw) or ("StingrayTimeseries" in ftype_raw and "hue" in contents):
        ftype = "powercolor"
        fun = load_timeseries
    elif "StingrayTimeseries" in ftype_raw or "Color" in ftype_raw:
        ftype = "color"
        fun = load_lcurve
    elif "EventList" in ftype_raw:
        ftype = "events"
        fun = load_events
    elif "Crossspectrum" in ftype_raw:
        ftype = "cpds"
        fun = load_pds
    elif "Powerspectrum" in ftype_raw:
        ftype = "pds"
        fun = load_pds
    elif "gti" in ftype_raw:
        ftype = "gti"
        fun = _dum
    elif "EFPeriodogram" in ftype_raw:
        ftype = "folding"
        fun = load_folding
    else:
        raise ValueError("File format not understood")

    if not raw_data:
        contents = fun(fname)

    return ftype, contents


# ----- functions to save and load EVENT data
def _sort_by_time(obj):
    """Sort by time, as Stingray's constructors do (``read`` does not)."""
    if obj.time is not None and not is_sorted(obj.time):
        warnings.warn("The time array is not sorted. Sorting it now.")
        obj = obj.sort()
    return obj


def _fill_missing_names(obj):
    """Use an empty string for missing ``mission`` and ``instr``, as with old formats."""
    for attr in ["mission", "instr"]:
        if getattr(obj, attr, None) is None:
            setattr(obj, attr, "")
    return obj


def save_events(eventlist, fname):
    """Save events in a file.

    Parameters
    ----------
    eventlist: :class:`stingray.EventList` object
        Event list to be saved
    fname: str
        Name of output file
    """
    save_data(eventlist, fname)


def save_timeseries(timeseries, fname):
    """Save a time series in a file.

    Parameters
    ----------
    timeseries: :class:`stingray.EventList` object
        Event list to be saved
    fname: str
        Name of output file
    """
    save_data(timeseries, fname)


def load_events(fname):
    """Load events from a file."""
    fmt = get_file_format(fname)
    if fmt == "pickle":
        out = _load_data_pickle(fname)
    elif fmt == "nc":
        out = _load_data_nc(fname)
    elif fmt == "hdf5" and isinstance(out := load_data(fname), dict):
        # A HENDRICS dictionary, e.g. a light curve
        pass
    elif fmt == "hdf5":
        return _fill_missing_names(_sort_by_time(EventList.from_astropy_table(out)))
    else:
        # Try one of the known files from Astropy
        events = history.note_input(EventList.read(fname, fmt=fmt))
        return _fill_missing_names(_sort_by_time(events))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized keywords:.*")
        eventlist = EventList(**out)
    for key in out.keys():
        if hasattr(eventlist, key) and getattr(eventlist, key) is not None:
            continue
        setattr(eventlist, key, out[key])
    for attr in ["mission", "instr"]:
        if attr not in list(out.keys()):
            setattr(eventlist, attr, "")
    return eventlist


def load_timeseries(fname):
    """Load events from a file."""
    fmt = get_file_format(fname)
    if fmt == "pickle":
        out = _load_data_pickle(fname)
    elif fmt == "nc":
        out = _load_data_nc(fname)
    elif fmt == "hdf5" and isinstance(out := load_data(fname), dict):
        # A HENDRICS dictionary, e.g. a light curve
        pass
    elif fmt == "hdf5":
        return _fill_missing_names(_sort_by_time(StingrayTimeseries.from_astropy_table(out)))
    else:
        # Try one of the known files from Astropy
        timeseries = history.note_input(StingrayTimeseries.read(fname, fmt=fmt))
        return _fill_missing_names(_sort_by_time(timeseries))
    # Fix issue when reading a single-element time array from the nc file
    for attr in ["time", "_time"]:
        if attr in out and out[attr] is not None and len(np.shape(out[attr])) == 0:
            out[attr] = np.array([out[attr]])

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized keywords:.*")
        eventlist = StingrayTimeseries(**out)

    return eventlist


# ----- functions to save and load LCURVE data
def save_lcurve(lcurve, fname, lctype="Lightcurve"):
    """Save Light curve to file.

    Parameters
    ----------
    lcurve: :class:`stingray.Lightcurve` object
        Event list to be saved
    fname: str
        Name of output file
    """
    fmt = get_file_format(fname)

    if hasattr(lcurve, "_mask") and lcurve._mask is not None and np.any(~lcurve._mask):
        log.info("The light curve has a mask. Applying it before saving.")
        lcurve = lcurve.apply_mask(lcurve._mask, inplace=False)
        lcurve._mask = None

    if fmt not in ["nc", "pickle", "hdf5"]:
        return lcurve.write(fname)

    # Stingray's own writer keeps only a few of the light curve attributes (no
    # ``header``, for example): save all of them, as a dictionary
    lcdict = lcurve.dict()
    lcdict["__sr__class__type__"] = str(lctype)
    save_data(lcdict, fname)


def load_lcurve(fname):
    """Load light curve from a file."""
    fmt = get_file_format(fname)
    if fmt == "pickle":
        data = _load_data_pickle(fname)
    elif fmt == "nc":
        data = _load_data_nc(fname)
    elif fmt == "hdf5" and isinstance(data := load_data(fname), dict):
        data.pop("__sr__class__type__")
    elif fmt == "hdf5":
        return _fill_missing_names(Lightcurve.from_astropy_table(data, skip_checks=True))
    else:
        # Try one of the known files from Lightcurve
        lcurve = history.note_input(Lightcurve.read(fname, fmt=fmt, skip_checks=True))
        return _fill_missing_names(lcurve)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized keywords:.*")
        time = data["time"]
        data.pop("time")

        lcurve = Lightcurve()
        lcurve.time = time

        for key in data.keys():
            vals = data[key]
            if key == "mask":
                key = "_mask"
            # Stingray calculates some values (e.g. ``tstart`` and ``tseg``, since version
            # 3.0) from the times. They cannot be set, but existing files contain them.
            descriptor = getattr(Lightcurve, key, None)
            if isinstance(descriptor, property) and descriptor.fset is None:
                continue
            setattr(lcurve, key, vals)

    if "mission" not in list(data.keys()):
        lcurve.mission = ""

    return lcurve


# ---- Functions to save epoch folding results
def save_folding(efperiodogram, fname):
    """Save PDS in a file."""
    outdata = copy.copy(efperiodogram.__dict__)
    outdata["__sr__class__type__"] = "EFPeriodogram"
    outdata[HISTORY_KEY] = history.updated_history(efperiodogram)
    if "best_fits" in outdata and efperiodogram.best_fits is not None:
        for i, b in enumerate(efperiodogram.best_fits):
            save_model(b, fname.replace(HEN_FILE_EXTENSION, f"__mod{i}__.p"))
        outdata.pop("best_fits")

    if get_file_format(fname) == "pickle":
        return _save_data_pickle(outdata, fname)
    elif get_file_format(fname) == "nc":
        return _save_data_nc(outdata, fname)
    return _save_data_hdf5(outdata, fname)


def load_folding(fname):
    """Load PDS from a file."""
    if get_file_format(fname) == "pickle":
        data = _load_data_pickle(fname)
    elif get_file_format(fname) == "nc":
        data = _load_data_nc(fname)
    else:
        data = load_data(fname)

    data.pop("__sr__class__type__")

    ef = EFPeriodogram()

    for key in data.keys():
        setattr(ef, key, data[key])
    modelfiles = glob.glob(fname.replace(HEN_FILE_EXTENSION, "__mod*__.p"))
    if len(modelfiles) >= 1:
        bmodels = []
        for mfile in modelfiles:
            if os.path.exists(mfile):
                bmodels.append(load_model(mfile)[0])
        ef.best_fits = bmodels
    if ef.peaks is not None and len(np.asarray(ef.peaks).shape) == 0:
        ef.peaks = [ef.peaks]
    return ef


# ---- Functions to save PDSs
def save_pds(cpds, fname, save_all=False, save_dyn=False, no_auxil=False, save_lcs=False):
    """Save PDS in a file."""
    if os.path.exists(fname):
        os.unlink(fname)
    cpds = copy.deepcopy(cpds)

    if save_all:
        save_dyn = True
        no_auxil = False
        save_lcs = True

    basename, ext = splitext_improved(fname)
    # The folder with the auxiliary files is made only right before a file is written in it
    outdir = basename

    fmt = get_file_format(fname)

    if hasattr(cpds, "subcs"):
        del cpds.subcs
    if hasattr(cpds, "unnorm_subcs"):
        del cpds.unnorm_subcs

    if no_auxil:
        for attr in ["pds1", "pds2"]:
            if hasattr(cpds, attr):
                delattr(cpds, attr)
    for attr in ["pds1", "pds2"]:
        if hasattr(cpds, attr):
            value = getattr(cpds, attr)

            outf = f"__{attr}__" + ext
            if "pds" in attr and isinstance(value, Crossspectrum):
                outfile = os.path.join(outdir, outf)
                mkdir_p(outdir)
                save_pds(value, outfile, no_auxil=True)
        if hasattr(cpds, attr):
            delattr(cpds, attr)

    for lcattr in ("lc1", "lc2"):
        if hasattr(cpds, lcattr) and save_lcs:
            lc_name = os.path.join(outdir, f"__{lcattr}__" + ext)
            lc = getattr(cpds, lcattr)
            if isinstance(lc, Iterable):
                if len(lc) > 1:
                    warnings.warn("Saving multiple light curves is not supported. Saving only one")
                lc = lc[0]
            if isinstance(lc, Lightcurve):
                mkdir_p(outdir)
                save_lcurve(lc, lc_name)
                delattr(cpds, lcattr)

    for attr in ["cs_all", "unnorm_cs_all"]:
        if not hasattr(cpds, attr):
            continue
        if not save_dyn:
            delattr(cpds, attr)
            continue

        saved_outside = False
        for i, c in enumerate(getattr(cpds, attr)):
            label = attr.replace("_all", "")
            if not hasattr(c, "freq"):
                break
            mkdir_p(outdir)
            save_pds(
                c,
                os.path.join(outdir, f"__{label}__{i}__" + ext),
                no_auxil=True,
            )
            saved_outside = True
        if saved_outside:
            delattr(cpds, attr)

    if hasattr(cpds, "lc1"):
        del cpds.lc1
    if hasattr(cpds, "lc2"):
        del cpds.lc2

    if not hasattr(cpds, "instr"):
        cpds.instr = "unknown"

    if hasattr(cpds, "best_fits") and cpds.best_fits is not None:
        for i, b in enumerate(cpds.best_fits):
            # Mirrors the glob in ``load_pds``; keep the two in step.
            mkdir_p(outdir)
            save_model(b, os.path.join(outdir, basename + f"__mod{i}__.p"))
        del cpds.best_fits

    setattr(cpds, HISTORY_KEY, history.updated_history(cpds))

    if fmt == "hdf5":
        # Record the class, which the columns alone do not tell
        table = cpds.to_astropy_table()
        table.meta["__sr__spectrum__type__"] = type(cpds).__name__
        return _write_portable_hdf5(table, fname)
    if fmt not in ["nc", "pickle"]:
        return cpds.write(fname, fmt=fmt)

    outdata = copy.copy(cpds.__dict__)
    outdata["__sr__class__type__"] = str(type(cpds))

    if fmt == "pickle":
        return _save_data_pickle(outdata, fname)
    elif fmt == "nc":
        return _save_data_nc(outdata, fname)


def _spectrum_class(type_string):
    """Choose the class used to load a spectrum, from the name of the saved one."""
    if "AveragedPowerspectrum" in type_string:
        return AveragedPowerspectrum
    if "Powerspectrum" in type_string:
        return Powerspectrum
    if "AveragedCrossspectrum" in type_string:
        return AveragedCrossspectrum
    if "Crossspectrum" in type_string:
        return Crossspectrum
    raise ValueError("Unrecognized data type in file")


def remove_pds(fname):
    """Remove the pds file and the directory with auxiliary information."""
    outdir, _ = splitext_improved(fname)
    modelfiles = glob.glob(os.path.join(outdir, fname.replace(HEN_FILE_EXTENSION, "__mod*__.p")))
    for mfile in modelfiles:
        os.unlink(mfile)
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
    os.unlink(fname)


def _fix_old_lag_errors(cpds):
    """Correct the errors on the lags in the files made by old versions of HENDRICS.

    In ``lag_err``, Stingray wants the errors on the *phase* lags. ``HENfspec`` used to save the
    errors on the *time* lags, together with the time lags in ``lag``. Now, it does not save
    ``lag``: so, we know that a file is old if it contains it.
    """
    if not hasattr(cpds, "lag"):
        return
    same_size = np.size(cpds.lag) == np.size(cpds.freq)
    del cpds.lag
    if not hasattr(cpds, "lag_err"):
        return
    if np.size(cpds.lag_err) != np.size(cpds.freq):
        # Not usable: Stingray will calculate it again
        del cpds.lag_err
    elif same_size:
        cpds.lag_err = cpds.lag_err * 2 * np.pi * cpds.freq
    # Otherwise, the spectrum was rebinned after the lags were saved, and Stingray already
    # calculated the right errors again


def load_pds(fname, nosub=False):
    """Load PDS from a file."""
    rootname, ext = splitext_improved(fname)
    fmt = get_file_format(fname)

    if fmt not in ["pickle", "nc"]:
        dummy = history.note_input(Table.read(fname, format=fmt))
        if not any(col.startswith("power") for col in dummy.colnames):
            raise ValueError("Unrecognized data type in file")
        if "__sr__spectrum__type__" in dummy.meta:
            cls = _spectrum_class(dummy.meta.pop("__sr__spectrum__type__"))
        elif "pds1" in dummy.colnames or "power.real" in dummy.colnames:
            cls = AveragedCrossspectrum
        else:
            cls = AveragedPowerspectrum
        if fmt == "hdf5":
            cpds = cls.from_astropy_table(from_portable_table(dummy))
        else:
            cpds = cls.read(fname, fmt=fmt)
        # Stingray's writer skips attributes set to None, and the metadata
        # come back as Python numbers instead of NumPy ones
        for attr in ["variance", "variance1", "variance2"]:
            if not hasattr(cpds, attr):
                setattr(cpds, attr, None)
        for key, value in vars(cpds).items():
            if type(value) is float:
                setattr(cpds, key, np.float64(value))

    else:
        if fmt == "pickle":
            data = _load_data_pickle(fname)
        elif fmt == "nc":
            data = _load_data_nc(fname)

        cpds = _spectrum_class(data["__sr__class__type__"])()

        data.pop("__sr__class__type__")

        for key in data.keys():
            setattr(cpds, key, data[key])

    _fix_old_lag_errors(cpds)

    outdir = rootname
    modelfiles = glob.glob(os.path.join(outdir, rootname + "__mod*__.p"))
    cpds.best_fits = None
    if len(modelfiles) >= 1:
        bmodels = []
        for mfile in modelfiles:
            if os.path.exists(mfile):
                bmodels.append(load_model(mfile)[0])
        cpds.best_fits = bmodels

    if nosub:
        return cpds

    lc1_name = os.path.join(outdir, "__lc1__" + ext)
    lc2_name = os.path.join(outdir, "__lc2__" + ext)
    pds1_name = os.path.join(outdir, "__pds1__" + ext)
    pds2_name = os.path.join(outdir, "__pds2__" + ext)
    cs_all_names = glob.glob(os.path.join(outdir, "__cs__[0-9]*__" + ext))
    unnorm_cs_all_names = glob.glob(os.path.join(outdir, "__unnorm_cs__[0-9]*__" + ext))

    if os.path.exists(lc1_name):
        cpds.lc1 = load_lcurve(lc1_name)
    if os.path.exists(lc2_name):
        cpds.lc2 = load_lcurve(lc2_name)
    if os.path.exists(pds1_name):
        cpds.pds1 = load_pds(pds1_name)
    if os.path.exists(pds2_name):
        cpds.pds2 = load_pds(pds2_name)
    if len(cs_all_names) > 0:
        cs_all = []
        for c in sorted(cs_all_names):
            cs_all.append(load_pds(c))
        cpds.cs_all = cs_all
    if len(unnorm_cs_all_names) > 0:
        unnorm_cs_all = []
        for c in sorted(unnorm_cs_all_names):
            unnorm_cs_all.append(load_pds(c))
        cpds.unnorm_cs_all = unnorm_cs_all

    return cpds


# ---- GENERIC function to save stuff.
def _load_data_pickle(fname, kind="data"):
    """Load generic data in pickle format."""
    log.info(f"Loading {kind} and info from {fname}")
    warnings.warn(f"{fname}: {PICKLE_WARNING}", UserWarning)
    with open(fname, "rb") as fobj:
        result = pickle.load(fobj)
    return history.note_input(result)


def _save_data_pickle(struct, fname, kind="data"):
    """Save generic data in pickle format."""
    log.info(f"Saving {kind} and info to {fname}")
    with open(fname, "wb") as fobj:
        pickle.dump(struct, fobj)


def _check_netcdf():
    """Raise a clear error if the optional netCDF4 package is missing."""
    if not HAS_NETCDF:
        raise ImportError(
            "Reading or writing .nc files (the HENDRICS format before version 8.6) needs "
            "the optional netCDF4 package: pip install netCDF4"
        )


def _save_data_hdf5(struct, fname, kind="data"):
    """Save a dictionary in an HDF5 file that any machine can read.

    The arrays become the columns of a one-row table, so that they can have
    different shapes; everything else goes into the metadata. Times are stored as
    double-precision offsets from a reference time (see
    :func:`stingray.io.to_portable_table`), and other long-double numbers as decimal
    text, so that the file contains no long double.
    """
    log.info(f"Saving {kind} and info to {fname}")
    table = Table()
    longdouble_text = []
    for key, value in struct.items():
        if isinstance(value, np.ndarray) and value.size > 0 and value.dtype != object:
            table[key] = value[np.newaxis]
            continue
        is_long = np.asarray(value).dtype.kind == "f" and np.asarray(value).dtype.itemsize > 8
        if is_long and np.ndim(value) == 0 and key not in TIME_LIKE_ATTRS:
            value = np.format_float_positional(value, unique=True)
            longdouble_text.append(key)
        elif np.iscomplexobj(value) and np.ndim(value) == 0:
            # YAML only represents Python complex numbers (and loses no precision on
            # machines without a long double)
            value = complex(value)
        table.meta[key] = value
    if longdouble_text:
        table.meta["__longdouble_text__"] = longdouble_text
    if not table.colnames:
        # Astropy cannot write a table without columns
        table["__no_arrays__"] = [0]

    _write_portable_hdf5(table, fname)


def _write_portable_hdf5(table, fname):
    """Write a table to HDF5 with no long double (see :func:`stingray.io.to_portable_table`)."""
    to_portable_table(table).write(fname, format="hdf5", overwrite=True, serialize_meta=True)


def _table_to_dict(table):
    """Undo ``_save_data_hdf5`` on a table read with ``from_portable_table``."""
    out = dict(table.meta)
    for key in out.pop("__longdouble_text__", []):
        out[key] = np.longdouble(out[key])
    for col in table.colnames:
        if col != "__no_arrays__":
            out[col] = np.asarray(table[col][0])
    return out


def _load_data_nc(fname):
    """Load generic data in netcdf format."""
    _check_netcdf()
    contents = read_from_netcdf(fname)
    keys = list(contents.keys())

    keys_to_delete = []
    for k in keys:
        if k in keys_to_delete:
            continue

        if str(contents[k]) == "__hen__None__type__":
            contents[k] = None

        if k[-2:] in ["_I", "_L", "_F", "_k"]:
            kcorr = k[:-2]

            integer_key = kcorr + "_I"
            float_key = kcorr + "_F"
            kind_key = kcorr + "_k"
            log10_key = kcorr + "_L"

            if not (integer_key in keys and float_key in keys):
                continue
            # Maintain compatibility with old-style files:
            if not (kind_key in keys and log10_key in keys):
                contents[kind_key] = "longdouble"
                contents[log10_key] = 0

            keys_to_delete.extend([integer_key, float_key])
            keys_to_delete.extend([kind_key, log10_key])

            if contents[kind_key] == "longdouble":
                dtype = np.longdouble
            elif contents[kind_key] == "double":
                dtype = np.double
            else:
                raise ValueError(contents[kind_key] + ": unrecognized kind string")

            log10_part = contents[log10_key]
            if isinstance(contents[integer_key], Iterable):
                integer_part = np.array(contents[integer_key], dtype=dtype)
                float_part = np.array(contents[float_key], dtype=dtype)
            else:
                integer_part = dtype(contents[integer_key])
                float_part = dtype(contents[float_key])

            # The power of ten has to be the *same number* the writer divided
            # by in ``_split_high_precision_number``, which computes it in the
            # precision of the data. ``10.0 ** np.int64(-1)`` is a double, and
            # a double 0.1 is not a longdouble 0.1: the mismatch comes back as
            # a ~5e-18 relative error on the reconstructed value.
            contents[kcorr] = (integer_part + float_part) * 10.0 ** dtype(log10_part)

    for k in keys_to_delete:
        del contents[k]

    # The loop above has rebuilt the real and the imaginary parts of any
    # complex256 as separate longdoubles (see ``_save_data_nc``). Pair them
    # back up into complex numbers.
    # The two halves are always written together by the same call, so a
    # ``__creal__`` without its ``__cimag__`` means a corrupt file; let the
    # resulting KeyError say so rather than returning half a number.
    for real_key in [key for key in contents if key.startswith("__creal__")]:
        name = real_key[len("__creal__") :]
        imag_key = "__cimag__" + name
        real_part = np.asarray(contents.pop(real_key), dtype=np.longdouble)
        imag_part = np.asarray(contents.pop(imag_key), dtype=np.longdouble)
        combined = real_part + 1j * imag_part
        contents[name] = combined if combined.ndim > 0 else combined[()]

    return history.note_input(contents)


def _split_high_precision_number(varname, var, probesize):
    var_log10 = 0
    if probesize == 8:
        kind_str = "double"
    if probesize == 16:
        kind_str = "longdouble"
    if isinstance(var, Iterable):
        var = np.asarray(var)
        bad = np.isnan(var)
        dum = np.min(np.abs(var[~bad]))
        if dum < 1 and dum > 0.0:
            var_log10 = np.floor(np.log10(dum))

        var = np.asarray(var) / (10.0**var_log10)
        var[bad] = 0
        var_I = np.floor(var).astype(int)
        var_F = np.array(var - var_I, dtype=np.double)
        var_F[bad] = np.nan
    else:
        if np.abs(var) < 1 and np.abs(var) > 0.0:
            var_log10 = np.floor(np.log10(np.abs(var)))

        if np.isnan(var):
            var_I = np.asarray(0).astype(int)
            var_F = np.asarray(np.nan)
        else:
            var = np.asarray(var) / 10.0**var_log10
            var_I = int(np.floor(var))
            var_F = np.double(var - var_I)
    return var_I, var_F, var_log10, kind_str


def _save_data_nc(struct, fname, kind="data"):
    _check_netcdf()
    """Save generic data in netcdf format."""
    log.info(f"Saving {kind} and info to {fname}")
    varnames = []
    values = []
    formats = []

    for k in struct.keys():
        var = struct[k]
        if isinstance(var, bool):
            var = f"__bool__{var}"
        probe = var

        if isinstance(var, Iterable) and len(var) >= 1:
            probe = var[0]

        if is_string(var):
            probekind = str
            probesize = -1
        elif var is None:
            probekind = None
        else:
            probekind = np.result_type(probe).kind
            probesize = np.result_type(probe).itemsize

        if probekind == "f" and probesize >= 8:
            # If a (long)double, split it in integer + floating part.
            # If the number is below zero, also use a logarithm of 10 before
            # that, so that we don't lose precision
            var_I, var_F, var_log10, kind_str = _split_high_precision_number(k, var, probesize)
            values.extend([var_I, var_log10, var_F, kind_str])
            formats.extend(["i8", "i8", "f8", str])
            varnames.extend([k + "_I", k + "_L", k + "_F", k + "_k"])
        elif probekind == "c" and probesize > 16:
            # A complex256. netCDF cannot store a 128-bit float in any shape or
            # form, so split the real and the imaginary parts separately, each
            # the same way a longdouble is split above. ``_load_data_nc`` puts
            # the two back together. complex128 has itemsize 16 and does not
            # come here: it is stored as a `cpl128` compound type.
            for prefix, part in (
                ("__creal__", np.real(var)),
                ("__cimag__", np.imag(var)),
            ):
                part_size = np.result_type(part).itemsize
                var_I, var_F, var_log10, kind_str = _split_high_precision_number(k, part, part_size)
                values.extend([var_I, var_log10, var_F, kind_str])
                formats.extend(["i8", "i8", "f8", str])
                varnames.extend([prefix + k + suffix for suffix in ("_I", "_L", "_F", "_k")])
        elif probekind == str:
            values.append(var)
            formats.append(probekind)
            varnames.append(k)
        elif probekind == "b":
            values.append(var.astype("u1"))
            formats.append("u1")
            varnames.append("__bool__" + k)
        elif probekind is None:
            values.append("__hen__None__type__")
            formats.append(str)
            varnames.append(k)
        else:
            values.append(var)
            formats.append(probekind + f"{probesize}")
            varnames.append(k)

    save_as_netcdf(values, varnames, formats, fname)


def save_data(struct, fname, ftype="data"):
    """Save generic data in hendrics format."""
    fmt = get_file_format(fname)
    has_write_method = hasattr(struct, "write")
    struct_dict = struct
    if fmt in ["pickle", "nc", "hdf5"] and isinstance(struct, (dict, StingrayObject)):
        # Work on a copy: the history of the input object must not change
        new_history = history.updated_history(struct)
        struct = copy.copy(struct)
        if isinstance(struct, dict):
            struct[HISTORY_KEY] = new_history
        else:
            setattr(struct, HISTORY_KEY, new_history)
        struct_dict = struct
    if isinstance(struct, StingrayObject):
        struct_dict = struct.dict()

    if fmt in ["pickle", "nc"]:
        if "__sr__class__type__" not in struct_dict:
            struct_dict["__sr__class__type__"] = str(type(struct))
        if fmt == "pickle":
            return _save_data_pickle(struct_dict, fname, kind=ftype)
        elif fmt == "nc":
            return _save_data_nc(struct_dict, fname, kind=ftype)

    if fmt == "hdf5" and isinstance(struct, dict):
        struct_dict = copy.copy(struct)
        struct_dict.setdefault("__sr__class__type__", str(type(struct)))
        return _save_data_hdf5(struct_dict, fname, kind=ftype)

    if fmt == "hdf5" and isinstance(struct, StingrayObject):
        return struct.write(fname, fmt="hdf5")

    if not has_write_method:
        raise ValueError("Unrecognized data format or file format")

    struct.write(fname)


def load_data(fname):
    """Load generic data in hendrics format."""
    fmt = get_file_format(fname)
    if fmt == "pickle":
        return _load_data_pickle(fname)
    elif fmt == "nc":
        return _load_data_nc(fname)

    if fmt == "ogip":
        fmt = "fits"

    try:
        table = from_portable_table(Table.read(fname, format=fmt))
    except Exception as e:
        raise TypeError(
            f"The file type is not recognized fmt={fmt}. Did you convert the"
            " original files into HENDRICS format (e.g. with "
            "HENreadevents or HENlcurve)?"
        ) from e
    history.note_input(table)

    if "__sr__class__type__" in table.meta:
        # A dictionary saved by ``_save_data_hdf5``
        return _table_to_dict(table)
    return table


# QDP format is often used in FTOOLS
def save_as_qdp(arrays, errors=None, filename="out.qdp", mode="w"):
    """Save arrays in a QDP file.

    Saves an array of variables, and possibly their errors, to a QDP file.

    Parameters
    ----------
    arrays: [array1, array2]
        List of variables. All variables must be arrays and of the same length.
    errors: [array1, array2]
        List of errors. The order has to be the same of arrays; the value can
        be:
        - None if no error is assigned
        - an array of same length of variable for symmetric errors
        - an array of len-2 lists for non-symmetric errors (e.g.
        [[errm1, errp1], [errm2, errp2], [errm3, errp3], ...])

    Other Parameters
    ----------------
    mode : str
        the file access mode, to be passed to the open() function. Can be 'w'
        (replace the file) or 'a' (add to the file). With 'a', the header is
        only written if the file is new or empty
    """
    import numpy as np

    errors = assign_value_if_none(errors, [None for i in arrays])

    data_to_write = []
    list_of_errs = []
    for ia, ar in enumerate(arrays):
        data_to_write.append(ar)
        if errors[ia] is None:
            continue
        shape = np.shape(errors[ia])
        assert shape[0] == len(ar), "Errors and arrays must have same length"
        if len(shape) == 1:
            list_of_errs.append([ia, "S"])
            data_to_write.append(errors[ia])
        elif shape[1] == 2:
            list_of_errs.append([ia, "T"])
            mine = [k[0] for k in errors[ia]]
            maxe = [k[1] for k in errors[ia]]
            data_to_write.append(mine)
            data_to_write.append(maxe)

    print_header = True
    if mode == "a" and os.path.exists(filename) and Path(filename).stat().st_size > 0:
        print_header = False
    outfile = open(filename, mode)
    if print_header:
        for lerr in list_of_errs:
            i, kind = lerr
            print(f"READ {kind}" + f"ERR {i + 1}", file=outfile)

    length = len(data_to_write[0])
    for i in range(length):
        for idw, d in enumerate(data_to_write):
            print(d[i], file=outfile, end=" ")
        print(file=outfile)

    outfile.close()


def save_as_ascii(cols, filename="out.txt", colnames=None, append=False):
    """Save arrays as TXT file with respective errors."""
    import numpy as np

    shape = np.shape(cols)
    ndim = len(shape)

    if ndim == 1:
        cols = [cols]
    elif ndim >= 3 or ndim == 0:
        log.error("Only one- or two-dim arrays accepted")
        return -1
    lcol = len(cols[0])

    log.debug(f"{repr(cols)} {repr(np.shape(cols))}")
    if append:
        txtfile = open(filename, "a")
    else:
        txtfile = open(filename, "w")

    if colnames is not None:
        print("#", file=txtfile, end=" ")
        for i_c, c in enumerate(cols):
            print(colnames[i_c], file=txtfile, end=" ")
        print(file=txtfile)
    for i in range(lcol):
        for c in cols:
            print(c[i], file=txtfile, end=" ")

        print(file=txtfile)
    txtfile.close()
    return 0


def print_fits_info(fits_file, hdu=1):
    """Print general info about an observation."""
    from astropy.io import fits as pf
    from astropy.time import Time
    from astropy.units import Unit

    lchdulist = pf.open(fits_file)

    datahdu = lchdulist[hdu]
    header = datahdu.header

    info = {}
    info["N. events"] = _get_key(header, "NAXIS2")
    info["Telescope"] = _get_key(header, "TELESCOP")
    info["Instrument"] = _get_key(header, "INSTRUME")
    info["OBS_ID"] = _get_key(header, "OBS_ID")
    info["Target"] = _get_key(header, "OBJECT")
    info["Start"] = _get_key(header, "DATE-OBS")
    info["Stop"] = _get_key(header, "DATE-END")

    # Give time in MJD
    mjdref = high_precision_keyword_read(header, "MJDREF")
    tstart = high_precision_keyword_read(header, "TSTART")
    tstop = high_precision_keyword_read(header, "TSTOP")
    tunit = _get_key(header, "TIMEUNIT")
    start_mjd = Time(mjdref, format="mjd") + tstart * Unit(tunit)
    stop_mjd = Time(mjdref, format="mjd") + tstop * Unit(tunit)

    print(f"ObsID:         {info['OBS_ID']}\n")
    print(f"Date:          {info['Start']} -- {info['Stop']}\n")
    print(f"Date (MJD):    {start_mjd} -- {stop_mjd}\n")
    print(f"Instrument:    {info['Telescope']}/{info['Instrument']}\n")
    print(f"Target:        {info['Target']}\n")
    print(f"N. Events:     {info['N. events']}\n")

    lchdulist.close()
    return info


@history.command("HENreadfile")
def main(args=None):
    """Main function called by the `HENreadfile` command line script."""
    import argparse

    from .base import _add_default_args, set_up_logging

    description = "Print the content of HENDRICS files"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", help="List of files", nargs="+")
    parser.add_argument(
        "--print-header",
        help="Print the full FITS header if present in the meta data.",
        default=False,
        action="store_true",
    )

    _add_default_args(parser, ["loglevel", "debug"])

    args = parser.parse_args(args)
    set_up_logging(args)

    for fname in args.files:
        print()
        print("-" * len(fname))
        print(f"{fname}")
        print("-" * len(fname))
        if fname.endswith((".fits", ".evt")):
            print("This FITS file contains:", end="\n\n")
            print_fits_info(fname)
            print("-" * len(fname))
            continue
        ftype, contents = get_file_type(fname, raw_data=False)
        history_text = history.format_history(contents)
        # Do not print it twice
        if isinstance(contents, dict):
            contents.pop(HISTORY_KEY, None)
        elif hasattr(contents, HISTORY_KEY):
            delattr(contents, HISTORY_KEY)
        print(contents)
        print(history_text)

        print("-" * len(fname))


def sort_files(files):
    """Sort a list of HENDRICS files, looking at `Tstart` in each."""
    allfiles = {}
    ftypes = []

    for f in files:
        log.info("Loading file " + f)
        ftype, contents = get_file_type(f)
        instr = contents.instr
        ftypes.append(ftype)
        # Keep the start time and the file name together in a local tuple. The
        # file name used to be stored as a ``__sort__filename__`` attribute on
        # the stingray object itself, which could collide with anything
        # stingray decides to add later.
        allfiles.setdefault(instr, []).append((np.min(contents.gti), f))

    # Check if files are all of the same kind (lcs, PDSs, ...)
    ftypes = list(set(ftypes))
    assert len(ftypes) == 1, "Files are not all of the same kind."

    for instr in list(allfiles.keys()):
        # Substitute dictionaries with the sorted list of files
        allfiles[instr] = [f for _, f in sorted(allfiles[instr])]

    return allfiles


def save_model(model, fname="model.p", constraints=None):
    """Save best-fit models to data.

    Parameters
    ----------
    model : func or `astropy.modeling.core.Model` object
        The model to be saved
    fname : str, default 'models.p'
        The output file name

    Other Parameters
    ----------------
    constraints: dict
        Additional model constraints. Ignored for astropy models.
    """
    from stingray.pulse.modeling import SincSquareModel

    from astropy.modeling import Model

    modeldata = {"model": model, "constraints": None}
    modeldata[HISTORY_KEY] = history.updated_history(modeldata)
    if isinstance(model, (Model, SincSquareModel)):
        modeldata["kind"] = "Astropy"
    elif callable(model):
        nargs = model.__code__.co_argcount
        nkwargs = len(model.__defaults__)
        if not nargs - nkwargs == 1:
            raise TypeError("Accepted callable models have only one non-keyword argument")
        modeldata["kind"] = "callable"
        modeldata["constraints"] = constraints
    else:
        raise TypeError(
            "The model has to be an Astropy model or a callable with only one non-keyword argument"
        )

    with open(fname, "wb") as fobj:
        pickle.dump(modeldata, fobj)


def load_model(modelstring):
    from astropy.modeling import Model

    if not is_string(modelstring):
        raise TypeError("modelstring has to be an existing file name")
    if not os.path.exists(modelstring):
        raise FileNotFoundError("Model file not found")

    # modelstring is a pickle file
    if modelstring.endswith(".p"):
        log.debug("Loading model from pickle file")
        warnings.warn(f"{modelstring}: {PICKLE_WARNING}", UserWarning)
        with open(modelstring, "rb") as fobj:
            modeldata = history.note_input(pickle.load(fobj))
        return modeldata["model"], modeldata["kind"], modeldata["constraints"]
    # modelstring is a python file
    elif modelstring.endswith(".py"):
        log.debug("Loading model from Python source")
        modulename = modelstring.replace(".py", "")
        sys.path.append(os.getcwd())
        # If a module with the same name was already imported, unload it!
        # This is because the user might be using the same file name but
        # different models inside, just like we do in test_io.py
        if modulename in sys.modules:
            del sys.modules[modulename]

        # This invalidate_caches() is called to account for the case when
        # the model file does not exist the first time we call
        # importlib.import_module(). In this case, the second time we call it,
        # even if the file exists it will not exist for importlib.
        importlib.invalidate_caches()

        _model = importlib.import_module(modulename)
        model = _model.model
        constraints = None
        if hasattr(_model, "constraints"):
            constraints = _model.constraints
    else:
        raise TypeError("Unknown file type")

    if isinstance(model, Model):
        return model, "Astropy", constraints
    elif callable(model):
        nargs = model.__code__.co_argcount
        nkwargs = len(model.__defaults__)
        if not nargs - nkwargs == 1:
            raise TypeError("Accepted callable models have only one non-keyword argument")
        return model, "callable", constraints


def find_file_in_allowed_paths(fname, other_paths=None):
    """Check if file exists at its own relative/absolute path, or elsewhere.

    Parameters
    ----------
    fname : str
        The name of the file, with or without a path.

    Other Parameters
    ----------------
    other_paths : list of str
        list of other possible paths
    """
    if fname is None:
        return False
    existance_condition = os.path.exists(fname)
    if existance_condition:
        return fname
    bname = os.path.basename(fname)

    if other_paths is not None:
        for p in other_paths:
            fullpath = os.path.join(p, bname)
            if os.path.exists(fullpath):
                log.info(f"Parfile found at different path: {fullpath}")
                return fullpath

    return False


@history.command("HENfiltevents")
def main_filter_events(args=None):
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args, set_up_logging

    description = "Filter events"
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="Input event files", type=str, nargs="+")

    parser.add_argument(
        "--emin",
        default=None,
        type=float,
        help="Minimum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--emax",
        default=None,
        type=float,
        help="Maximum energy (or PI if uncalibrated) of the events to use",
    )

    _add_default_args(
        parser,
        [
            "loglevel",
            "debug",
            "test",
        ],
    )

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)

    set_up_logging(args)

    for fname in history.one_at_a_time(args.files):
        events = load_events(fname)
        events, _ = filter_energy(events, args.emin, args.emax)

        save_events(
            events,
            hen_root(fname) + f"_{args.emin:g}-{args.emax:g}keV" + HEN_FILE_EXTENSION,
        )
