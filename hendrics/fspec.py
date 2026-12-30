# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Functions to calculate frequency spectra."""

import contextlib
import copy
import os
import traceback
import warnings

import numpy as np
from stingray.crossspectrum import AveragedCrossspectrum
from stingray.gti import create_gti_mask, cross_gtis, time_intervals_from_gtis
from stingray.lombscargle import LombScargleCrossspectrum, LombScarglePowerspectrum
from stingray.powerspectrum import AveragedPowerspectrum
from stingray.utils import show_progress

from astropy import log
from astropy.logger import AstropyUserWarning

from . import history
from .base import (
    HENDRICS_STAR_VALUE,
    common_name,
    hen_root,
    interpret_bintime,
)
from .io import (
    HEN_FILE_EXTENSION,
    filter_energy,
    get_file_type,
    save_pds,
    sort_files,
)
from .timelags import is_consistent

# Methods to correct for dead time, and the label that they add to the file names
DEADTIME_LABELS = {"fad": "_fad", "model": "_dtcorr"}
# FAD: Stingray recommends this minimum number of segments
FAD_MIN_SEGMENTS = 30
# FAD: with shorter segments than this (in s), the noise is too high (3% with 8 s, 15% with 1 s)
FAD_MIN_SEGMENT_LENGTH = 16
# FAD: with larger relative differences of the count rates, the errors are of several %
FAD_MAX_RATE_DIFFERENCE = 0.1
# Sum of cross spectra: if the count rates differ by a larger factor, the errors on the lags are
# too small by more than 10%
SUM_MAX_RATE_RATIO = 3


def _square_error(error):
    """Square the error bars.

    In cross spectra, the real and the imaginary part are independent.
    """
    if np.iscomplexobj(error):
        return error.real**2 + 1j * error.imag**2
    return error**2


def _square_root_error(squared):
    """Opposite of `_square_error`."""
    if np.iscomplexobj(squared):
        return np.sqrt(squared.real) + 1j * np.sqrt(squared.imag)
    return np.sqrt(squared)


class _SpectrumAverage:
    """Weighted average of many spectra, that are added one at a time.

    The weight is the number of powers averaged in each spectrum, ``m``.
    """

    # Powers, and their errors
    POWERS = ["power", "unnorm_power"]
    # What the spectrum knows about the data: numbers of photons in a segment, mean counts in a bin,
    # count rates. The noise level and the normalization depend on them.
    NUMBERS = [
        name + channel
        for name in [
            "nphots",
            "mean",
            "countrate",
            "variance",
            "deadtime_rate",
            "deadtime_total_rate",
        ]
        for channel in ["", "1", "2"]
    ] + ["back_phots"]
    # These have one element per segment
    SEGMENTS = ["cs_all", "unnorm_cs_all", "nphots_all"]
    # These are only right for one of the files, and they cannot be averaged
    ONLY_ONE_FILE = [
        "lag",
        "lag_err",
        "lc1",
        "lc2",
        "fad_smoothing_length",
        "fad_delta",
        "fad_is_compliant",
    ]

    def __init__(self):
        self.first = None
        self.sums = {}
        self.missing = set()
        self.segments = {name: [] for name in self.SEGMENTS}
        self.has_variance = False
        self.consistent = True
        self.m = 0
        self.weights = []
        self.nphots = []
        self.channels = None

    def _add_to(self, name, value):
        """Add a value to one of the sums.

        If a spectrum does not have it, there is no average.
        """
        if value is None:
            self.missing.add(name)
        else:
            self.sums[name] = self.sums.get(name, 0) + value

    def _get(self, name, total):
        """Get a sum divided by the total weight, or None."""
        return None if name in self.missing else self.sums[name] / total

    def add(self, spectrum):
        """Add a spectrum to the average."""
        m = spectrum.m
        # In rebinned spectra, ``m`` is different in each bin, but the ratios between files are not
        weight = float(np.mean(m))
        if self.first is None:
            self.first = copy.deepcopy(spectrum)
        self.m = self.m + m

        for name in self.POWERS:
            power, error = (getattr(spectrum, attr, None) for attr in (name, name + "_err"))
            self._add_to(name, None if power is None else power * m)
            self._add_to(name + "_err", None if error is None else _square_error(error * m))

        for name in self.NUMBERS:
            value = getattr(spectrum, name, None)
            if name.startswith("variance"):
                nphots = getattr(spectrum, name.replace("variance", "nphots"), None)
                if value is not None:
                    self.has_variance = True
                elif nphots is not None:
                    # Photon counts: the variance is equal to the mean counts per bin
                    value = nphots / spectrum.n
            self._add_to(name, None if value is None else value * weight)

        for name in self.SEGMENTS:
            values = getattr(spectrum, name, None)
            if values is not None:
                self.segments[name].extend(values)

        self.consistent = self.consistent and is_consistent(spectrum)
        self.weights.extend(getattr(spectrum, "m_files", [weight]))
        self.nphots.extend(getattr(spectrum, "nphots_files", [getattr(spectrum, "nphots", None)]))

        channels = [getattr(spectrum, name, None) for name in ("pds1", "pds2")]
        if self.channels is None:
            self.channels = [_SpectrumAverage(), _SpectrumAverage()]
        for average, channel in zip(self.channels, channels):
            if channel is None:
                self.missing.add("channels")
            else:
                average.add(channel)

    def result(self):
        """Get the average spectrum."""
        total = self.first
        total.m = self.m
        for name in self.POWERS:
            setattr(total, name, self._get(name, self.m))
            error = self._get(name + "_err", 1)
            setattr(
                total, name + "_err", None if error is None else _square_root_error(error) / self.m
            )

        for name in self.NUMBERS:
            value = self._get(name, sum(self.weights))
            if name.startswith("variance") and not self.has_variance:
                value = None
            if value is not None or hasattr(total, name):
                setattr(total, name, value)
        if self.has_variance:
            total.err_dist = "gauss"
        if total.type != "powerspectrum" and total.nphots1 is not None:
            # As in Stingray: they are the geometrical means of the two channels
            total.nphots = total.nph = np.sqrt(total.nphots1 * total.nphots2)
            total.mean = total.nphots / total.n
            if self.has_variance:
                total.variance = np.sqrt(total.variance1 * total.variance2)

        for name, values in self.segments.items():
            if len(values) > 0:
                # The spectra can be objects, but the numbers of photons must be an array to be saved
                setattr(total, name, np.asarray(values) if name == "nphots_all" else values)
        for name in self.ONLY_ONE_FILE:
            if hasattr(total, name):
                delattr(total, name)
        # The files can overlap, or have different reference times: these intervals cannot be joined
        total.gti = None
        total.best_fits = None

        if "channels" not in self.missing:
            total.pds1, total.pds2 = (average.result() for average in self.channels)
        elif self.channels[0].first is not None or self.channels[1].first is not None:
            warnings.warn(
                "Some of the files do not contain the power spectra of the two channels (were they "
                "made with --no-auxil?). They will not be in the sum, and HENlags will not "
                "calculate the errors on the lags, and the coherence"
            )
            for name in ("pds1", "pds2"):
                if hasattr(total, name):
                    delattr(total, name)

        for name in ("m_files", "nphots_files"):
            if hasattr(total, name):
                delattr(total, name)
        if self.consistent:
            # These also tell that everything was averaged, and not only the powers (see
            # `hendrics.timelags.is_consistent`)
            total.m_files = np.asarray(self.weights)
            if None not in self.nphots:
                total.nphots_files = np.asarray(self.nphots, dtype=float)
                ratio = np.max(total.nphots_files) / np.min(total.nphots_files)
                if total.type != "powerspectrum" and ratio > SUM_MAX_RATE_RATIO:
                    warnings.warn(
                        f"The count rates of the files are very different (by a factor {ratio:.2g}). "
                        "The errors on lags, coherence and r.m.s. calculated from this sum will be "
                        "too small, by 10% or more"
                    )
        else:
            warnings.warn(
                "Some of the files are sums made by an old version of HENsumfspec, with wrong "
                "error bars. Only the powers of the new sum are right. Please sum the original "
                "files instead"
            )
        return total


def average_periodograms(fspec_iterable, total=None):
    """Average a list (or iterable) of power density spectra, or cross spectra.

    The weight of each spectrum is ``m``, the number of powers that were
    averaged in it. So, its errors are multiplied by ``m`` before we sum
    their squares.

    Everything that is needed to calculate lags, coherence and r.m.s. is averaged in
    the same way: the powers without normalization (``unnorm_power``), the power spectra
    of the two channels (``pds1`` and ``pds2``), and the number of photons per segment.
    Each spectrum is normalized with its own count rate *before* the average. If the count
    rates are different, the result is not the same as normalizing the average
    ``unnorm_power``, that is what ``to_norm`` does.

    The number of averaged powers and the number of photons per segment of each spectrum are
    in the attributes ``m_files`` and ``nphots_files``.

    Examples
    --------
    >>> pds = AveragedPowerspectrum()
    >>> pds.freq = np.asarray([1, 2, 3])
    >>> pds.power = np.asarray([3, 3, 3])
    >>> pds.power_err = np.asarray([0.1, 0.1, 0.1])
    >>> pds.m = 1
    >>> pds.fftlen = 128
    >>> pds1 = copy.deepcopy(pds)
    >>> pds1.m = 2
    >>> tot_pds = average_periodograms([pds, pds1])
    >>> assert np.allclose(tot_pds.power, pds.power)
    >>> # Error of the weighted average (3 + 2 * 3) / 3
    >>> assert np.allclose(tot_pds.power_err, np.sqrt(0.1**2 + (2 * 0.1) ** 2) / 3)
    >>> assert tot_pds.m == 3
    """
    average = _SpectrumAverage()
    for contents in show_progress(fspec_iterable, total=total):
        if average.first is not None:
            # Any difference in the rebinning shows up as a different frequency
            # grid, so this check covers that too.
            np.testing.assert_array_almost_equal(
                contents.freq,
                average.first.freq,
                decimal=int(-np.log10(1 / contents.fftlen) + 2),
                err_msg="Frequencies must coincide",
            )
            assert contents.norm == average.first.norm, "Files must have the same normalization"
        average.add(contents)

    if average.first is None:
        raise ValueError("No periodograms to average")

    return average.result()


def _spectrum_label(
    bintime,
    fftlen,
    normalization,
    emin=None,
    emax=None,
    lombscargle=False,
    fill_short_btis=None,
    deadtime_correct=None,
):
    """Part of the output file name that describes how the spectrum was calculated.

    Examples
    --------
    >>> _spectrum_label(0.5, 128, "leahy")
    '_0d5_128_leahy'
    >>> _spectrum_label(1, 128, "leahy", emin=3, emax=30, deadtime_correct="fad")
    '_1_128_leahy_3-30keV_fad'
    """
    label = f"_{bintime:g}_{fftlen:g}_{normalization}".replace(".", "d")
    if emin is not None or emax is not None:
        emin_label = f"{emin:g}" if emin is not None else HENDRICS_STAR_VALUE
        emax_label = f"{emax:g}" if emax is not None else HENDRICS_STAR_VALUE
        label += f"_{emin_label}-{emax_label}keV"
    if lombscargle:
        label += "_LS"
    if fill_short_btis:
        label += f"_fill{fill_short_btis:g}"
    if deadtime_correct is not None:
        label += DEADTIME_LABELS[deadtime_correct]
    return label


def _check_deadtime_options(
    deadtime_correct,
    deadtime=None,
    lombscargle=False,
    ignore_gti=False,
    fill_short_btis=None,
    save_dynamical=False,
):
    """Raise a ``ValueError`` if the options for dead time do not go together."""
    if deadtime_correct is None:
        if deadtime is not None:
            raise ValueError("--deadtime is only used with --deadtime-correct model")
        return
    if deadtime_correct not in DEADTIME_LABELS:
        raise ValueError(
            f"Unknown dead time correction: {deadtime_correct}. Accepted values: fad, model"
        )
    if deadtime_correct == "model" and (deadtime is None or not deadtime > 0):
        raise ValueError("--deadtime-correct model needs the dead time, in seconds: use --deadtime")
    if deadtime_correct == "fad" and deadtime is not None:
        raise ValueError("--deadtime-correct fad does not use --deadtime: please remove it")
    for used, option, reason in [
        (lombscargle, "--lombscargle", "the methods are not valid for this type of spectrum"),
        (ignore_gti, "--ignore-gtis", "the gaps change the count rate and the noise"),
        (fill_short_btis is not None, "--fill-short-btis", "the added photons have no dead time"),
        (
            save_dynamical and deadtime_correct == "fad",
            "--save-dyn and --save-all",
            "the corrected spectra of the single segments are not available",
        ),
    ]:
        if used:
            raise ValueError(
                f"--deadtime-correct {deadtime_correct} cannot be used with {option}: {reason}"
            )


def _check_deadtime_data(data, ftype, deadtime_correct):
    """Check that the data in a file can be corrected for dead time."""
    if ftype == "events":
        return
    if ftype != "lc":
        raise ValueError("The dead time correction needs event lists or light curves")
    if getattr(data, "err_dist", "poisson").lower() != "poisson":
        raise ValueError(
            "The dead time correction needs the number of photons in each bin. It cannot be "
            "used with light curves that are weighted, or whose errors are not Poissonian"
        )
    if deadtime_correct != "model":
        return
    if getattr(data, "e_interval", None) is not None:
        raise ValueError(
            "This light curve only contains part of the energies, but dead time is caused by "
            "the photons of all energies. Use the event list, with --emin and --emax"
        )
    warnings.warn(
        "I assume that the light curve contains ALL the photons detected, because they all "
        "cause dead time. If you selected the photons, use the event list instead"
    )


def _warn_deadtime_energy_selection():
    warnings.warn(
        "Dead time correction with an energy selection: the noise level is correct, but the "
        "variability is still weaker than the real one. See the documentation about dead time"
    )


def _count_rate(data, ftype, gti, times=None):
    """Average number of photons per second inside the good time intervals.

    Examples
    --------
    >>> from stingray.events import EventList
    >>> ev = EventList([1, 2, 3, 6], gti=[[0, 4]])
    >>> _count_rate(ev, "events", ev.gti)
    0.75
    >>> from stingray.lightcurve import Lightcurve
    >>> lc = Lightcurve([0.5, 1.5, 2.5], [4, 6, 100], dt=1, gti=[[0, 2]])
    >>> _count_rate(lc, "lc", lc.gti)
    5.0
    """
    if ftype != "events":
        good = create_gti_mask(data.time, gti, dt=data.dt)
        return float(np.sum(data.counts[good]) / (np.count_nonzero(good) * data.dt))
    times = data.time if times is None else times
    first, last = np.searchsorted(times, np.asarray(gti).T)
    # On Linux, times can have extended precision, that Numba does not accept
    return float(np.sum(last - first) / np.sum(np.diff(gti)))


def _set_attributes(spectrum, attributes):
    """Add information to a spectrum, so that it is saved in the file."""
    for name, value in attributes.items():
        setattr(spectrum, name, value)


def _multiply_powers(spectrum, factor):
    """Multiply the powers of a spectrum, in all normalizations, by a real factor."""
    for attr in ["power", "unnorm_power", "power_err", "unnorm_power_err"]:
        if getattr(spectrum, attr, None) is not None:
            setattr(spectrum, attr, getattr(spectrum, attr) * factor)
    for attr in ["cs_all", "unnorm_cs_all"]:
        if getattr(spectrum, attr, None) is not None:
            setattr(spectrum, attr, np.asarray(getattr(spectrum, attr)) * factor)


def _deadtime_model_factor(spectrum, deadtime, rate, other_rate):
    """How much the noise is lower than without dead time, at each frequency.

    The photons in the spectrum (``rate``) and the other ones (``other_rate``) all cause
    dead time. This is what Stingray calls ``background_rate``: the photons that are not in
    the spectrum.
    """
    # Slow to import, and only needed here
    from stingray.deadtime import non_paralyzable_dead_time_model

    noise = non_paralyzable_dead_time_model(
        spectrum.freq, deadtime, rate, bin_time=spectrum.dt, background_rate=other_rate
    )
    return 2 / noise


def _deadtime_model_correct_pds(pds, deadtime, rate, total_rate):
    """Correct a power spectrum with the dead time model by Zhang+95."""
    _multiply_powers(pds, _deadtime_model_factor(pds, deadtime, rate, total_rate - rate))
    _set_attributes(
        pds,
        dict(
            deadtime_correction="model",
            deadtime=deadtime,
            deadtime_rate=rate,
            deadtime_total_rate=total_rate,
        ),
    )


def _deadtime_model_correct_cpds(cpds, deadtime, rates, total_rates):
    """Correct a cross spectrum with the model by Zhang et al. (1995).

    Dead time makes the *amplitude* of the variability smaller in each of
    the two channels. So, the correction of the cross power is the
    geometric mean of the two of the power spectra. It is a real number: it
    does not change the phase, that is, the time lags.
    """
    factors = [
        _deadtime_model_factor(cpds, deadtime, rate, total - rate)
        for rate, total in zip(rates, total_rates)
    ]
    _multiply_powers(cpds, np.sqrt(factors[0] * factors[1]))
    _multiply_powers(cpds.pds1, factors[0])
    _multiply_powers(cpds.pds2, factors[1])
    # The formulas for the errors use the noise level expected without dead time
    cpds._calculate_errors()
    info = dict(deadtime_correction="model", deadtime=deadtime)
    for i in range(2):
        info[f"deadtime_rate{i + 1}"] = rates[i]
        info[f"deadtime_total_rate{i + 1}"] = total_rates[i]
    _set_attributes(cpds, info)


def sync_gtis(lc1, lc2):
    """Sync gtis between light curves or event lists.

    Examples
    --------
    >>> from stingray.events import EventList
    >>> from stingray.lightcurve import Lightcurve
    >>> ev1 = EventList(
    ...     time=np.sort(np.random.uniform(1, 10, 3)), gti=[[1, 10]])
    >>> ev2 = EventList(time=np.sort(np.random.uniform(0, 9, 4)), gti=[[0, 9]])
    >>> e1, e2 = sync_gtis(ev1, ev2)
    >>> assert np.allclose(e1.gti, [[1, 9]])
    >>> assert np.allclose(e2.gti, [[1, 9]])
    >>> lc1 = Lightcurve(
    ...     time=[0.5, 1.5, 2.5], counts=[2, 2, 3], dt=1, gti=[[0, 3]])
    >>> lc2 = Lightcurve(
    ...     time=[1.5, 2.5, 3.5, 4.5], counts=[2, 2, 3, 3], dt=1, gti=[[1, 5]])
    >>> l1, l2 = sync_gtis(lc1, lc2)
    >>> assert np.allclose(l1.gti, [[1, 3]])
    >>> assert np.allclose(l2.gti, [[1, 3]])
    """
    gti = cross_gtis([lc1.gti, lc2.gti])
    lc1.gti = gti
    lc2.gti = gti

    lc1.apply_gtis()
    lc2.apply_gtis()

    return lc1, lc2


def _distribute_events(events, chunk_length):
    """Split event list in chunks.

    Examples
    --------
    >>> from stingray import EventList
    >>> ev = EventList([1, 2, 3, 4, 5, 6], gti=[[0.5, 6.5]])
    >>> ev.pi = np.ones_like(ev.time)
    >>> ev.mjdref = 56780.
    >>> ev_lists = list(_distribute_events(ev, 2))
    >>> assert np.allclose(ev_lists[0].time, [1, 2])
    >>> assert np.allclose(ev_lists[1].time, [3, 4])
    >>> assert np.allclose(ev_lists[2].time, [5, 6])
    >>> assert np.allclose(ev_lists[0].gti, [[0.5, 2.5]])
    >>> assert ev_lists[0].mjdref == ev.mjdref
    >>> assert ev_lists[2].mjdref == ev.mjdref
    >>> assert np.allclose(ev_lists[1].pi, [1, 1])
    """
    gti = events.gti
    start_times, stop_times = time_intervals_from_gtis(gti, chunk_length)
    for start, end in zip(start_times, stop_times):
        first, last = np.searchsorted(events.time, [start, end])
        new_ev = events.apply_mask(slice(first, last, 1))
        new_ev.gti = np.asarray([[start, end]])
        yield new_ev


def _provide_periodograms(events, fftlen, dt, norm):
    for new_ev in _distribute_events(events, fftlen):
        # Each chunk's GTI is exactly ``fftlen`` long, and rounding can leave it a
        # hair shorter, in which case stingray discards the segment. Push the stop
        # time out by a tenth of a bin: enough to survive the comparison, too little
        # to let another bin in.
        new_ev.gti[:, 1] += dt / 10
        pds = AveragedPowerspectrum(new_ev, dt=dt, segment_size=fftlen, norm=norm, silent=True)
        pds.fftlen = fftlen
        yield pds


def _provide_cross_periodograms(events1, events2, fftlen, dt, norm):
    length = events1.gti[-1, 1] - events1.gti[0, 0]
    total = int(length / fftlen)
    ev1_iter = _distribute_events(events1, fftlen)
    ev2_iter = _distribute_events(events2, fftlen)
    for new_ev in zip(ev1_iter, ev2_iter):
        new_ev1, new_ev2 = new_ev
        # See the comment in _provide_periodograms.
        new_ev1.gti[:, 1] += dt / 10
        new_ev2.gti[:, 1] += dt / 10

        with contextlib.redirect_stdout(open(os.devnull, "w")):
            pds = AveragedCrossspectrum(
                new_ev1,
                new_ev2,
                dt=dt,
                segment_size=fftlen,
                norm=norm,
                silent=True,
            )
        pds.fftlen = fftlen
        yield pds


@history.one_product()
def calc_pds(
    lcfile,
    fftlen,
    bintime=1,
    pdsrebin=1,
    normalization="leahy",
    back_ctrate=0.0,
    noclobber=False,
    outname=None,
    save_all=False,
    save_dyn=False,
    save_lcs=False,
    no_auxil=False,
    emin=None,
    emax=None,
    ignore_gti=False,
    lombscargle=False,
    fill_short_btis=None,
    deadtime_correct=None,
    deadtime=None,
):
    """Calculate the PDS from an input light curve file.

    Parameters
    ----------
    lcfile : str
        The light curve file
    fftlen : float
        The length of the chunks over which FFTs will be calculated, in seconds

    Other Parameters
    ----------------
    save_dyn : bool
        If True, save the dynamical power spectrum
    bintime : float
        The bin time. If different from that of the light curve, a rebinning is
        performed
    pdsrebin : int
        Join this number of frequency bins together.
    normalization: str
        'Leahy', 'frac', 'rms', or any normalization accepted by ``stingray``.
        Default 'Leahy'
    back_ctrate : float
        The non-source count rate
    noclobber : bool
        If True, do not overwrite existing files
    outname : str
        If specified, output file name. If not specified or None, the new file
        will have the same root as the input light curve and the '_pds' suffix
    emin : float, default None
        Minimum energy of the photons
    emax : float, default None
        Maximum energy of the photons
    lombscargle : bool
        Use the Lomb-Scargle periodogram instead of AveragedPowerspectrum
    deadtime_correct : str, default None
        Method to correct for dead time. Here only "model" is possible; for "fad", see
        :func:`calc_fad_spectra`
    deadtime : float, default None
        Dead time in seconds, for ``deadtime_correct="model"``
    """
    _check_deadtime_options(deadtime_correct, deadtime, lombscargle, ignore_gti, fill_short_btis)
    if deadtime_correct == "fad":
        raise ValueError("FAD needs two detectors: use calc_fad_spectra")
    root = hen_root(lcfile)
    label = _spectrum_label(
        bintime,
        fftlen,
        normalization,
        emin=emin,
        emax=emax,
        lombscargle=lombscargle,
        fill_short_btis=fill_short_btis,
        deadtime_correct=deadtime_correct,
    )
    if outname is None:
        outname = root + label + "_pds" + HEN_FILE_EXTENSION
    if noclobber and os.path.exists(outname):
        warnings.warn("File exists, and noclobber option used. Skipping")
        return

    ftype, data = get_file_type(lcfile)
    if fill_short_btis is not None:
        if ftype == "events":
            buffer = 5 / (data.time.size / data.exposure)
        else:
            buffer = 1 / data.meancounts / data.dt
        buffer = max(int(np.rint(buffer) + 1), 200)

        log.info(f"Filling the short gaps using {buffer} bins on each side")

        data = data.fill_bad_time_intervals(max_length=fill_short_btis, buffer_size=buffer)

    if ignore_gti:
        data.gti = np.asarray([[data.gti[0, 0], data.gti[-1, 1]]])

    if deadtime_correct is not None:
        _check_deadtime_data(data, ftype, deadtime_correct)
    # All the photons cause dead time, not only the ones in the energy band
    all_times = data.time

    if (emin is not None or emax is not None) and ftype != "events":
        warnings.warn("Energy selection only makes sense for event lists")
    elif ftype == "events":
        data, _ = filter_energy(data, emin, emax)

    mjdref = data.mjdref
    instr = data.instr

    if hasattr(data, "dt"):
        bintime = max(data.dt, bintime)

    if ftype != "events":
        bintime = None

    if lombscargle:
        pds = LombScarglePowerspectrum(
            data,
            dt=bintime,
            norm=normalization.lower(),
        )
        save_all = False
    else:
        pds = AveragedPowerspectrum(
            data,
            dt=bintime,
            segment_size=fftlen,
            save_all=save_dyn,
            norm=normalization.lower(),
        )

    if deadtime_correct is not None:
        rate = _count_rate(data, ftype, data.gti)
        total_rate = _count_rate(data, ftype, data.gti, times=all_times)
        if total_rate > rate:
            _warn_deadtime_energy_selection()
        _deadtime_model_correct_pds(pds, deadtime, rate, total_rate)

    if pdsrebin is not None and pdsrebin != 1:
        pds = pds.rebin(f=pdsrebin)
    pds.instr = instr
    pds.fftlen = fftlen
    pds.back_phots = back_ctrate * fftlen
    pds.mjdref = mjdref

    log.info(f"Saving PDS to {outname}")
    save_pds(
        pds,
        outname,
        save_all=save_all,
        save_dyn=save_dyn,
        save_lcs=save_lcs,
        no_auxil=no_auxil,
    )
    return outname


@history.one_product()
def calc_cpds(
    lcfile1,
    lcfile2,
    fftlen,
    bintime=1,
    pdsrebin=1,
    outname=None,
    normalization="leahy",
    back_ctrate=0.0,
    noclobber=False,
    save_all=False,
    save_dyn=False,
    save_lcs=False,
    no_auxil=False,
    emin=None,
    emax=None,
    ignore_gti=False,
    lombscargle=False,
    fill_short_btis=None,
    deadtime_correct=None,
    deadtime=None,
):
    """Calculate the CPDS from a pair of input light curve files.

    Parameters
    ----------
    lcfile1 : str
        The first light curve file
    lcfile2 : str
        The second light curve file
    fftlen : float
        The length of the chunks over which FFTs will be calculated, in seconds

    Other Parameters
    ----------------
    save_dyn : bool
        If True, save the dynamical power spectrum
    bintime : float
        The bin time. If different from that of the light curve, a rebinning is
        performed
    pdsrebin : int
        Join this number of frequency bins together.
    normalization : str
        'Leahy', 'frac', 'rms', or any normalization accepted by ``stingray``.
        Default 'Leahy'
    back_ctrate : float
        The non-source count rate
    noclobber : bool
        If True, do not overwrite existing files
    outname : str
        Output file name for the cpds. Default: cpds.[nc|p]
    emin : float, default None
        Minimum energy of the photons
    emax : float, default None
        Maximum energy of the photons
    lombscargle : bool
        Use the Lomb-Scargle periodogram instead of AveragedPowerspectrum
    deadtime_correct : str, default None
        Method to correct for dead time. Here only "model" is possible; for "fad", see
        :func:`calc_fad_spectra`
    deadtime : float, default None
        Dead time in seconds, for ``deadtime_correct="model"``
    """
    _check_deadtime_options(deadtime_correct, deadtime, lombscargle, ignore_gti, fill_short_btis)
    if deadtime_correct == "fad":
        raise ValueError("FAD needs two detectors: use calc_fad_spectra")
    label = _spectrum_label(
        bintime,
        fftlen,
        normalization,
        emin=emin,
        emax=emax,
        lombscargle=lombscargle,
        fill_short_btis=fill_short_btis,
        deadtime_correct=deadtime_correct,
    )

    if outname is None:
        root = cn if (cn := common_name(lcfile1, lcfile2)) != "" else "cpds"
        outname = root + label + "_cpds" + HEN_FILE_EXTENSION

    if noclobber and os.path.exists(outname):
        warnings.warn("File exists, and noclobber option used. Skipping")
        return

    log.info(f"Loading file {lcfile1}...")
    ftype1, lc1 = get_file_type(lcfile1)
    log.info(f"Loading file {lcfile2}...")
    ftype2, lc2 = get_file_type(lcfile2)
    instr1 = lc1.instr
    instr2 = lc2.instr

    if ftype1 != ftype2:
        raise ValueError(
            "Please use similar data files for the two time "
            "series (e.g. both events or both light curves)"
        )

    # Before comparing the GTIs, the times have to start from the same date
    if lc1.mjdref != lc2.mjdref:
        lc2 = lc2.change_mjdref(lc1.mjdref)

    if deadtime_correct is not None:
        _check_deadtime_data(lc1, ftype1, deadtime_correct)
        _check_deadtime_data(lc2, ftype2, deadtime_correct)
    # All the photons cause dead time, not only the ones in the energy band
    all_times = [lc1.time, lc2.time]

    if (emin is not None or emax is not None) and (ftype1 != "events" or ftype2 != "events"):
        warnings.warn("Energy selection only makes sense for event lists")
    if ftype1 == "events":
        lc1, _ = filter_energy(lc1, emin, emax)
    if ftype2 == "events":
        lc2, _ = filter_energy(lc2, emin, emax)

    if hasattr(lc1, "dt"):
        assert lc1.dt == lc2.dt, "Light curves are sampled differently"

    if fill_short_btis is not None:
        lc1 = lc1.fill_bad_time_intervals(max_length=fill_short_btis)
        lc2 = lc2.fill_bad_time_intervals(max_length=fill_short_btis)

    lc1, lc2 = sync_gtis(lc1, lc2)
    if ignore_gti:
        lc1.gti = lc2.gti = np.asarray([[lc1.gti[0, 0], lc1.gti[-1, 1]]])

    if deadtime_correct is not None:
        rates = [_count_rate(lc, ftype1, lc.gti) for lc in (lc1, lc2)]
        total_rates = [
            _count_rate(lc, ftype1, lc.gti, times=times) for lc, times in zip((lc1, lc2), all_times)
        ]
        if np.any(np.greater(total_rates, rates)):
            _warn_deadtime_energy_selection()

    mjdref = lc1.mjdref

    if hasattr(lc1, "dt"):
        bintime = max(lc1.dt, bintime)

    if ftype1 != "events":
        bintime = None

    if lombscargle:
        cpds = LombScargleCrossspectrum(
            lc1,
            lc2,
            dt=bintime,
            norm=normalization.lower(),
        )
        save_all = False
    else:
        cpds = AveragedCrossspectrum(
            lc1,
            lc2,
            dt=bintime,
            segment_size=fftlen,
            save_all=save_dyn,
            norm=normalization.lower(),
        )

    if deadtime_correct is not None:
        _deadtime_model_correct_cpds(cpds, deadtime, rates, total_rates)

    if pdsrebin is not None and pdsrebin != 1:
        cpds = cpds.rebin(f=pdsrebin)

    cpds.instrs = instr1 + "," + instr2
    cpds.fftlen = fftlen
    cpds.back_phots = back_ctrate * fftlen
    cpds.mjdref = mjdref
    if not lombscargle:
        # Be sure that the errors on the phase lags (``lag_err``) are calculated, and saved in
        # the file: without the power spectra (``no_auxil``) it is not possible to do it later
        cpds.phase_lag()

    log.info(f"Saving CPDS to {outname}")
    save_pds(
        cpds,
        outname,
        save_all=save_all,
        save_dyn=save_dyn,
        save_lcs=save_lcs,
        no_auxil=no_auxil,
    )
    return outname


def _apply_fad(spectrum, fad_table, kind, info):
    """Put the powers corrected with FAD in a spectrum calculated in the normal way.

    ``kind`` is the name that Stingray gives to the spectrum in the FAD results.
    """
    corrected = np.asarray(fad_table[kind + "_unnorm"])
    if spectrum.m != fad_table.meta["M"] or corrected.size != spectrum.freq.size:
        raise ValueError("FAD and the uncorrected spectrum do not use the same data")
    # The normalization is a constant
    to_norm = np.sum(np.abs(spectrum.power)) / np.sum(np.abs(spectrum.unnorm_power))
    spectrum.unnorm_power = corrected
    spectrum.power = corrected * to_norm
    spectrum.unnorm_power_err = np.abs(spectrum.unnorm_power) / np.sqrt(spectrum.m)
    spectrum.power_err = np.abs(spectrum.power) / np.sqrt(spectrum.m)
    _set_attributes(spectrum, info)


@history.one_product()
def calc_fad_spectra(
    lcfile1,
    lcfile2,
    fftlen,
    do_calc_pds=True,
    do_calc_cpds=True,
    bintime=1,
    pdsrebin=1,
    outname=None,
    normalization="leahy",
    back_ctrate=0.0,
    noclobber=False,
    save_lcs=False,
    no_auxil=False,
    emin=None,
    emax=None,
):
    """Calculate the spectra of two identical detectors, corrected for dead time with FAD.

    FAD is the Fourier Amplitude Difference method (Bachetti & Huppenkothen 2018, ApJ, 853,
    L21). The variability of the source is the same in the two detectors, so it disappears
    from the difference of their Fourier transforms. What remains only depends on the noise,
    and tells how dead time changes it at each frequency.

    Parameters
    ----------
    lcfile1 : str
        The event list or light curve of the first detector
    lcfile2 : str
        The event list or light curve of the second detector
    fftlen : float
        The length of the chunks over which FFTs will be calculated, in seconds

    Other Parameters
    ----------------
    do_calc_pds : bool
        Save the power spectra of each detector, and of the sum of the two
    do_calc_cpds : bool
        Save the cross spectrum
    bintime : float
        The bin time. If different from that of the light curve, a rebinning is
        performed
    pdsrebin : int
        Rebin the spectra of this factor.
    outname : str
        Output file name for the cross spectrum
    normalization : str
        'Leahy', 'frac', 'rms', or any normalization accepted by ``stingray``.
        Default 'Leahy'
    back_ctrate : float
        The non-source count rate
    noclobber : bool
        If True, do not overwrite existing files
    save_lcs : bool
        If True, save the light curves with the cross spectrum
    no_auxil : bool
        If True, do not save the power spectra inside the cross spectrum
    emin : float, default None
        Minimum energy of the photons
    emax : float, default None
        Maximum energy of the photons

    Returns
    -------
    outnames : list of str
        The files written
    """
    norm = normalization.lower()
    label = _spectrum_label(
        bintime, fftlen, normalization, emin=emin, emax=emax, deadtime_correct="fad"
    )
    common_root = cn if (cn := common_name(lcfile1, lcfile2)) != "" else "cpds"

    outnames = {}
    if do_calc_pds:
        outnames["pds1"] = hen_root(lcfile1) + label + "_pds" + HEN_FILE_EXTENSION
        outnames["pds2"] = hen_root(lcfile2) + label + "_pds" + HEN_FILE_EXTENSION
        outnames["ptot"] = common_root + label + "_total_pds" + HEN_FILE_EXTENSION
        outdir = os.path.dirname(lcfile1)
        if os.path.dirname(common_root) == "":
            outnames["ptot"] = os.path.join(outdir, outnames["ptot"])
    if do_calc_cpds:
        outnames["cs"] = outname or common_root + label + "_cpds" + HEN_FILE_EXTENSION
    if noclobber:
        for kind, name in list(outnames.items()):
            if os.path.exists(name):
                warnings.warn(f"{name} exists, and noclobber option used. Skipping")
                outnames.pop(kind)
    if len(outnames) == 0:
        return []

    log.info(f"Loading file {lcfile1}...")
    ftype1, data1 = get_file_type(lcfile1)
    log.info(f"Loading file {lcfile2}...")
    ftype2, data2 = get_file_type(lcfile2)
    if ftype1 != ftype2:
        raise ValueError(
            "Please use similar data files for the two time "
            "series (e.g. both events or both light curves)"
        )
    instr1, instr2 = data1.instr, data2.instr
    if instr1 == instr2:
        warnings.warn(
            "The two files have the same instrument name. FAD only works with two "
            "independent detectors, not with two parts of the data from the same one"
        )

    for data in (data1, data2):
        _check_deadtime_data(data, ftype1, "fad")
    if emin is not None or emax is not None:
        if ftype1 == "events":
            data1, _ = filter_energy(data1, emin, emax)
            data2, _ = filter_energy(data2, emin, emax)
            _warn_deadtime_energy_selection()
        else:
            warnings.warn("Energy selection only makes sense for event lists")
    elif getattr(data1, "e_interval", None) is not None:
        _warn_deadtime_energy_selection()

    dt = bintime
    if ftype1 != "events":
        if data1.dt != data2.dt:
            raise ValueError("Light curves are sampled differently")
        dt = data1.dt

    # Before comparing the GTIs, the times have to start from the same date
    if data1.mjdref != data2.mjdref:
        data2 = data2.change_mjdref(data1.mjdref)
    data1, data2 = sync_gtis(data1, data2)

    rates = [_count_rate(data, ftype1, data.gti) for data in (data1, data2)]
    if abs(rates[0] - rates[1]) > FAD_MAX_RATE_DIFFERENCE * max(rates):
        warnings.warn(
            f"The count rates of the two files are very different ({rates[0]:.3g} and "
            f"{rates[1]:.3g} photons/s). FAD needs two identical detectors: the noise levels "
            "and the amplitude of the variability can be wrong by several percent"
        )
    if fftlen < FAD_MIN_SEGMENT_LENGTH:
        warnings.warn(
            f"With segments shorter than {FAD_MIN_SEGMENT_LENGTH} s, the noise level corrected "
            "with FAD is too high (about 3% with 8 s, 15% with 1 s). Please use a larger value "
            "of --fftlen"
        )

    # Slow to import, and only needed here
    from stingray.deadtime.fad import FAD

    fad_table = FAD(data1, data2, fftlen, dt=dt, norm=norm)
    n_segments = int(fad_table.meta["M"])
    if n_segments < FAD_MIN_SEGMENTS:
        warnings.warn(
            f"Only {n_segments} segments of data. FAD needs at least {FAD_MIN_SEGMENTS} to be "
            "reliable. Please use a smaller value of --fftlen"
        )
    info = dict(
        deadtime_correction="fad",
        deadtime_rate1=rates[0],
        deadtime_rate2=rates[1],
        fad_smoothing_length=float(fad_table.meta["smoothing_length"]),
        fad_delta=float(fad_table.meta["fad_delta"]),
        fad_is_compliant=bool(fad_table.meta["is_compliant"]),
    )

    def finalize(spectrum, name, **kwargs):
        if pdsrebin is not None and pdsrebin != 1:
            spectrum = spectrum.rebin(f=pdsrebin)
        spectrum.fftlen = fftlen
        spectrum.back_phots = back_ctrate * fftlen
        spectrum.mjdref = data1.mjdref
        if "cs" in outnames and name == outnames["cs"]:
            # Be sure that the errors on the phase lags are calculated, and saved in the file
            spectrum.phase_lag()
        log.info(f"Saving {name}")
        save_pds(spectrum, name, **kwargs)

    options = dict(dt=dt if ftype1 == "events" else None, segment_size=fftlen, norm=norm)

    def total():
        if ftype1 == "events":
            with warnings.catch_warnings():
                # The names of the instruments are different, of course
                warnings.filterwarnings("ignore", message="Attribute .* is different")
                return data1.join(data2, strategy="intersection")
        return data1 + data2

    for kind, get_data, instr in [
        ("pds1", lambda: data1, instr1),
        ("pds2", lambda: data2, instr2),
        ("ptot", total, f"{instr1}+{instr2}"),
    ]:
        if kind not in outnames:
            continue
        pds = AveragedPowerspectrum(get_data(), **options)
        _apply_fad(pds, fad_table, kind, info)
        pds.instr = instr
        finalize(pds, outnames[kind], no_auxil=no_auxil, save_lcs=save_lcs)

    if "cs" in outnames:
        cpds = AveragedCrossspectrum(data1, data2, **options)
        _apply_fad(cpds.pds1, fad_table, "pds1", info)
        _apply_fad(cpds.pds2, fad_table, "pds2", info)
        _apply_fad(cpds, fad_table, "cs", info)
        cpds._calculate_errors()
        cpds.instrs = instr1 + "," + instr2
        finalize(cpds, outnames["cs"], no_auxil=no_auxil, save_lcs=save_lcs)

    return list(outnames.values())


def calc_fspec(
    files,
    fftlen,
    do_calc_pds=True,
    do_calc_cpds=True,
    save_dyn=False,
    no_auxil=False,
    save_lcs=False,
    bintime=1,
    pdsrebin=1,
    outroot=None,
    normalization="leahy",
    back_ctrate=0.0,
    noclobber=False,
    ignore_instr=False,
    save_all=False,
    emin=None,
    emax=None,
    ignore_gti=False,
    lombscargle=False,
    fill_short_btis=None,
    deadtime_correct=None,
    deadtime=None,
):
    r"""Calculate the frequency spectra: the PDS, the cospectrum, ...

    Parameters
    ----------
    files : list of str
        List of input file names
    fftlen : float
        length of chunks to perform the FFT on.

    Returns
    -------
    failed : list of str
        The inputs that could not be processed (an empty list if all went well).
        Their output files were not written.

    Other Parameters
    ----------------
    save_dyn : bool
        If True, save the dynamical power spectrum
    bintime : float
        The bin time. If different from that of the light curve, a rebinning is
        performed
    pdsrebin : int
        Join this number of frequency bins together.
    normalization : str
        'Leahy' [3] or 'rms' [4] [5]. Default 'Leahy'.
    back_ctrate : float
        The non-source count rate
    noclobber : bool
        If True, do not overwrite existing files
    outroot : str
        Output file name root
    ignore_instr : bool
        Ignore instruments; files are alternated in the two channels
    emin : float, default None
        Minimum energy of the photons
    emax : float, default None
        Maximum energy of the photons
    lombscargle : bool
        Use the Lomb-Scargle periodogram instead of AveragedPowerspectrum
    deadtime_correct : str, default None
        Method to correct for dead time: "fad" or "model"
    deadtime : float, default None
        Dead time in seconds, for ``deadtime_correct="model"``

    References
    ----------
    [3] Leahy et al. 1983, ApJ, 266, 160.

    [4] Belloni & Hasinger 1990, A&A, 230, 103

    [5] Miyamoto et al. 1991, ApJ, 383, 784

    """
    log.info(f"Using {normalization} normalization")

    # Inputs that could not be processed: their output file is not written
    failed = []

    use_fad = deadtime_correct == "fad"
    _check_deadtime_options(
        deadtime_correct,
        deadtime,
        lombscargle=lombscargle,
        ignore_gti=ignore_gti,
        fill_short_btis=fill_short_btis,
        save_dynamical=save_dyn or save_all,
    )
    if use_fad and len(files) < 2:
        raise ValueError(
            "FAD needs pairs of files, from two identical detectors. "
            "With one file, use --deadtime-correct model"
        )

    if do_calc_pds and not use_fad:
        for f in files:
            try:
                calc_pds(
                    f,
                    fftlen=fftlen,
                    save_dyn=save_dyn,
                    no_auxil=no_auxil,
                    save_lcs=save_lcs,
                    bintime=bintime,
                    pdsrebin=pdsrebin,
                    normalization=normalization.lower(),
                    back_ctrate=back_ctrate,
                    noclobber=noclobber,
                    save_all=save_all,
                    emin=emin,
                    emax=emax,
                    ignore_gti=ignore_gti,
                    lombscargle=lombscargle,
                    fill_short_btis=fill_short_btis,
                    deadtime_correct=deadtime_correct,
                    deadtime=deadtime,
                )
            except Exception as e:
                log.debug(traceback.format_exc())
                log.error(f"Error in {f}: {e}")
                failed.append(f)

    if (not do_calc_cpds and not use_fad) or len(files) < 2:
        return failed

    if ignore_instr:
        files1 = files[0::2]
        files2 = files[1::2]
    else:
        log.info("Sorting file list")
        sorted_files = sort_files(files)

        warnings.warn(
            "Beware! For cpds and derivatives, I assume that the "
            "files are from only two instruments and in pairs "
            "(even in random order)"
        )

        instrs = list(sorted_files.keys())
        if use_fad and (
            len(instrs) != 2 or len(sorted_files[instrs[0]]) != len(sorted_files[instrs[1]])
        ):
            raise ValueError(
                "FAD needs pairs of files, from two identical detectors. These files come from: "
                + ", ".join(
                    f"{instr} ({len(names)} files)" for instr, names in sorted_files.items()
                )
            )

        files1 = sorted_files[instrs[0]]
        files2 = sorted_files[instrs[1]]

    assert len(files1) == len(files2), "An even number of files is needed"

    argdict = dict(
        fftlen=fftlen,
        save_dyn=save_dyn,
        no_auxil=no_auxil,
        save_lcs=save_lcs,
        bintime=bintime,
        pdsrebin=pdsrebin,
        normalization=normalization.lower(),
        back_ctrate=back_ctrate,
        noclobber=noclobber,
        save_all=save_all,
        emin=emin,
        emax=emax,
        ignore_gti=ignore_gti,
        lombscargle=lombscargle,
        fill_short_btis=fill_short_btis,
        deadtime_correct=deadtime_correct,
        deadtime=deadtime,
    )
    if use_fad:
        argdict = dict(
            fftlen=fftlen,
            do_calc_pds=do_calc_pds,
            do_calc_cpds=do_calc_cpds,
            no_auxil=no_auxil,
            save_lcs=save_lcs,
            bintime=bintime,
            pdsrebin=pdsrebin,
            normalization=normalization.lower(),
            back_ctrate=back_ctrate,
            noclobber=noclobber,
            emin=emin,
            emax=emax,
        )

    funcargs = []

    for i_f, f in enumerate(files1):
        f1, f2 = f, files2[i_f]

        outdir = os.path.dirname(f1)
        if outdir == "":
            outdir = os.getcwd()

        outname = None
        outr = outroot

        if len(files1) > 1 and outroot is None:
            outr = common_name(f1, f2, default=f"{i_f}")

        if outr is not None:
            deadtime_label = DEADTIME_LABELS.get(deadtime_correct, "")
            outname = os.path.join(
                outdir,
                outr.replace(HEN_FILE_EXTENSION, "")
                + deadtime_label
                + "_cpds"
                + HEN_FILE_EXTENSION,
            )

        funcargs.append([f1, f2, outname, argdict])

    for f1, f2, outname, kwargs in funcargs:
        try:
            if use_fad:
                calc_fad_spectra(f1, f2, outname=outname, **kwargs)
            else:
                calc_cpds(f1, f2, outname=outname, **kwargs)
        except Exception as e:
            log.debug(traceback.format_exc())
            log.error(f"Error in {f1}/{f2}: {e}")
            failed.append(f"{f1}/{f2}")

    return failed


@history.command("HENfspec")
def main(args=None):
    """Main function called by the `HENfspec` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args, set_up_logging

    description = (
        "Create frequency spectra (PDS, CPDS, cospectrum) "
        "starting from light curves or event lists. "
        "Files are processed one after the other; use HENparfspec to split a "
        "single long observation over several processors"
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of light curve or event files", nargs="+")
    parser.add_argument(
        "-b",
        "--bintime",
        type=float,
        default=1 / 4096,
        help=(
            "Light curve bin time; if negative, interpreted"
            " as negative power of 2."
            " Default: 2^-12, or keep input lc bin time"
            " (whatever is larger)"
        ),
    )
    parser.add_argument(
        "-r",
        "--rebin",
        type=int,
        default=1,
        help=(
            "Number of frequency bins to join together. For other types of rebinning, use "
            "HENrebin. Default: 1, no rebinning"
        ),
    )
    parser.add_argument(
        "-f",
        "--fftlen",
        type=float,
        default=512,
        help="Length of FFTs. Default: 512 s",
    )
    parser.add_argument(
        "--fill-short-btis",
        default=None,
        type=float,
        help=(
            "Fill bad time intervals shorter than this number of seconds "
            "with simulated data. Default: do not fill"
        ),
    )
    parser.add_argument(
        "-k",
        "--kind",
        type=str,
        default="PDS,CPDS",
        help=(
            "Spectra to calculate, as comma-separated list"
            " (Accepted: PDS and CPDS;"
            ' Default: "PDS,CPDS").'
            " The cospectrum and the time lags are both properties of the CPDS,"
            " and are obtained from it with HENplot and HENlags"
        ),
    )
    parser.add_argument(
        "--norm",
        type=str,
        default="leahy",
        help=(
            "Normalization to use"
            " (Accepted: leahy, frac, abs, none, rms, where rms is an alias"
            ' for frac; Default: "leahy")'
        ),
    )
    parser.add_argument(
        "--noclobber",
        help="Do not overwrite existing files",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "-o",
        "--outroot",
        type=str,
        default=None,
        help="Root of output file names for CPDS only",
    )
    parser.add_argument(
        "--back",
        help=("Estimated background (non-source) count rate"),
        default=0.0,
        type=float,
    )
    parser.add_argument(
        "--save-dyn",
        help="save dynamical power spectrum",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--ignore-instr",
        help="Ignore instrument names in channels",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--ignore-gtis",
        help="Ignore GTIs. USE AT YOUR OWN RISK",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--save-all",
        help=(
            "Save all information contained in spectra, including light curves "
            "and dynamical spectra."
        ),
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--save-lcs",
        help="Save all information contained in spectra, including light curves.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--no-auxil",
        help="Do not save auxiliary spectra (e.g. pds1 and pds2 of cross spectrum)",
        default=False,
        action="store_true",
    )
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
    parser.add_argument(
        "--lombscargle",
        help="Use Lomb-Scargle periodogram or cross spectrum (will ignore segment_size)",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--deadtime-correct",
        choices=["fad", "model"],
        default=None,
        help=(
            "Correct the spectra for dead time (the short time after each photon when the "
            "detector is blind). fad: compare two identical detectors, such as the two of "
            "NuSTAR; it needs pairs of files. model: divide by the noise expected from the count "
            "rate and the dead time; it needs --deadtime. Default: no correction"
        ),
    )
    parser.add_argument(
        "--deadtime",
        type=float,
        default=None,
        help="Dead time in seconds, for --deadtime-correct model. E.g. 0.0025 for NuSTAR",
    )
    _add_default_args(parser, ["loglevel", "debug"])

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)

    set_up_logging(args)

    bintime = interpret_bintime(args.bintime)

    fftlen = args.fftlen
    pdsrebin = args.rebin
    normalization = args.norm.lower()
    if normalization not in [
        "frac",
        "abs",
        "leahy",
        "none",
        "rms",
    ]:
        warnings.warn("Beware! Unknown normalization!", AstropyUserWarning)
        normalization = "leahy"
    if normalization == "rms":
        normalization = "frac"

    do_cpds = do_pds = False
    for k in args.kind.split(","):
        if k == "PDS":
            do_pds = True
        elif k == "CPDS":
            do_cpds = True
        else:
            parser.error(f"Unknown spectrum kind: {k}. Accepted values: PDS, CPDS")

    try:
        _check_deadtime_options(
            args.deadtime_correct,
            args.deadtime,
            lombscargle=args.lombscargle,
            ignore_gti=args.ignore_gtis,
            fill_short_btis=args.fill_short_btis,
            save_dynamical=args.save_dyn or args.save_all,
        )
    except ValueError as e:
        parser.error(str(e))

    failed = calc_fspec(
        args.files,
        fftlen,
        do_calc_pds=do_pds,
        do_calc_cpds=do_cpds,
        bintime=bintime,
        pdsrebin=pdsrebin,
        outroot=args.outroot,
        normalization=normalization,
        back_ctrate=args.back,
        noclobber=args.noclobber,
        ignore_instr=args.ignore_instr,
        save_all=args.save_all,
        save_dyn=args.save_dyn,
        save_lcs=args.save_lcs,
        no_auxil=args.no_auxil,
        emin=args.emin,
        emax=args.emax,
        ignore_gti=args.ignore_gtis,
        fill_short_btis=args.fill_short_btis,
        lombscargle=args.lombscargle,
        deadtime_correct=args.deadtime_correct,
        deadtime=args.deadtime,
    )

    if failed:
        log.error(f"{len(failed)} input(s) could not be processed: {', '.join(failed)}")
        return 1
