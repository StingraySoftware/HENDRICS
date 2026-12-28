# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Functions to calculate time lags and coherence from cross spectra."""

import os
import warnings

import numpy as np
from stingray import AveragedCrossspectrum
from stingray.fourier import intrinsic_coherence, raw_coherence

from astropy import log
from astropy import units as u
from astropy.table import Column, Table

from .base import hen_root
from .io import load_pds, save_as_qdp

# Name, unit and description of the columns of the table with lags and coherence
LAG_TABLE_COLUMNS = [
    ("frequency", u.Hz, "Center of the frequency bin"),
    ("frequency_width", u.Hz, "Width of the frequency bin"),
    ("n_averages", None, "Number of powers averaged in the bin"),
    ("time_lag", u.s, "Time lag; if positive, the first light curve is late"),
    ("time_lag_err", u.s, "Error on the time lag"),
    ("phase_lag", u.rad, "Phase lag, between -pi and pi"),
    ("phase_lag_err", u.rad, "Error on the phase lag"),
    ("raw_coherence", None, "Coherence, including the photon noise"),
    ("raw_coherence_err", None, "Error on the raw coherence"),
    ("intrinsic_coherence", None, "Coherence, after subtracting the photon noise"),
    (
        "intrinsic_coherence_err",
        None,
        "Error on the intrinsic coherence: half the width of its 1-sigma interval",
    ),
    ("intrinsic_coherence_low", None, "Lower end of the 1-sigma interval"),
    ("intrinsic_coherence_high", None, "Upper end of the 1-sigma interval"),
]


def _is_averaged_cross(cross):
    """Tell if this is an averaged cross spectrum (power spectra inherit from it)."""
    return isinstance(cross, AveragedCrossspectrum) and cross.type == "crossspectrum"


def _has_channel_spectra(cross):
    """Tell if the power spectra of the two channels are available."""
    return hasattr(cross, "pds1") and hasattr(cross, "pds2")


def is_consistent(spectrum):
    """Tell if all the quantities in a spectrum come from the same data.

    Old versions of ``HENsumfspec`` only averaged ``power``, and all the rest was from the first
    file. In this case, ``power`` is not proportional to ``unnorm_power``. In a cross spectrum,
    they have different phases.

    In the new sums this can also happen, if the count rates of the files are different, but
    everything was averaged. We recognize them because they have the attribute ``m_files``.

    Examples
    --------
    >>> cross = AveragedCrossspectrum()
    >>> cross.m, cross.unnorm_power = 10, np.array([10 + 1j, 5 - 2j])
    >>> cross.power = cross.unnorm_power / 10
    >>> is_consistent(cross)
    True
    >>> cross.power = cross.power + 0.1j
    >>> is_consistent(cross)
    False
    >>> cross.m_files = [5, 5]
    >>> is_consistent(cross)
    True

    If there is only the real part, we cannot tell.

    >>> del cross.m_files
    >>> cross.power = cross.power.real
    >>> is_consistent(cross)
    True
    """
    if hasattr(spectrum, "m_files") or getattr(spectrum, "unnorm_power", None) is None:
        return True
    power, unnorm_power = np.asarray(spectrum.power), np.asarray(spectrum.unnorm_power)
    if spectrum.type == "powerspectrum":
        factor = np.nansum(power) / np.nansum(unnorm_power)
        return np.allclose(power, factor * unnorm_power, rtol=1e-3, atol=0, equal_nan=True)
    if any(
        hasattr(spectrum, name) and not np.array_equal(getattr(spectrum, name).m, spectrum.m)
        for name in ("pds1", "pds2")
    ):
        return False
    if not np.iscomplexobj(power):
        return True
    difference = np.angle(power * np.conj(unnorm_power))
    return np.allclose(difference, 0, atol=1e-6)


def _time_lag(cross):
    """Get the time lags and their errors, or None if there are no errors."""
    if (
        _is_averaged_cross(cross)
        and not _has_channel_spectra(cross)
        and np.size(getattr(cross, "lag_err", None)) != np.size(cross.freq)
    ):
        # Rebinned spectrum without the power spectra of the two channels: Stingray cannot
        # calculate the errors
        return np.angle(cross.unnorm_power) / (2 * np.pi * cross.freq), None

    lag = cross.time_lag()
    # ``AveragedCrossspectrum`` returns a (lag, lag_err) pair; a single or
    # Lomb-Scargle cross spectrum has no ensemble to take errors from and
    # returns the lags alone, as a bare array.
    if isinstance(lag, tuple):
        return lag
    return lag, None


def _noise_is_too_low(cross):
    """Tell if the powers are significantly below the theoretical noise, as with dead time."""
    if cross.err_dist != "poisson":
        return False
    limit = 1 - 5 / np.sqrt(cross.m)
    # The theoretical noise of the unnormalized power is the number of photons
    return np.any(cross.pds1.unnorm_power < limit * cross.nphots1) or np.any(
        cross.pds2.unnorm_power < limit * cross.nphots2
    )


def _measure_noise(pds, noise_interval):
    """Average the (unnormalized) power in a frequency interval."""
    good = (pds.freq >= noise_interval[0]) & (pds.freq <= noise_interval[1])
    if not np.any(good):
        raise ValueError(
            f"No frequencies between {noise_interval[0]} and {noise_interval[1]} Hz. "
            f"The spectrum goes from {pds.freq[0]} to {pds.freq[-1]} Hz"
        )
    weights = np.broadcast_to(pds.m, pds.freq.shape)[good]
    return np.average(np.real(pds.unnorm_power[good]), weights=weights)


def _calculate_coherence(cross, noise_interval=None):
    """Calculate raw and intrinsic coherence, with errors, using Stingray.

    The noise is the theoretical one, or it is measured in ``noise_interval``.
    """
    if noise_interval is None:
        raw = cross.raw_coherence()
        intrinsic = cross.intrinsic_coherence(return_interval=True)
    else:
        noise = [_measure_noise(pds, noise_interval) for pds in (cross.pds1, cross.pds2)]
        args = [
            cross.unnorm_power,
            cross.pds1.unnorm_power,
            cross.pds2.unnorm_power,
            *noise,
            cross.m,
        ]
        raw = raw_coherence(*args, return_uncertainty=True)
        intrinsic = intrinsic_coherence(*args, return_interval=True)

    coherence, low, high = intrinsic
    return {
        "raw_coherence": raw[0],
        "raw_coherence_err": raw[1],
        "intrinsic_coherence": coherence,
        "intrinsic_coherence_err": (high - low) / 2,
        "intrinsic_coherence_low": low,
        "intrinsic_coherence_high": high,
    }


def lag_table(cross, noise_interval=None, label="This spectrum"):
    """Make a table with the lags and the coherence of a cross spectrum.

    What cannot be calculated is NaN, and a warning says why.

    Parameters
    ----------
    cross : :class:`stingray.Crossspectrum` or one of its subclasses
        The cross spectrum. The errors and the coherence need an averaged cross spectrum,
        with the power spectra of the two channels.

    Other Parameters
    ----------------
    noise_interval : (float, float), default None
        Measure the photon noise between these frequencies, in Hz. By default, use the
        theoretical value, that is wrong if there is dead time.
    label : str
        How to call the spectrum in the warnings (e.g. the name of the file)

    Returns
    -------
    table : :class:`astropy.table.Table`
    """
    freq = np.asarray(cross.freq)
    m = np.broadcast_to(cross.m, freq.shape)
    results = {
        "frequency": freq,
        # After a geometrical rebinning, k is the number of bins of width df joined together
        "frequency_width": np.broadcast_to(cross.df * cross.k, freq.shape),
        "n_averages": m,
    }

    problem = None
    if not is_consistent(cross):
        problem = (
            "it seems the sum of more spectra, made by an old version of HENsumfspec, that only "
            "averaged the normalized powers. The lags in the .qdp file are wrong: they are those of "
            "the first spectrum. Lags and coherence are NaN in the table. Please run HENsumfspec "
            "again"
        )
    else:
        phase_lag = np.angle(cross.unnorm_power)
        results["phase_lag"] = phase_lag
        results["time_lag"] = phase_lag / (2 * np.pi * freq)
        if not _is_averaged_cross(cross):
            problem = (
                "it is not an averaged cross spectrum. Errors and coherence are NaN in the table"
            )
        elif not _has_channel_spectra(cross):
            problem = (
                "it does not contain the power spectra of the two channels (was it made with "
                "--no-auxil?). Errors and coherence are NaN in the table"
            )

    if problem is not None:
        warnings.warn(f"{label}: {problem}")
    else:
        # HENfspec saves here the error on the time lag, but Stingray expects the one on the
        # phase lag. Without it, Stingray calculates it again.
        if hasattr(cross, "lag_err"):
            del cross.lag_err
        _, results["phase_lag_err"] = cross.phase_lag()
        _, results["time_lag_err"] = cross.time_lag()

        if noise_interval is None and _noise_is_too_low(cross):
            warnings.warn(
                f"{label}: the photon noise is lower than expected, probably because of dead time. "
                "The intrinsic coherence is wrong. Try again with --noise-interval"
            )
        coherence = _calculate_coherence(cross, noise_interval)
        # The coherence of a single pair of powers is always 1, whatever the signal
        for key, value in coherence.items():
            results[key] = np.where(m > 1, value, np.nan)

    table = Table()
    for name, unit, description in LAG_TABLE_COLUMNS:
        values = np.asarray(results.get(name, np.full(freq.shape, np.nan)), dtype=np.float64)
        if name == "n_averages":
            values = np.rint(values).astype(int)
        table[name] = Column(values, unit=unit, description=description)

    instruments = getattr(cross, "instrs", None) or getattr(cross, "instr", None) or "unknown"
    table.meta["instruments"] = [str(instr) for instr in str(instruments).split(",")]
    table.meta["photon_noise"] = "theoretical"
    if noise_interval is not None:
        table.meta["photon_noise"] = "measured"
        table.meta["noise_interval"] = [float(f) for f in noise_interval]
    return table


def main(args=None):
    import argparse

    from .base import _add_default_args

    description = (
        "Calculate the time lags of cross spectra, and save them to a qdp file. Also save a "
        "table with time lags, phase lags and coherence to a file ending with _lags.ecsv. The "
        "coherence tells if the lags can be trusted: 1 if the two light curves change together, "
        "0 if their changes are not related"
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of files", nargs="+")
    parser.add_argument(
        "--noise-interval",
        nargs=2,
        type=float,
        default=None,
        metavar=("FMIN", "FMAX"),
        help=(
            "Measure the photon noise between these two frequencies (in Hz), and use it for the "
            "coherence. Choose frequencies where the source is not variable. By default, use "
            "the theoretical noise, that is wrong if there is dead time. It does not change the "
            "lags"
        ),
    )

    _add_default_args(parser, ["loglevel", "debug"])

    args = parser.parse_args(args)

    if args.debug:
        args.loglevel = "DEBUG"

    log.setLevel(args.loglevel)
    filelist = []
    tablelist = []
    for fname in args.files:
        cross = load_pds(fname)

        lag, lag_err = _time_lag(cross)
        out = hen_root(fname) + "_lags.qdp"
        save_as_qdp([cross.freq, lag], [None, lag_err], filename=out)
        filelist.append(out)

        table = lag_table(cross, noise_interval=args.noise_interval, label=fname)
        table.meta["input_file"] = os.path.basename(fname)
        out = hen_root(fname) + "_lags.ecsv"
        table.write(out, overwrite=True)
        tablelist.append(out)

    return filelist + tablelist
