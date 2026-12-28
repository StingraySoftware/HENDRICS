import os
import warnings

import numpy as np
from stingray import Powerspectrum

from astropy import log
from astropy.table import Table

from . import history
from .io import HEN_FILE_EXTENSION, load_model, load_pds, save_model, save_pds

# Number of times that the fit of a cross spectrum is repeated, to keep the best
N_CROSS_FITS = 5


def _fit_cospectrum(spectrum, model, **kwargs):
    """Fit the real part of a cross spectrum, and choose the best of a few attempts.

    Stingray starts each fit close to the values in the model, but not
    exactly there: it moves them at random. In the cospectrum, where the
    data can be negative, some of these fits end very far from the data,
    even with good starting values. So we repeat the fit, and we keep the
    one with the highest likelihood (or posterior probability, if there are
    priors).
    """
    error = spectrum.power_err
    if error is None or not np.all(np.real(error) > 0):
        raise ValueError(
            "This cross spectrum has no valid error bars (power_err), so it cannot be fitted. "
            "Calculate it with HENfspec, without --lombscargle"
        )
    from stingray.modeling import fit_crossspectrum

    fits = [fit_crossspectrum(spectrum, model.copy(), **kwargs) for _ in range(N_CROSS_FITS)]
    return min(fits, key=lambda fit: fit[1].result)


def _is_sum(model):
    """Check that a model is a single component, or a sum of components."""
    if model.n_submodels == 1:
        return True
    return model.op == "+" and _is_sum(model.left) and _is_sum(model.right)


def _lorentzian_integral(amplitude, x_0, fwhm):
    """Integral of a Lorentzian over the frequencies from 0 to infinity, and its derivatives.

    If the peak is narrow and far from 0, this is the same as the integral
    over all the axis, ``amplitude * pi * fwhm / 2``.

    Examples
    --------
    >>> integral, _ = _lorentzian_integral(2, 0, 3)
    >>> assert np.isclose(integral, 2 * np.pi * 3 / 4)  # Half of the total
    >>> integral, _ = _lorentzian_integral(2, 1e6, -3)
    >>> assert np.isclose(integral, 2 * np.pi * 3 / 2)
    """
    half_width = np.abs(fwhm) / 2
    ratio = x_0 / half_width
    angle = np.pi / 2 + np.arctan(ratio)
    derivatives = [
        half_width * angle,
        amplitude / (1 + ratio**2),
        amplitude * (angle - ratio / (1 + ratio**2)) * np.sign(fwhm) / 2,
    ]
    return amplitude * half_width * angle, np.array(derivatives)


def _propagated_error(derivatives, cov):
    """Error of a function of the parameters, from its derivatives and the covariance matrix.

    If the errors of the parameters cancel out, the result should be 0. But the rounding of
    the numbers can give a very small negative variance, whose square root is NaN: here, we
    treat it as 0. Larger negative values mean that the matrix is wrong, and still give NaN.

    Examples
    --------
    >>> cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    >>> assert np.isclose(_propagated_error(np.array([1, 1]), cov), 2)
    >>> rounded = np.array([[1.0, 1 + 1e-15], [1 + 1e-15, 1.0]])
    >>> assert _propagated_error(np.array([1, -1]), rounded) == 0
    >>> with np.errstate(invalid="ignore"):
    ...     assert np.isnan(_propagated_error(np.array([1, -1]), np.array([[1, 2], [2, 1]])))
    """
    variance = derivatives @ cov @ derivatives
    typical_size = np.abs(derivatives) @ np.abs(cov) @ np.abs(derivatives)
    if -1e-10 * typical_size <= variance < 0:
        return 0.0
    return np.sqrt(variance)


def _covariance_of_all_parameters(model, free, cov):
    """Covariance matrix of all the parameters of a model, also the fixed and the tied ones.

    Fixed parameters have no errors. The tied parameters are functions of
    the others: we see how much they change when we change each free
    parameter by a small fraction of its error.
    """
    cov = np.asarray(cov, dtype=float)
    names = list(model.param_names)
    tied = [name for name in names if model.tied[name] and not model.fixed[name]]
    derivatives = np.zeros((len(names), len(free)))
    for j, name in enumerate(free):
        derivatives[names.index(name), j] = 1
        if not tied:
            continue
        step = 0.01 * np.sqrt(cov[j, j])
        values = []
        for shift in (step, -step):
            shifted = model.copy()
            setattr(shifted, name, getattr(model, name).value + shift)
            for tied_name in tied:
                setattr(shifted, tied_name, shifted.tied[tied_name](shifted))
            values.append([getattr(shifted, tied_name).value for tied_name in tied])
        slopes = (np.array(values[0]) - np.array(values[1])) / (2 * step)
        derivatives[[names.index(tied_name) for tied_name in tied], j] = slopes
    return derivatives @ cov @ derivatives.T


def _best_fit_table(res, norm=None):
    """Make a table with the results of a fit.

    Parameters
    ----------
    res : `stingray.modeling.OptimizationResults`
        The results of the fit
    norm : str
        The normalization of the spectrum. The fractional r.m.s. amplitude of
        the Lorentzians is only calculated if it is ``"frac"``

    Returns
    -------
    table : `astropy.table.Table`
        One row for each parameter, and for each quantity calculated from them.
        The quality of the fit is in the metadata.
    """
    from astropy.modeling.models import Lorentz1D

    model = res.model
    names = list(model.param_names)
    free = [name for name in names if not (model.fixed[name] or model.tied[name])]
    values = np.array([getattr(model, name).value for name in names], dtype=float)
    rows = []

    with np.errstate(invalid="ignore", divide="ignore"):
        cov = _covariance_of_all_parameters(model, free, res.cov)

        def add_row(name, value, derivatives, kind):
            """Add a row, with the error from the derivatives with respect to the parameters."""
            error = np.nan if kind == "fixed" else _propagated_error(derivatives, cov)
            rows.append((name, value, error, kind))

        for i, name in enumerate(names):
            kind = "fixed" if model.fixed[name] else "tied" if model.tied[name] else "free"
            add_row(name, values[i], np.eye(len(names))[i], kind)

        for i in range(model.n_submodels):
            component, suffix = (model, "") if model.n_submodels == 1 else (model[i], f"_{i}")
            if not isinstance(component, Lorentz1D):
                continue
            index = [names.index(par + suffix) for par in ("amplitude", "x_0", "fwhm")]
            amplitude, x_0, fwhm = values[index]
            # A Lorentzian does not change if we change the sign of the width
            name, _, error, kind = rows[index[2]]
            rows[index[2]] = (name, np.abs(fwhm), error, kind)

            if not (model.fixed["x_0" + suffix] and x_0 == 0):
                derivatives = np.zeros(len(names))
                derivatives[index] = [0, 1 / np.abs(fwhm), -x_0 / (fwhm * np.abs(fwhm))]
                add_row("Q" + suffix, x_0 / np.abs(fwhm), derivatives, "calculated")

            integral, slopes = _lorentzian_integral(amplitude, x_0, fwhm)
            if norm == "frac" and _is_sum(model) and integral > 0:
                rms = np.sqrt(integral)
                derivatives = np.zeros(len(names))
                derivatives[index] = slopes / (2 * rms)
                add_row("rms" + suffix, rms, derivatives, "calculated")

    table = Table(rows=rows, names=["name", "value", "error", "type"])
    table.meta.update(
        {
            "n_bins": int(np.size(res.mfit)),
            "dof": int(res.dof),
            "deviance": float(res.deviance),
            "aic": float(res.aic),
            "bic": float(res.bic),
        }
    )
    return table


def _print_best_fit_table(table):
    """Print the results of a fit."""
    from stingray.modeling.parameterestimation import UNRELIABLE_ERRORS

    meta = table.meta
    printed = table.copy()
    for col in ["value", "error"]:
        printed[col].info.format = ".5g"
    print(f"\nBest fit of {meta['file']} ({meta['spectrum']}, {meta['norm']} normalization):\n")
    print("\n".join(printed.pformat(max_lines=-1, max_width=-1)))
    print(f"\nFrequency bins: {meta['n_bins']}; degrees of freedom: {meta['dof']}")
    print(f"Deviance, -2 log(likelihood): {meta['deviance']:.2f}")
    print(f"Akaike Information Criterion (AIC): {meta['aic']:.2f}")
    print(f"Bayesian Information Criterion (BIC): {meta['bic']:.2f}")
    if not meta["errors_reliable"]:
        print(f"WARNING! {UNRELIABLE_ERRORS}: see the warnings of the fit")


@history.command("HENmodel")
def main_model(args=None):
    """Main function called by the `HENmodel` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args

    description = (
        "Fit frequency spectra (PDS, CPDS) with user-defined models. Of the cross spectra "
        "(CPDS), only the real part (the cospectrum) is fitted. The best-fit "
        "parameters and their errors are printed, and saved in a file ending with _bestfit.ecsv"
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of (C)PDS files", nargs="+")
    parser.add_argument(
        "-m",
        "--modelfile",
        type=str,
        help="File containing an Astropy model with or without constraints",
    )
    parser.add_argument(
        "--fitmethod",
        type=str,
        default="L-BFGS-B",
        help="Any scipy-compatible fit method",
    )
    parser.add_argument(
        "--frequency-interval",
        type=float,
        nargs="+",
        default=None,
        help="Select frequency interval(s) to fit. Must be "
        "an even number of frequencies in Hz, like "
        '"--frequency-interval 0 2" or '
        '"--frequency-interval 0 2 5 10", meaning that '
        "the spectrum will be fitted between 0 and 2 Hz, "
        "or using the intervals 0-2 Hz and 5-10 Hz.",
    )

    _add_default_args(parser, ["loglevel", "debug"])

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)

    if args.debug:
        args.loglevel = "DEBUG"

    freqs = args.frequency_interval
    if freqs is not None and len(freqs) % 2 != 0:
        raise ValueError("Invalid number of frequencies specified")

    # Slow to import: not needed to print the help
    from stingray.modeling import fit_powerspectrum
    from stingray.modeling.parameterestimation import UNRELIABLE_ERRORS

    log.setLevel(args.loglevel)
    model, kind, constraints = load_model(args.modelfile)
    if kind != "Astropy":
        raise TypeError("At the moment, only Astropy models are accepted")

    for f in history.one_at_a_time(args.files):
        root = os.path.splitext(f)[0]
        spectrum = load_pds(f)

        # The fit is done on the (possibly frequency-filtered) spectrum, but the
        # full spectrum is what gets saved, with the best-fit model attached.
        spectrum_filt = spectrum
        if freqs is not None:
            good = np.zeros(len(spectrum.freq), dtype=bool)
            for f0, f1 in zip(freqs[::2], freqs[1::2]):
                local_good = (spectrum.freq >= f0) & (spectrum.freq < f1)
                good[local_good] = True

            # This filters all arrays, including the number of averaged powers ``m``,
            # that is different in each bin if the spectrum is rebinned logarithmically
            spectrum_filt = spectrum.apply_mask(good)

        priors = None
        max_post = False

        if constraints is not None and "priors" in constraints:
            priors = constraints["priors"]
            max_post = True

        # The fit starts from the values in the model. Stingray leaves out by itself the
        # parameters that are fixed or tied
        # Power spectra are a special type of cross spectra in Stingray, not the opposite
        is_power = isinstance(spectrum, Powerspectrum)
        fit_function = fit_powerspectrum if is_power else _fit_cospectrum
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always")
            _, res = fit_function(
                spectrum_filt,
                model,
                max_post=max_post,
                priors=priors,
                fitmethod=args.fitmethod,
            )
        for warning in fit_warnings:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )

        table = _best_fit_table(res, norm=spectrum.norm)
        table.meta["file"] = f
        table.meta["spectrum"] = "power spectrum" if is_power else "cospectrum"
        table.meta["norm"] = spectrum.norm
        table.meta["fit_method"] = args.fitmethod
        table.meta["frequency_interval"] = freqs
        table.meta["errors_reliable"] = not any(
            UNRELIABLE_ERRORS in str(warning.message) for warning in fit_warnings
        )
        _print_best_fit_table(table)
        table.write(root + "_bestfit.ecsv", format="ascii.ecsv", overwrite=True)

        save_model(res.model, root + "_bestfit.p")
        spectrum.best_fits = [res.model]
        log.info("Best-fit model:")
        log.info(res.model)
        save_pds(spectrum, root + "_fit" + HEN_FILE_EXTENSION)
