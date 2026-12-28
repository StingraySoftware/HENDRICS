import os

import numpy as np
from stingray import Powerspectrum
from stingray.modeling import fit_crossspectrum, fit_powerspectrum

from astropy import log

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
    fits = [fit_crossspectrum(spectrum, model.copy(), **kwargs) for _ in range(N_CROSS_FITS)]
    return min(fits, key=lambda fit: fit[1].result)


def main_model(args=None):
    """Main function called by the `HENmodel` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args

    description = (
        "Fit frequency spectra (PDS, CPDS) with user-defined models. Of the cross spectra "
        "(CPDS), only the real part (the cospectrum) is fitted"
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

    log.setLevel(args.loglevel)
    model, kind, constraints = load_model(args.modelfile)
    if kind != "Astropy":
        raise TypeError("At the moment, only Astropy models are accepted")

    for f in args.files:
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
        _, res = fit_function(
            spectrum_filt,
            model,
            max_post=max_post,
            priors=priors,
            fitmethod=args.fitmethod,
        )

        save_model(res.model, root + "_bestfit.p")
        spectrum.best_fits = [res.model]
        log.info("Best-fit model:")
        log.info(res.model)
        save_pds(spectrum, root + "_fit" + HEN_FILE_EXTENSION)
