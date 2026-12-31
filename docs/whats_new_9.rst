.. _whats-new-9:

What changes in version 9.0
===========================

This page is for people who already used HENDRICS. It says what you need to install, which
results change, and what to calculate again. The :ref:`changelog` has the full list.

What you need
-------------

- Python 3.12 or later;
- Stingray 3.0 or later, which ``pip`` installs automatically;
- NumPy 2.0, SciPy 1.13, Astropy 6.1 and Matplotlib 3.8.4, or later.

If other programs need older versions of these packages, install HENDRICS in its own
environment (see :ref:`install`).

What to calculate again
-----------------------

- **Lag-energy spectra** (``HENvarenergy --lag``). This is the most important change. The lags
  were underestimated, above all for faint sources. We simulated a faint source, with 10
  photons per second in each energy band, and a source 10 times brighter, and compared the
  measured lags with the true ones:

  ====================  =================  =================
  Version of Stingray   Faint source       Brighter source
  ====================  =================  =================
  Before 2.4            29% of the lag     about 80%
  2.4 and 2.5           73%                98%
  3.0                   right on average   right on average
  ====================  =================  =================

- **Event files joined with** ``HENjoinevents``, if they were three or more and had different
  reference dates (the keyword ``MJDREF``: the date from which the arrival times are
  counted). If the dates differed by less than about half a day, the times were not
  corrected, and there was no warning. If they differed by more, some files were left out.
  With files of the same mission this is usually not a problem, because the reference date
  is the same.

- **Searches for pulsations in light curves** (instead of event files) with ``HENzsearch`` and
  ``HENefsearch``. The pulsed amplitudes were wrong, often by a factor of 2 or more. If the light curve
  was in counts per second, or the background was subtracted, the search also found false pulsations.
  With light curves from FITS files, it also used the bad data outside the good time intervals.
  With ``--fast`` and ``--ffa``, it missed all pulsations: now it stops with an error.

- **Everything corrected for the orbit** with ``--deorbit-par``, above all in observations much
  shorter than a day. The errors on the arrival times could reach tens of milliseconds. Now they
  are about 0.1 microseconds. Data simulated with an orbit, for example with ``HENfake``, also had
  small errors.

- **Energies from** ``HENcalibrate`` **without** ``--rmf``, if the data are not from NuSTAR. It used the
  rmf file of NuSTAR (the file that gives the energy of each channel), so the energies were wrong.
  Now it stops with an error.

- **Light curves read from FITS files** with ``HENlcurve --fits-input``.

  - The rates were up to 11% too high in the time bins that were only partly exposed. Bins exposed for
    less than 90% of their duration were set to zero, and they could be used as good data. Now the limit is
    30%, and the bins below it are left out.
  - The times were wrong in files with times in days, such as those of INTEGRAL and Ginga, and in some files
    of BeppoSAX.
  - If the background was subtracted, before version 8.6.1 the noise was calculated from the counts, and not
    from the error bars in the file. The power spectra had too much noise.

- **Power colors** from ``HENpowercolors``. The first color was the inverse of its definition in
  `Heil et al. 2015 <https://ui.adsabs.harvard.edu/abs/2015MNRAS.448.3339H/abstract>`__, so the hue and the states of
  the source shown by ``HENplot`` were wrong.

- **Accelerated searches** (``HENaccelsearch``) of data with a coarse time resolution, such as those
  of the EPIC-pn camera of XMM-Newton (0.073 s in full frame mode). They found many false pulsations.

- **Pulse arrival times from** ``HENphaseogram``. Many of them were wrong by a small fraction of a
  pulse, and their errors were unreliable. They were also the times of the first pulse of each
  interval, but the phases were an average over the interval. If you fitted an orbit to them, the
  time of passage through the ascending node (``TASC``) was early by half the length of the
  intervals. Intervals with no clear pulse (amplitude below 3 times its error) gave a random time with a
  small error. Now they are left out, with a warning.

What changes a little
---------------------

- ``HENjoinevents`` stops with an error if the files are from different instruments, for example the two
  detectors of NuSTAR. To join them, add ``--ignore-instr``. Before, it joined two files without
  saying anything, and with three or more it left out some of them.
- The error bars of ``HENvarenergy --lag`` and ``--covariance`` are smaller when the reference
  band is separate from the energy bands: about 15% for the lags, and a factor of 2 for the
  covariance, in simulations of a bright source. They now only describe the scatter from one
  energy band to the other, and not the uncertainty that all the bands have in common.
- If you used Stingray 2.3 or older, the error bars of ``HENvarenergy --rms`` are now about
  1.4 times larger, and the results of ``HENexcvar``, ``HENefsearch`` and ``HENzsearch``
  (without ``--fast``) change by a few percent.
- ``HENaccelsearch`` counts a few more trials (0.5% with the default options), so the
  candidates are very slightly less significant.
- ``HENvarenergy`` without ``--energy-values`` uses all the photons in the file, in 5 bands with the
  same number of photons. Before, it only used those between 0.3 and 12 keV, for all missions.
- ``HENcalibrate --rough`` gives NuSTAR energies 0.02 keV higher, at the center of each energy
  channel.
- ``HENcolors`` joins the time bins with fewer than 20 photons in one of the energy bands. Before, it
  stopped with an error if a bin was almost empty. The error bars are smaller, by a factor between 1 and
  1.4. See :ref:`color-bins`.
- ``HENplot --CCD`` and ``--HID`` show the ratios and the photons per second. Before, these numbers
  were multiplied by the length of the time bins.
- ``HENzsearch --fast``, and the option ``--find-candidates``, also find the candidates on the edge
  of the search grid. If the best candidate is there, extend the search: the true maximum might
  be outside.

What is new
-----------

- ``HENquicklook`` takes a first look at an observation with one command: light curve, hardness
  ratio, frequency spectra and amplitude of the variability, in one web page. The page also lists
  the commands to do the same step by step. See :ref:`quicklook-details`.
- ``HENzsearch --weight-on`` and ``HENefsearch --weight-on`` give each photon a weight, for
  example the probability that it comes from the source and not from the background. This
  makes fainter pulsations visible. See :ref:`weights-and-errors`.
- The amplitude of the pulsations is also printed in photons per second, that do not depend on the
  background. See :ref:`pulsed-amplitude-limits`.
- The window of ``HENphaseogram`` shows the probability that the pulsation is due to noise.
- ``HENcalibrate --rough`` works with RXTE/PCA too.
- ``HENsplitevents`` and ``HENjoinevents`` keep all the information in the event files, such
  as the detector number.
- ``HENplot`` writes the best candidate of a pulsation search in a parameter file, that TEMPO2 and
  PINT can read.

If you come from version 8.5 or older
-------------------------------------

- **The files have a different format**, HDF5, with extension ``.h5`` instead of ``.nc``. The
  new commands can still read the old files, if you install ``netCDF4``. Change the
  names of the files in your scripts.
- ``HENzsearch --fast --oversample`` **has a different meaning**: it is the number of trial
  frequencies in each interval 1/T, where T is the length of the observation. To repeat a
  search made with ``--oversample 16``, use ``--oversample 4``.
- **The significance of pulsations has changed.** ``HENzsearch --fast`` and
  ``HENaccelsearch`` used to count too few trials, so noise looked more significant than it
  is. Check your weak candidates again. See :ref:`search-significance`.
- ``HENlcurve --weight-on`` calculated wrong error bars, and so did the power spectra of these
  light curves. Please make them again.
- ``HENzsearch --ffa`` gave slightly wrong frequencies, above all in long observations. If you
  measured a frequency in this way, measure it again.
- ``HENdumpdyn`` and ``HENfspec --nproc`` no longer exist: they never did anything. To use many
  processors, use ``HENparfspec``.
- In ``HENfspec``, ``-k cospectrum`` and ``-k lag`` no longer exist. Use ``-k CPDS`` for the
  cross spectrum: ``HENplot`` plots the cospectrum, and ``HENlags`` calculates the lags.
- ``HENzsearch`` and ``HENaccelsearch`` can look for a pulsation close to a known frequency,
  and find much fainter signals (see :ref:`targeted-searches-tutorial`).

If you write Python programs with HENDRICS
------------------------------------------

- The compiled histogram functions, such as ``hist2d_numba_seq``, now come from Stingray. They
  can still be imported from ``hendrics.base``, but their argument ``ranges`` is now called
  ``range``.
- ``hendrics.compat`` no longer exists. Import ``njit``, ``prange`` and ``vectorize`` from
  ``stingray.utils``.
