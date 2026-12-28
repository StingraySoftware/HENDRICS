.. _quicklook-details:

A first look with HENquicklook
==============================

``HENquicklook`` calculates nothing by itself. It runs other HENDRICS commands, and writes a web page
with their results. The page contains the list of these commands. It is the same list that
the program executes, not a copy written by hand, so it is always correct: if you run the commands
in a folder with only the event files, you get the same files. An automatic test does it each time
that we change the code.

What it does
------------

1. ``HENreadevents`` reads the event files (files made by ``HENreadevents`` are used as they are). There is one
   output file for each input file, also if the instrument is made of many detectors;
2. ``HENlcurve`` makes the light curves, and ``HENcolors`` the hardness ratios;
3. ``HENfspec`` calculates the power spectra. With two files from two different
   detectors that observed at the same time, it
   also calculates the cross spectrum. It uses the events, not the light curves, because the
   corrections for dead time need the photons of all energies (see :ref:`dead-time`);
4. ``HENrms`` measures the r.m.s. amplitude, from the spectra before the rebinning;
5. ``HENrebin`` averages nearby frequencies, and ``HENplot`` makes the figures. If you ask for it,
   ``HENdynspec`` plots how the spectrum changes with time.

The commands run in a temporary folder, that contains links to the event files. In this way, nothing is
written beside your data. At the end, the results are moved to the output folder. If you
run the program again, the files with the same names are replaced. Files made with other settings can have other
names, and they are not deleted.

If a step fails, the page says which one and why, and the program continues with the steps that do not depend on
it. In this case, the exit code of the program (the number that tells the shell if all went well) is 1.

The page shows no names of folders, because people share these pages. It does show the names of the
event files, and the name of the source.

Settings
--------

These are the values used for all missions, if you do not choose others:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Setting
     - Value
     - Why
   * - ``lightcurve_bin``
     - 100 s
     - A source with 1 photon/s gives 100 photons in each bin, with an error of 10%
   * - ``sampling_time``
     - 1/256 s
     - The spectra arrive to 128 Hz. This is enough for most of the variability of accreting black holes and
       neutron stars, but not for millisecond pulsars and kHz oscillations
   * - ``segment_length``
     - 128 s
     - The spectra start from about 0.008 Hz, and a typical observation has many segments to average
   * - ``rebin``
     - 0.03
     - Each frequency bin is 1.03 times wider than the previous one
   * - ``frequency_bands``
     - 0.01--1, 1--10, 10--100 Hz
     - They cover almost all the spectrum
   * - ``normalization``
     - ``leahy``
     - The noise of the photons is 2, so it is easy to see if something is wrong. The r.m.s. amplitude does not
       depend on this choice
   * - ``deadtime_correction``
     - ``none``
     - Except for NuSTAR, see below
   * - ``dynamical_spectrum``
     - ``false``
     - It is useful for some sources only

The light curves and the frequency spectra use all the photons in the file (``energy_band: null``). Only the hardness
ratio needs two energy bands, and they depend on the mission. Together, they cover all the energies where the
instrument works well:

.. list-table::
   :header-rows: 1

   * - Mission
     - Bands of the hardness ratio (keV)
   * - NuSTAR
     - 3--10, 10--79
   * - NICER, XMM-Newton
     - 0.2--2, 2--12
   * - Swift (XRT)
     - 0.3--2, 2--10
   * - Chandra (ACIS)
     - 0.5--2, 2--7
   * - RXTE (PCA)
     - 2--6, 6--60
   * - IXPE
     - 2--4, 4--8
   * - Others
     - No hardness ratio

**These values are only a starting point.** They know nothing about your source. For example, if the source is faint, the
background can be brighter than it above 30 keV in NuSTAR data: in this case, choose an ``energy_band``.

For NuSTAR, the correction for dead time is FAD, that compares the two detectors.

When the default values cannot be used
--------------------------------------

Some default values are not possible with some data. ``HENquicklook`` chooses other values, and the page says
which ones and why:

- FAD needs two detectors, and at least 30 segments of 16 s or more. If there are fewer than 30 segments of 128 s,
  they become shorter (64, 32 or 16 s). If this is not enough, or if there is one detector, the correction
  is ``model``, with a dead time of 2.5 ms;
- if the good time intervals are shorter than the segments, or than the bins of the light curve, these are divided by two
  until they fit;
- if the energies are not known, all the photons are used, and there is no hardness ratio;
- if there are fewer than 20 photons in a bin of the hardness ratio, in one of the two bands, the bin becomes longer
  (see :ref:`color-bins`). If all the photons are not enough for one bin, there is no hardness ratio;
- some detectors are read only every few milliseconds or seconds. If the event file says it (keyword ``TIMEDEL``), the
  sampling time is never shorter than this;
- the frequency bands are cut to the frequencies of the spectra.

This only happens to the default values. If you write a setting in your file and it cannot be used, the program stops
and says why.
