|Build Status| |Coverage Status| |Documentation Status|

HENDRICS - High ENergy Data Reduction Interface from the Command Shell
======================================================================

HENDRICS is a set of commands for the **timing analysis** of X-ray data: studying how the
light of a source changes with time, from milliseconds to days. You type the commands in a
terminal, one for each step of the analysis, with no need to write a program. The
calculations are done by `Stingray <https://docs.stingray.science>`__.

Its development started, with the name MaLTPyNT (Matteo's Libraries and Tools in Python for
NuSTAR Timing), to analyze NuSTAR data. NuSTAR's detectors stop for about 2.5 ms after each
photon (the "dead time"), and this distorts the power spectra. The **cospectrum**, which
compares the signals of its two independent detectors, solves most of the problem
(`Bachetti et al. 2015 <https://arxiv.org/abs/1409.3248>`__). Today, HENDRICS works with the
data of many X-ray missions.

What it does
------------

- **Prepare the data**: read the event files of X-ray missions, join, split and filter
  them, and choose the good time intervals (GTIs), the times when the data can be used;
- **Light curves**, colors (ratios of light curves in different energy bands) and
  hardness-intensity diagrams;
- **Frequency spectra**: power spectra, cross spectra, cospectra and time lags, that can
  be fitted here or saved for `XSpec <https://heasarc.gsfc.nasa.gov/xanadu/xspec/>`__;
- **Energy spectra of the variability**: how the amplitude and the time lags change with
  the energy of the photons;
- **Pulsars**: pulsation searches, folded profiles, measurements of the pulse period and
  its changes;
- **Simulations**: fake observations, to test what you can detect.

An example
----------

::

    $ HENreadevents 002A.evt 002B.evt
    $ HENlcurve 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -e 3 30
    $ HENfspec 002A_nustar_fpma_E3-30_lc.h5 002B_nustar_fpmb_E3-30_lc.h5 -k CPDS -o 002 --norm frac
    $ HENrebin 002_cpds.h5 -r 0.03
    $ HENplot 002_cpds_rebin0.03.h5

These commands read the events of the two detectors of NuSTAR, make a light curve for each
of them, with bins of 1/256 s and photons between 3 and 30 keV, calculate the cross
spectrum of the two light curves, average it in wider and wider frequency bins, and plot
the result.

The **documentation**, with tutorials and the list of all the commands, is at
`hendrics.stingray.science <https://hendrics.stingray.science>`__.

Installation
------------

::

    $ pip install "hendrics[recommended]"

HENDRICS needs Python 3.12 or later. The `installation page
<https://hendrics.stingray.science/en/main/install.html>`__ lists the optional packages and
explains how to install the development version.

How to cite HENDRICS
--------------------

If you use HENDRICS in a publication, please cite:

1. Bachetti, M. 2018, HENDRICS: High ENergy Data Reduction Interface from the Command
   Shell, `ascl:1805.019 <https://ascl.net/1805.019>`__ (Astrophysics Source Code
   Library);

2. `Stingray <https://docs.stingray.science/en/stable/citing.html>`__, which does most of
   the calculations;

3. if you use the cospectrum, `Bachetti et al. 2015, ApJ, 800, 109
   <https://iopscience.iop.org/article/10.1088/0004-637X/800/2/109>`__.

License and help
----------------

HENDRICS is free software, with a 3-clause BSD license (see the file ``LICENSE.rst``). If
something does not work, or a result looks wrong, please open an `issue on GitHub
<https://github.com/StingraySoftware/HENDRICS/issues>`__. To contribute, see the file
``CONTRIBUTING.md``.

.. |Build Status| image:: https://github.com/StingraySoftware/HENDRICS/workflows/CI%20Tests/badge.svg
    :target: https://github.com/StingraySoftware/HENDRICS/actions/
.. |Coverage Status| image:: https://codecov.io/gh/StingraySoftware/HENDRICS/branch/main/graph/badge.svg
  :target: https://app.codecov.io/gh/StingraySoftware/HENDRICS
.. |Documentation Status| image:: https://readthedocs.org/projects/hendrics/badge/?version=main
   :target: https://hendrics.stingray.science/en/main/?badge=main
