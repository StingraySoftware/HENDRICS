.. image:: images/hendrics_banner.jpg
    :width: 100%

HENDRICS documentation
======================

|Build Status| |Coverage Status| |Documentation Status|

.. |Build Status| image:: https://github.com/StingraySoftware/HENDRICS/actions/workflows/ci_test.yml/badge.svg
    :target: https://github.com/StingraySoftware/HENDRICS/actions/workflows/ci_test.yml
.. |Coverage Status| image:: https://codecov.io/gh/StingraySoftware/HENDRICS/branch/main/graph/badge.svg
  :target: https://app.codecov.io/gh/StingraySoftware/HENDRICS
.. |Documentation Status| image:: https://readthedocs.org/projects/hendrics/badge/?version=main
   :target: https://hendrics.stingray.science/en/main/?badge=main

HENDRICS is a set of commands for the **timing analysis** of X-ray data: studying how the
light of a source changes with time, from milliseconds to days. You type the commands in a
terminal, one for each step of the analysis, with no need to write a program. The
calculations are done by `Stingray <https://docs.stingray.science>`__, a Python library
that you can use directly when you need something more flexible.

It was born for NuSTAR, but it works with the data of many X-ray missions, such as
XMM-Newton, NICER, RXTE, Swift and Chandra.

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
of them, with bins of 2\ :sup:`-8` s and photons between 3 and 30 keV, calculate the cross
spectrum of the two light curves, average it in wider and wider frequency bins, and plot
the result.

:ref:`quicklook-tutorial` explains each step, and :ref:`commands` lists all of them.

If you already use HENDRICS, read :ref:`whats-new-9`: some results change, and a few should
be calculated again.

The spectra only use data inside the GTIs. When a satellite goes behind the Earth, for
example, the gap in the data does not enter the calculation and leaves no spurious signal in
the spectrum.

Getting started
---------------

.. toctree::
   :maxdepth: 1

   install
   tutorials/quicklook
   whats_new_9

Tutorials
---------

.. toctree::
   :maxdepth: 1

   tutorials/index

Commands
--------

.. toctree::
   :maxdepth: 1

   commands

How it works
------------

.. toctree::
   :maxdepth: 2

   technical_details

For developers
--------------

.. toctree::
   :maxdepth: 2

   developers/index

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
<https://github.com/StingraySoftware/HENDRICS/issues>`__.

Acknowledgements
----------------

I would like to thank all the co-authors of `the NuSTAR timing
paper <https://arxiv.org/abs/1409.3248>`__ and the NuSTAR X-ray binaries
working group. This software would not exist without the interesting
discussions before and around that paper. In particular, I would like to
thank Ivan Zolotukhin, Francesca Fornasini, Erin Kara, Felix Fürst,
Poshak Gandhi, John Tomsick and Abdu Zoghbi for helping testing the code
and giving various suggestions on how to improve it. Last but not least,
I would like to thank Marco Buttu (by the way, `check out his book if
you speak
Italian <https://www.amazon.it/Programmare-con-Python-completa-DigitalLifeStyle-ebook/dp/B00L95VURC/ref=sr_1_1?s=books&ie=UTF8&qid=1424298092&sr=1-1>`__)
for his priceless pointers on Python coding and code management
techniques.

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
