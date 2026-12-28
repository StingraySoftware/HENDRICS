.. _commands:

Which command do I need?
========================

All the commands have a ``--help`` option (or ``-h``), that lists what they can do. Click on
a command below to read it here.

Many commands accept more than one file, and write the result in a new file whose name tells
what was done, e.g. ``_ev.h5`` for a list of events, ``_lc.h5`` for a light curve, ``_pds.h5``
and ``_cpds.h5`` for power spectra and cross spectra.

Do everything with one command
------------------------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENquicklook`
     - Take a first look at an observation: light curve, hardness ratio, frequency spectra and
       amplitude of the variability, all in one web page. The page also lists the commands to do
       the same step by step

Prepare the events
------------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENreadevents`
     - Read the event files of a mission. **Always start from here**
   * - :ref:`HENcalibrate`
     - Calculate the energy of the photons, when ``HENreadevents`` cannot do it
   * - :ref:`HENjoinevents`
     - Join two or more event files
   * - :ref:`HENsplitevents`
     - Split an event file in chunks of the same length, or at a given date
   * - :ref:`HENfiltevents`
     - Only keep the photons in an energy range
   * - :ref:`HENcreategti`
     - Choose the good time intervals, e.g. those where the source is bright
   * - :ref:`HENdeorbit`
     - Correct the arrival times for the motion of a pulsar in a binary system

Light curves
------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENlcurve`
     - Make a light curve from events, or read one in FITS or text format
   * - :ref:`HENscrunchlc`
     - Sum the light curves of different detectors or energy ranges
   * - :ref:`HENbaseline`
     - Subtract the slow changes of a light curve
   * - :ref:`HENexposure`
     - Correct a NuSTAR light curve for the time lost to dead time
   * - :ref:`HENcolors`
     - Calculate the ratio of the light curves in two energy bands
   * - :ref:`HENexcvar`
     - Measure how much a light curve varies, besides the photon noise

Frequency spectra
-----------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENfspec`
     - Calculate power spectra and cross spectra
   * - :ref:`HENparfspec`
     - The same, for a power spectrum of a very long observation, using many processors
   * - :ref:`HENdynspec`
     - Plot how a spectrum changes with time, follow a peak that changes frequency, and sum the
       spectra after moving this peak to the same frequency
   * - :ref:`HENsumfspec`
     - Average the spectra of different observations
   * - :ref:`HENrebin`
     - Average nearby bins of a spectrum (or a light curve)
   * - :ref:`HENlags`
     - Calculate the time lags and the coherence from a cross spectrum
   * - :ref:`HENmodel`
     - Fit a spectrum with a model
   * - :ref:`HENrms`
     - Measure the amplitude of the variability between two frequencies, or its upper limit
   * - :ref:`HENpowercolors`
     - Calculate the power colors, that describe the shape of a power spectrum with two numbers

Energy spectra of the variability
---------------------------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENvarenergy`
     - Calculate how the variability amplitude, the covariance or the time lags change with
       energy

Pulsars
-------

.. list-table::
   :widths: 25 75

   * - :ref:`HENzsearch`
     - Search for pulsations with the :math:`Z^2_n` statistics. **The best starting point**
   * - :ref:`HENefsearch`
     - Search for pulsations with epoch folding
   * - :ref:`HENaccelsearch`
     - Search for pulsations whose frequency changes during the observation (experimental)
   * - :ref:`HENfold`
     - Plot the pulse profile
   * - :ref:`HENphaseogram`
     - Plot the pulse phase against time, and correct the pulse frequency by hand
   * - :ref:`HENphasetag`
     - Add the pulse phase of each photon to a FITS event file
   * - :ref:`HENz2vspf`
     - Find which pulsed fraction corresponds to a value of :math:`Z^2_n`, with simulations

Simulations
-----------

.. list-table::
   :widths: 25 75

   * - :ref:`HENfake`
     - Simulate an event file
   * - :ref:`HENscramble`
     - Shuffle the arrival times of real events, to destroy any signal

Look at the results and export them
-----------------------------------

.. list-table::
   :widths: 25 75

   * - :ref:`HENplot`
     - Plot the files written by the other commands: light curves, spectra, lags, tables, searches
   * - :ref:`HENreadfile`
     - Print the content of a file
   * - :ref:`HEN2xspec`
     - Save a spectrum in a format that XSpec can read
   * - :ref:`HENbinary`
     - Save a light curve in the format of `PRESTO <https://github.com/scottransom/presto>`__

All the options
---------------

.. toctree::
   :maxdepth: 1

   scripts/cli
