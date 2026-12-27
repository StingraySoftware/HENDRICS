.. _quicklook-tutorial:

Introductory concepts and example analysis
------------------------------------------

Preliminary info
~~~~~~~~~~~~~~~~

This tutorial assumes that you have previous knowledge of timing
techniques, so that I don't repeat concepts as Nyquist frequency, the
importance of choosing carefully the binning time and the FFT length,
and so on. If you are not familiar with these concepts, `this paper by
Michiel is a very good place to
start <https://pure.uva.nl/ws/files/2212461/47104_Fourier_techniques.pdf>`__.
In this tutorial we will show an example based on *NuSTAR* data. For this
satellite, it is advisable to use the cospectrum (real part of the cross
spectrum) of the data from the two separated detectors instead of the
power spectrum of the full light curve, to work around the effect of
dead time. See our `timing paper <https://arxiv.org/abs/1409.3248>`__ for
details.

This software works in separated steps. One starts from cleaned event
files (such as those produced by tools like ``nupipeline`` and possibly
barycentered with ``barycorr`` or equivalent), and produces a cascade
of intermediate products until the final result. For example:

1. Read the **event list** and save it to an intermediate file containing
   event arrival times and PI channel information

2. (optional) Produce **calibrated event lists**, where PI values have been
   converted to energy

3. Use calibrated or uncalibrated event lists to produce **light curves**
   with a given bin time.
   Only if starting from a calibrated event list, the light curve can be
   obtained by specifying an energy range, otherwise only the PI channel
   filtering is available.

4. (optional) **summed light curves** if we want to join events from
   multiple instruments, or just from different observing times

5. **power spectrum** and/or **cross spectrum** (hereafter the
   "frequency spectra")

6. **rebinning** of frequency spectra

7. finally, **lags** and **cospectrum**

8. (optional) frequency spectra in XSpec format

Most of these tools have help information that can be accessed by typing
the name of the command plus -h or --help:

::

    $ HENcalibrate -h
    usage: HENcalibrate [-h] [-r RMF] [-o] files [files ...]

    Calibrates clean event files by associating the correct energy to each PI
    channel. Uses either a specified rmf file or (for NuSTAR only) an rmf file
    from the CALDB

    positional arguments:
      files              List of files

    optional arguments:
      -h, --help         show this help message and exit
      -r RMF, --rmf RMF  rmf file used for calibration
      -o, --overwrite    Overwrite; default: no

Some scripts (e.g. ``HENreadevents``, ``HENlcurve``, ``HENcalibrate``) have a
``--nproc`` option, useful when one needs to treat multiple files at a
time. The load is divided among ``nproc`` processors, that work in
parallel cutting down considerably the execution time. To split a single
long observation over several processors, use ``HENparfspec``.

HENDRICS saves its products as HDF5 files, with the ``.h5`` extension
(see :ref:`file-format` for details). Files produced by HENDRICS before
version 8.6 (``.nc`` or ``.p``) can still be read: ``.nc`` files need the
optional ``netCDF4`` package.

Loading event lists
~~~~~~~~~~~~~~~~~~~

Starting from cleaned event files, we will first save them in
``HENDRICS`` format (an HDF5 file). For example, I'm starting
from two event lists called ``002A.evt`` and ``002B.evt``, containing
the cleaned event lists from a source observed with NuSTAR's ``FPMA``
and ``FPMB`` respectively.

::

    $ HENreadevents 002A.evt 002B.evt
    Opening 002A.evt
    Saving events and info to 002A_nustar_fpma_ev.h5
    Opening 002B.evt
    Saving events and info to 002B_nustar_fpmb_ev.h5

This will create new files with a ``_ev.h5`` extension, containing the event times and the energy *channel*
(e.g. ``PI``) of each event.

For a few missions (*XMM*, *NuSTAR*, *NICER*), Stingray will automatically calculate the energy in keV corresponding to the energy channels, so that the step in ``HENcalibrate`` can be avoided (unless there is a specific reason not to trust the default calibration).

Calibrating event lists (deprecated, use with caution)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``HENcalibrate``. The most secure way to do this is to specify an ``rmf`` file with the
``-r`` option. For *NuSTAR* only, ``HENcalibrate`` will look into the ``CALDB``, if the
environment variable has been defined!

::

    $ HENcalibrate 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5
    Loading file 002A_nustar_fpma_ev.h5...
    Done.
    ###############ATTENTION!!#####################

    Rmf not specified. Using default NuSTAR rmf.

    ###############################################
    Saving calibrated data to 002A_nustar_fpma_ev_calib.h5
    Loading file 002B_nustar_fpmb_ev.h5...
    Done.
    ###############ATTENTION!!#####################

    Rmf not specified. Using default NuSTAR rmf.

    ###############################################
    Saving calibrated data to 002B_nustar_fpmb_ev_calib.h5

This will create two new files with ``_ev_calib.h5`` suffix that will
contain energy information. Optionally, you can overwrite the original
event lists.


Producing light curves
~~~~~~~~~~~~~~~~~~~~~~

Choose carefully the binning
time (option ``-b``). Since what we are interested in is a power
spectrum, this binning time will limit our maximum frequency in the
power spectrum. We are here specifying 2^-8 =0.00390625 for binning time
(how to use the ``-b`` option is of course documented. Use ``-h`` FMI).
Since we have calibrated the event files, we can also choose an event
energy range, here between 3 and 30 keV. Another thing that is useful in
NuSTAR data is taking some time intervals out from the start and the end
of each GTI. This is mostly to eliminate an increase of background level
that often appears at GTI borders and produces very nasty power spectral
shapes. Here I filter 100 s from the start and 300 s from the end of
each GTI.

::

    $ HENlcurve 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -e 3 30 --safe-interval 100 300
    Loading file 002A_nustar_fpma_ev.h5...
    Done.
    Saving light curve to 002A_nustar_fpma_E3-30_lc.h5
    Loading file 002B_nustar_fpmb_ev.h5...
    Done.
    Saving light curve to 002B_nustar_fpmb_E3-30_lc.h5

To check the light curve that was produced, use the ``HENplot`` program:

::

    $ HENplot 002A_nustar_fpma_E3-30_lc.h5

``HENlcurve`` also accepts light curves in FITS and text format. FITS light curves
should be produced by the ``lcurve`` FTOOL or similar, while the text light
curves should have
two columns: time from the NuSTAR MJDREF (55197.00076601852) and intensity in
counts/bin.
Use
::

    $ HENlcurve --fits-input lcurve.fits

or

::

    $ HENlcurve --txt-input lcurve.txt

respectively.

If the FITS file contains error bars, HENDRICS uses them to calculate the noise in the
light curve. This is important if the background was subtracted.

Joining, summing and "scrunching" light curves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If we want a single light curve from multiple ones, either summing
multiple instruments or multiple energy or time ranges, we can use
``HENscrunchlc``:

::

    $ HENscrunchlc 002A_nustar_fpma_E3-30_lc.h5 002B_nustar_fpmb_E3-30_lc.h5 -o 002scrunch_3-30_lc.h5
    Loading file 002A_nustar_fpma_E3-30_lc.h5...
    Done.
    Loading file 002B_nustar_fpmb_E3-30_lc.h5...
    Done.
    Saving joined light curve to out_lc.h5
    Saving scrunched light curve to 002scrunch_3-30_lc.h5

This is only tested in "safe" situations (files are not too big and
have consistent time and energy ranges), so it might give inconsistent
results or crash in untested situations. Please report any problems!

Producing power spectra and cross power spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let us just produce the cross power spectrum for now. To produce also
the power spectra corresponding to each light curve, substitute
``"CPDS"`` with ``"PDS,CPDS"``. I use Fractional r.m.s. normalization
here, the default would be Leahy et al. 1983 normalization.

::

    $ HENfspec 002A_nustar_fpma_E3-30_lc.h5 002B_nustar_fpmb_E3-30_lc.h5 -k CPDS -o cpds_002_3-30 --norm frac
    Beware! For cpds and derivatives, I assume that the files are
    ordered as follows: obs1_FPMA, obs1_FPMB, obs2_FPMA, obs2_FPMB...
    Loading file 002A_nustar_fpma_E3-30_lc.h5...
    Loading file 002B_nustar_fpmb_E3-30_lc.h5...
    Saving CPDS to ./cpds_002_3-30_cpds.h5

Note that it is possible to pass event lists directly to ``HENfspec``, instead of the pre-calculated light curve. In this case, it is better to also specify the bin time (the default is 2^-12 s), and the command line changes to

::

    $ HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -k CPDS -o cpds_002 --norm frac -b -8

Rebinning the spectrum
~~~~~~~~~~~~~~~~~~~~~~

Now let's rebin the spectrum. If the rebin factor is an integer, it is the
number of bins to join together. Otherwise, it gives a geometric rebinning: each
bin is wider than the previous one by this fraction. With 0.03, each bin is 1.03
times wider than the previous one.

::

    $ HENrebin cpds_002_3-30_cpds.h5 -r 0.03
    Saving cpds to cpds_002_3-30_cpds_rebin0.03.h5

Calculating the cospectrum and phase/time lags
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HENlags`` calculates the time lags and their errors from the cross power
spectrum, and saves them in a text file (``_lags.qdp``). The cospectrum is the real
part of the cross power spectrum: to plot it, use ``HENplot`` on the same file.

::

    $ HENlags cpds_002_3-30_cpds_rebin0.03.h5
    $ HENplot cpds_002_3-30_cpds_rebin0.03.h5

Saving the spectra in a format readable to XSpec
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To save the cospectrum in a format readable to XSpec it is sufficient to
give the command

::

    $ HEN2xspec cpds_002_3-30_cpds_rebin0.03.h5 --flx2xsp

Open and fit in XSpec!
~~~~~~~~~~~~~~~~~~~~~~

::

    $ xspec
    XSPEC> data cpds_002_3-30_cpds_rebin0.03.pha
    XSPEC> cpd /xw; setp ener; setp comm log y
    XSPEC> mo lore + lore + lore
    (...)
    XSPEC> fit
    XSPEC> pl eufspe delchi

etc. |screenshot.png|


.. |screenshot.png| image:: ../images/3911632225-screenshot.png
