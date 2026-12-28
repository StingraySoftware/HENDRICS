.. _dead-time:

Dead time in frequency spectra
==============================

After each photon, a detector is blind for a short time, called *dead time*. This changes a
power spectrum in two ways:

- the noise is lower than expected, and it depends on the frequency. In the Leahy normalization,
  it should be 2 at all frequencies;
- the variability of the source looks weaker than it is, because the detector loses more photons
  when the source is brighter.

By default, ``HENfspec`` does not correct for it. The option ``--deadtime-correct`` does, with one of
two methods.

.. list-table:: Which method to use
   :header-rows: 1
   :widths: 20 40 40

   * -
     - ``--deadtime-correct fad``
     - ``--deadtime-correct model``
   * - Data
     - Two identical detectors that observe the same source at the same time
     - One detector is enough
   * - Dead time
     - Not needed
     - Needed (``--deadtime``, in seconds). It must be the same for all photons
   * - Count rate
     - Not needed, but it must be similar in the two detectors
     - All the detected photons must be in the file
   * - Length of the data
     - At least 30 segments, of 16 s or more
     - Any

**For NuSTAR, FAD is the better choice.** Its dead time is about 2.5 ms, but it is not exactly the same
for all photons, so the model is only approximate.

FAD: compare two detectors
--------------------------

FAD means *Fourier Amplitude Difference* (`Bachetti & Huppenkothen 2018
<https://ui.adsabs.harvard.edu/abs/2018ApJ...853L..21B>`__). The signal of the source is the same in
the two detectors, so it disappears from the difference of their Fourier transforms. Only the noise
remains, and it tells how dead time changes the powers at each frequency. The powers are divided by
this number. ``HENfspec`` uses the implementation in Stingray.

The two files are used together, so they are paired as for the cross spectrum, and only the time
intervals good in both are used. The results are the power spectra of the two detectors, the power
spectrum of the sum of the two (its name ends with ``_total_pds``) and the cross spectrum.

FAD does not work well if:

- the two count rates are different. In simulations with 80 photons/s in the first detector,
  the noise in the two power spectra was 2.03 and 1.98 with 86 photons/s in the second, 2.08 and 1.97 with
  92, 2.15 and 1.88 with 109. ``HENfspec`` warns you if the difference is more than 10%;
- the segments are short. In simulations with 40 photons/s the noise was 2.02 with
  segments of 16 s, 2.035 with 8 s, 2.07 with 4 s and 2.30 with 1 s;
- the segments are fewer than 30;
- the two files come from the same detector, for example two energy bands. The dead time of one
  affects the other, and the noise is not independent.

Model: calculate the noise
--------------------------

The noise expected for a constant source is known, given the count rate, the dead time and the bin
time (`Zhang et al. 1995 <https://ui.adsabs.harvard.edu/abs/1995ApJ...449..930Z>`__). The
powers are multiplied by 2 and divided by this noise. In a cross spectrum, the noise is already zero, and
only the variability needs a correction: we use the geometric mean of the corrections of the two detectors.

*All* the photons cause dead time, also those that you do not use. With ``--emin`` and ``--emax``,
``HENfspec`` uses the rate of all the photons in the event list to calculate the dead time. So:

- use the event list with all the photons. Do not remove energies before, with ``HENfiltevents``;
- if you selected the photons in a small region around the source, the others in the detector are missing,
  and the correction is too small;
- a light curve does not tell if some photons were removed. ``HENfspec`` refuses the ones made with
  ``HENlcurve -e``, and shows a warning for the others.

The option ``--back`` does not change the correction: the photons of the background are in the data, and
they cause dead time like the others.

The model assumes that the count rate is constant, and uses its average. If the source changes a lot,
the noise is slightly wrong.

What is corrected, and what is not
----------------------------------

- **Noise and variability**, in all normalizations. With ``--norm abs``, the variability is that of the
  *detected* photons: the ones lost to dead time are not added back.
- **Not the time lags.** Both methods multiply the real and the imaginary part of the cross
  spectrum by the same number. If dead time created a false lag, for example between two energy
  bands of the same detector, it is still there.
- **With an energy selection, only the noise.** If you use part of the photons, dead time changes the noise less,
  but it makes the variability weaker by the same amount as before. Both methods look at the noise, so
  the correction of the variability is too small. In a simulation with 80 photons/s and a real
  r.m.s. of 0.20, using half of the photons, we measured 0.164 without correction and 0.181 with FAD.
  ``HENfspec`` shows a warning.

The corrections cannot be used with ``--lombscargle``, ``--ignore-gtis`` or ``--fill-short-btis``, and FAD
cannot be used with ``--save-dyn`` and ``--save-all``.

Tests
-----

We simulated a NuSTAR observation with a variable source, a dead time of 2.5 ms and about 50
photons/s in each detector (the one in :ref:`power-spectra-tutorial`). These are the average powers of the
first detector, that should be 2:

.. list-table::
   :header-rows: 1

   * - Frequency (Hz)
     - No correction
     - FAD
     - Model
   * - 12--20
     - 1.527 ± 0.009
     - 2.017 ± 0.009
     - 1.976 ± 0.009
   * - 20--60
     - 1.585 ± 0.004
     - 2.007 ± 0.004
     - 1.985 ± 0.004
   * - 60--120
     - 1.728 ± 0.003
     - 1.999 ± 0.003
     - 1.986 ± 0.003

The r.m.s. between 0 and 10 Hz, from the cospectrum, was 0.208 without correction, 0.240 with FAD and
0.238 with the model. The same photons without dead time give 0.238.

For constant sources with 10, 44, 80 and 172 detected photons/s, with bins of 1, 4 and 16 ms, using all the photons or
30% of them, the average noise corrected with the model was between 1.988 and 2.007. With 286 photons/s, when
the detector is blind for 70% of the time, it was between 1.992 and 2.000, and up to 1.5% too low below 20 Hz.

Information in the file
-----------------------

``HENreadfile`` shows the method in ``deadtime_correction``. For the model, it also shows the dead time
(``deadtime``), the count rate of the photons used (``deadtime_rate``) and of all of them
(``deadtime_total_rate``). For FAD, ``fad_delta`` tells how much the scatter of the corrected data is
different from the expected one: it should be smaller than 0.05, and then ``fad_is_compliant`` is ``True``.
The names of the files contain ``_fad`` or ``_dtcorr``.
