.. _spectral-fits:

Fits of frequency spectra
=========================

``HENmodel`` fits power spectra and cross spectra with the functions of `Stingray
<https://docs.stingray.science>`__. This page explains what the numbers in its results mean.

Power spectra and cospectra
---------------------------

In a power spectrum, the values are always positive, and their scatter is proportional to the
power itself. In a **cospectrum**, the real part of a cross spectrum, the noise has an average
of 0, and many values are negative. So the two need different statistics:

- for power spectra, ``HENmodel`` uses the probability distribution of averaged powers
  (``stingray.modeling.fit_powerspectrum``);
- for cross spectra, it assumes that each value has a Gaussian distribution, with the error bar
  calculated by Stingray (``stingray.modeling.fit_crossspectrum``). This is a good approximation
  if each value is the average of many segments or many frequencies.

Each fit starts from the values in the model, moved a little at random. In a cospectrum,
some fits stop very far from the data, even if the starting values are good: in our tests, about
one out of four with a constant that starts too high. For this reason, ``HENmodel`` repeats the
fit of a cospectrum five times, and keeps the one with the highest likelihood.

Quality of the fit
------------------

The table of the results contains:

- ``dof``, the degrees of freedom: the number of frequency bins minus the number of free
  parameters;
- ``deviance``, that is :math:`-2 \log L`, where :math:`L` is the likelihood of the best fit;
- the Akaike (``aic``) and Bayesian (``bic``) information criteria: the deviance, plus a penalty
  for each free parameter.

These numbers are useful to compare different models of the *same* spectrum, in the same
frequency interval: lower is better. The deviance is **not** a :math:`\chi^2`: it
can be negative, and it should not be compared with the degrees of freedom.

Quantities calculated for each Lorentzian
-----------------------------------------

The Lorentzian of Astropy (``Lorentz1D``) has an ``amplitude`` :math:`A` (the height of the peak), a
central frequency ``x_0``, :math:`\nu_0`, and a full width at half maximum ``fwhm``, :math:`W`. The sign of the
width has no effect on the curve. Sometimes the fit finds a negative width: the table contains the positive
one (the model in ``_bestfit.p`` is not changed).

The **quality factor** ``Q`` is :math:`\nu_0 / W`. It is not calculated if the central frequency is
fixed at 0.

If the spectrum has the fractional r.m.s. normalization (``--norm frac``), and the model is a sum of components,
the **fractional r.m.s. amplitude** ``rms`` is the square root of the area of the Lorentzian at positive
frequencies:

.. math::

    \mathrm{rms}^2 = \int_0^\infty P(\nu)\, d\nu =
    \frac{A W}{2} \left[\frac{\pi}{2} + \arctan\left(\frac{2\nu_0}{W}\right)\right] .

For a narrow peak, this is about :math:`\pi A W / 2`. For a Lorentzian centered at 0, it is half of that. If
the area is negative, there is no r.m.s. amplitude. The values are not corrected for dead time and
for the photons of the background, that make the measured variability weaker. In a cospectrum, a
delay between the two signals makes it weaker, too.

Errors
------

The errors are standard deviations (:math:`1\sigma`). They come from the covariance matrix of the fit, that tells
how much each parameter can change, and which parameters change together. The errors of ``Q``, ``rms``,
and of the parameters tied to other parameters are calculated from the same matrix, so they include the
correlations.

If Stingray says that the errors are not reliable (for example, because the data cannot
constrain one of the parameters), there is a warning below the table, and ``errors_reliable`` is ``False`` in the
file.

We verified values and errors with simulations of light curves from two detectors without dead time, with a
broad noise and a quasi-periodic oscillation (QPO). These are the results of 40 cospectra:

=====================  ==========  ============  =======  ==========
Quantity               True value  Average       Scatter  Mean error
=====================  ==========  ============  =======  ==========
QPO frequency (Hz)     3           3.0007        0.0042   0.0043
QPO width (Hz)         0.3         0.310         0.011    0.010
QPO r.m.s.             0.15        0.1507        0.0010   0.0017
Broad noise width      1           0.998         0.023    0.026
Broad noise r.m.s.     0.2         0.2018        0.0009   0.0017
=====================  ==========  ============  =======  ==========

The QPO looks 3% wider because the segments only last 64 s, so each frequency bin is 1/64 Hz wide. The
scatter of the r.m.s. is lower than the error because all the simulated signals had exactly the same r.m.s.
