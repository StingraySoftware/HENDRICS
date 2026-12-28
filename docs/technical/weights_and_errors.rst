.. _weights-and-errors:

Photon weights and error bars
=============================

Weighted light curves
---------------------

``HENlcurve --weight-on ATTR`` gives each photon a weight :math:`w`, for example
the probability that it comes from the source and not from the background. Each
bin of the light curve contains the sum of the weights of its photons,

.. math::

    C = \sum_i w_i ,

and its error bar is

.. math::

    \sigma_C = \sqrt{\sum_i w_i^2} .

The reason is that the number of photons in the bin follows Poisson statistics:
a source that emits on average :math:`N` photons of weight :math:`w` per bin
gives a sum with mean :math:`w N` and variance :math:`w^2 N`. Photons with
different weights are independent, so their variances add up. If all weights are
1, this is the usual :math:`\sqrt{N}`. Energy and PI selections apply to the
photons and to their weights.

Weighted pulsation searches
---------------------------

``HENefsearch --weight-on ATTR`` and ``HENzsearch --weight-on ATTR`` use the same
photon weights. Photons that probably come from the background then count less, and
fainter pulsations become visible. ``ATTR`` is the name of a column of the event
list, with one number per photon.

Each bin of the pulse profile contains the sum of the weights, with the error bar
above. The :math:`Z^2_n` statistic becomes (`Kerr 2011
<https://ui.adsabs.harvard.edu/abs/2011ApJ...732...38K>`__)

.. math::

    Z^2_n = \frac{2}{\sum_i w_i^2} \sum_{k=1}^{n}
    \left[\left(\sum_i w_i \cos k\phi_i\right)^2 +
    \left(\sum_i w_i \sin k\phi_i\right)^2\right] ,

where :math:`\phi_i` is the pulse phase of each photon, from 0 to :math:`2\pi`. If
there is no pulsation, it follows the same distribution as without weights, so the
detection levels do not change.

We verified it with simulations of 200 photons from a source and 5000 from the
background, in 100 s. Without pulsations, in 28000 trials with :math:`Z^2_2`, the
detection levels for a false alarm probability of 10%, 1% and 0.1% were exceeded
10.4%, 1.0% and 0.12% of the times. With a pulsed source, the average :math:`Z^2_2` at the
pulse frequency was 16 without weights and 105 with weights.

The pulsed amplitude and its upper limit refer to the *weighted* profile. They use
the number of photons without weights that would give the same relative noise,

.. math::

    N_{\rm eff} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2} .

If Numba is installed, a search with weights takes the same time as one without. The
``--fast``, ``--ffa`` and ``--transient`` searches do not support weights.

Light curves from FITS files
----------------------------

``HENlcurve --fits-input`` reads the error bars from the file, from the column
``ERROR`` (or ``ERROR1``, if the rates are in ``RATE1``). HENDRICS then uses them
to calculate how much noise there is in the light curve.

This matters when the background has been subtracted. Imagine a source that gives
10 photons per bin, on top of a background of 30. We measure 40 photons, with an
uncertainty of :math:`\sqrt{40}`. After subtracting the background, 10 photons
per bin are left, but the uncertainty is still at least :math:`\sqrt{40}`: the
noise of the background does not go away. If we calculated the noise from the 10
photons that are left, as one does for photon counts, its variance would be at
least 4 times too small, and the noise in the power spectrum 4 times too high
with respect to the expected level.

If the file has no error bars, or if they are just the square root of the counts,
HENDRICS assumes that the light curve contains photon counts, with no background
subtracted.

.. _color-bins:

Bins and error bars of the colors
---------------------------------

If you do not choose the bands with ``-e``, ``HENcolors`` uses all the energies in the files, and divides them at the
median: half of the photons are below it, and half above. The median depends on the source and on the mission. To
compare the colors of different observations, always choose the same bands.

A color is the number of photons in an energy band, :math:`N_2`, divided by the number of photons in another
band, :math:`N_1`. With very few photons this ratio is not useful: it can be zero or infinite, and its
error bar has no meaning. So, ``HENcolors`` needs at least 20 photons in both bands (you can change this number
with ``--min-counts``). It works like this:

1. it divides each good time interval in bins, as long as you ask with ``--bintime``. As always, the time left at the
   end, shorter than a bin, is not used;
2. if a bin does not have enough photons, it is joined to the next one, until there are enough. So, bright sources have
   bins of the same length, and faint sources have longer bins. If the time left at the end can help, it is used;
3. if there are still not enough photons at the end of a good time interval, they go in the bin before. If there is no bin
   before in the same interval, the bin continues in the next good time interval, over the gap;
4. the last photons of the observation, if they are not enough for a bin, are not used.

There is a warning if some bins are longer than you asked. If all the photons are not enough for one bin, there is a warning and no
output file. With ``--min-counts 0``, all bins have the same length. If there are no photons in one of the bands,
the color is "not a number" (NaN), and it is not in the plots.

The numbers of photons in the two bands are independent. For independent quantities, we sum the squares of the
relative errors, that are :math:`1/\sqrt{N}`:

.. math::

   \sigma = \frac{N_2}{N_1} \sqrt{\frac{1}{N_1} + \frac{1}{N_2}}

Before version 9, HENDRICS summed the errors and not their squares, so the error bars were too large, up to
1.4 times. We checked it with simulations of a constant source: the scatter of the colors is now equal to their
error bars.
