---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(data-exploration-tutorial)=
# Data exploration

Before looking for fast variability, it is a good idea to look at the data: is the source
steady? Does its color change? Are there intervals with too much background? This tutorial shows
how to answer, and how to choose the good photons.

If you never used HENDRICS, start from {ref}`quicklook-tutorial`. To follow this page on your
computer, download {download}`simulate_observation.py`, or the whole page as a
{nb-download}`notebook <data_exploration.ipynb>`.

## The data

We use the simulated observation of {ref}`quicklook-tutorial`, with a difference: the option
`--flare` adds some background at the end of the first good time interval (GTI). It is similar to
what happens in real life when a satellite gets close to regions with many charged particles.

```{code-cell} ipython3
!python simulate_observation.py --flare
!HENreadevents 002A.evt 002B.evt
!ls *_ev.h5
```

Some useful options of `HENreadevents`:

- `--min-length 512` ignores the GTIs shorter than 512 s;
- `--gti-string` chooses the GTIs to use, if the file contains more than one list. HENDRICS knows
  the names used by most missions. But if the GTIs look strange, or if you made your own, you can
  write the names here. For example, `--gti-string 'GTI001,STDGTI01'`.

## Look at the light curve

Let us count the photons between 3 and 30 keV, in bins of 10 s:

```{code-cell} ipython3
from IPython.display import Image

!HENlcurve 002A_nustar_fpma_ev.h5 -b 10 -e 3 30
!HENplot 002A_nustar_fpma_E3-30_lc.h5 --figname lightcurve.png
Image("lightcurve.png")
```

The red area is the gap between the two GTIs. Just before it, the source seems to become much
brighter. Is it real?

## Look at the colors

In X-ray astronomy, a **color** is the ratio between the photons in two energy bands. When the
source is "harder", a larger fraction of its photons has high energy, and the color increases.
`HENcolors` calculates how a color changes with time. The four numbers are the limits of the two
bands: here we calculate (5–8 keV) / (3–5 keV), and (12–30 keV) / (8–12 keV), every 50 s. If there are
fewer than 20 photons in one of the bands, `HENcolors` makes the bin longer. You can change this
number with the option `--min-counts`. Without `-e`, it uses all the energies, and divides them where
half of the photons are below, and half above.

```{code-cell} ipython3
!HENcolors 002A_nustar_fpma_ev.h5 -b 50 -e 3 5 5 8
!HENcolors 002A_nustar_fpma_ev.h5 -b 50 -e 8 12 12 30
```

By plotting a color against the other, we get a **color-color diagram**:

```{code-cell} ipython3
!HENplot --CCD 002A_nustar_fpma_E_8-5_over_5-3.h5 002A_nustar_fpma_E_30-12_over_12-8.h5 --figname colors.png
Image("colors.png")
```

Each point is an interval of 50 s.

Almost all the points are together, so the color of the source does not change. A few points are
far from the others: they are the last ones before the gap. The new photons have higher energies
than those of the source, so they are probably background.

## Remove the bad intervals

There are two ways to do it.

The first is to ignore the start and the end of each GTI. Many commands can do it, with the option
`--safe-interval`. For example, to ignore the last 200 s of each GTI:

```{code-cell} ipython3
!HENlcurve 002A_nustar_fpma_ev.h5 -b 10 -e 3 30 --safe-interval 0 200 -o safe_lc.h5
!HENplot safe_lc.h5 --figname safe.png
Image("safe.png")
```

The gray line shows the data that we are ignoring. This method is easy, but we also lose the good
data at the end of the second GTI.

The second is to create new GTIs, by writing a condition. Here we choose the bins of the light
curve with less than 700 photons:

```{code-cell} ipython3
!HENcreategti 002A_nustar_fpma_E3-30_lc.h5 --filter "counts < 700" --create-only
!HENcreategti 002A_nustar_fpma_ev.h5 --apply-gti 002A_nustar_fpma_E3-30_gti.h5
!ls *gti*
```

The first command writes the new GTIs in a file, and the second applies them to the events. The new
file ends with `_gtifilt.h5`. Its light curve does not contain the background any more:

```{code-cell} ipython3
!HENlcurve 002A_nustar_fpma_ev_gtifilt.h5 -b 10 -e 3 30 -o clean_lc.h5
!HENplot clean_lc.h5 --figname clean.png
Image("clean.png")
```

Be careful! If a condition removes the bins that are a bit too bright, it can also remove real
variability of the source. Only use it for changes that are much larger than the normal ones, and
that you understand.

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import numpy as np
import simulate_observation as truth
from hendrics.io import load_events, load_lcurve

events = load_events("002A_nustar_fpma_ev.h5")
color = load_lcurve("002A_nustar_fpma_E_8-5_over_5-3.h5")
hard = load_lcurve("002A_nustar_fpma_E_30-12_over_12-8.h5")
clean = load_events("002A_nustar_fpma_ev_gtifilt.h5")
flare_start = truth.GTI[0][1] - 150

energy = events.energy
ratio = ((energy >= 5) & (energy < 8)).sum() / ((energy >= 3) & (energy < 5)).sum()
assert abs(np.median(color.countrate) / ratio - 1) < 0.05
time = hard.time - truth.START
flare = (time > flare_start) & (time < truth.GTI[0][1])
assert hard.counts[flare].min() > hard.counts[~flare].max()

new_gti = clean.gti - truth.START
assert new_gti.shape == (2, 2)
assert flare_start - 20 <= new_gti[0, 1] <= flare_start + 60
assert new_gti[1, 1] - new_gti[1, 0] > 3150
```

## Choose the energies

Many commands have an option to choose the energies. If you want a new event file with only the
photons between 3 and 10 keV, use `HENfiltevents`:

```{code-cell} ipython3
!HENfiltevents 002A_nustar_fpma_ev_gtifilt.h5 --emin 3 --emax 10
```

## Join and split

`HENjoinevents` puts the photons of more than one file together, for example those of the two
detectors, when we want as many photons as possible. If the files are from different detectors, it
stops with an error, unless you confirm with `--ignore-instr`. `HENsplitevents` does the opposite: here, it cuts
the observation in parts of 2000 s.

```{code-cell} ipython3
!HENjoinevents 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --ignore-instr -o 002_ev.h5
!HENsplitevents 002_ev.h5 -l 2000
!ls 002_*
```

## What next?

- {ref}`quicklook-tutorial`: calculate the frequency spectra;
- {ref}`pulsation-searches-tutorial`: look for pulsations;
- [an older video](https://www.youtube.com/watch?v=pMericAWmLU) shows a similar analysis with real
  data. Some options could have changed since then.
