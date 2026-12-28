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

(quicklook-tutorial)=
# First analysis

In this tutorial we start from the event files of an X-ray source, and we arrive to a
spectrum that shows how its light changes with time.

You only need to know what a power spectrum is: it splits the changes of a signal into
different frequencies, and says how strong each of them is. If you never used one with X-ray
data, [this review by Michiel van der
Klis](https://pure.uva.nl/ws/files/2212461/47104_Fourier_techniques.pdf) is a very good place
to start.

HENDRICS works one step at a time. Each step is a command that reads a file and writes a new
one:

1. read the **events**, i.e. the arrival time and the energy of each photon;
2. count the photons in short time intervals (bins), to make a **light curve**;
3. calculate the **frequency spectra** (power spectrum, cross spectrum);
4. **average** nearby frequencies, to see the signals better;
5. **plot** the result, or save it for another program.

To follow this page on your computer, {ref}`install HENDRICS <install>`, download
{download}`simulate_observation.py`, and type the commands in a terminal, without the
exclamation mark at the start. You can also download the whole page as a
{nb-download}`notebook <quicklook.ipynb>`.

## The data

We use a simulated observation of an imaginary neutron star, so that we know the right
answers. The simulation imitates NuSTAR, a satellite with two identical detectors, called FPMA
and FPMB. It writes one file for each of them.

```{code-cell} ipython3
!python simulate_observation.py
```

With real data, you start from the *cleaned* event files, those made by the software of each
mission (e.g. `nupipeline` for NuSTAR). If you look for pulsations, you should also correct
the arrival times for the motion of the Earth, for example with the tool `barycorr`.

## Read the events

```{code-cell} ipython3
!HENreadevents 002A.evt 002B.evt
!ls *_ev.h5
```

The new files end with `_ev.h5`, and their names contain the mission and the detector.
`HENreadfile` prints what is inside:

```{code-cell} ipython3
!HENreadfile 002A_nustar_fpma_ev.h5
```

GTI are the **good time intervals**, the times when the detector was observing the source.
Here there are two of them. In between, the Earth was hiding the source.

The files of the missions do not contain the energy of each photon, but a number called *PI
channel*. For many missions (NuSTAR, XMM-Newton, NICER, RXTE and others) HENDRICS knows how to
calculate the energy from it. If it does not, or if you do not want to use its approximate
values, use `HENcalibrate` with the response matrix (`.rmf`) of your observation.

## Make a light curve

`HENlcurve` counts the photons in each time bin. We choose two things:

- the length of the bins, with `-b`. The highest frequency that we can study is 1 / (2 × bin
  length). A negative number is a power of 2: with `-b -8`, the bins last 2<sup>-8</sup> =
  1/256 s, and the spectrum arrives to 128 Hz;
- the energies of the photons, with `-e`: here, between 3 and 30 keV.

```{code-cell} ipython3
!HENlcurve 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -e 3 30
!ls *E3-30_lc.h5
```

In real NuSTAR data, the background often increases at the start and at the end of each GTI.
You can ignore, for example, the first 100 s and the last 300 s of each of them by adding
`--safe-interval 100 300`.

Such short bins only contain zero or one photon, and a plot would not say much. To look at the
light curve, let us make another one with bins of 16 s:

```{code-cell} ipython3
from IPython.display import Image

!HENlcurve 002A_nustar_fpma_ev.h5 -b 16 -e 3 30 -o slow_lc.h5
!HENplot slow_lc.h5 --figname lightcurve.png
Image("lightcurve.png")
```

The red area is the gap between the two GTIs. There are no data there, so ignore the line that
crosses it. `HENplot` opens a window with the plot. With `--figname`, it saves the plot in a
file.

## Calculate the cross spectrum

When NuSTAR detects a photon, it cannot detect another one for about 2.5 ms (the *dead time*).
This changes the shape of the power spectrum, and with bright sources it is a serious problem.
The solution is to compare the two detectors: they see the same source, but their dead times
are independent. This is what the **cross spectrum** does. Its real part, the **cospectrum**,
is the best replacement for the power spectrum with NuSTAR data ([Bachetti et al.
2015](https://arxiv.org/abs/1409.3248)).

```{code-cell} ipython3
!HENfspec 002A_nustar_fpma_E3-30_lc.h5 002B_nustar_fpmb_E3-30_lc.h5 \
    -k CPDS -f 128 --norm frac -o 002
!ls 002_cpds.h5
```

- `-k CPDS` asks for the cross spectrum (also called cross power density spectrum). To have the
  power spectra of the two detectors too, use `-k PDS,CPDS`;
- `-f 128` cuts the light curves in segments of 128 s, calculates a spectrum for each, and
  averages them. The lowest frequency is 1/128 Hz. Longer segments show lower frequencies, but
  there are fewer of them to average. The segments never include the gap between the GTIs;
- `--norm frac` measures the variability as a fraction of the brightness of the source
  (*fractional r.m.s. normalization*). The default is the normalization by Leahy et al. (1983),
  where the noise of the photons is easier to recognize;
- `-o 002` is the start of the name of the new file.

You can also skip the light curves, and give the event files to `HENfspec`, with the length of
the bins:

    $ HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 \
        -k CPDS -f 128 --norm frac -o 002

## Average nearby frequencies

The spectrum has thousands of frequencies, and each value is noisy. `HENrebin` averages nearby
values:

- if the number after `-r` is an integer, it is how many of them to join;
- otherwise, each frequency bin is wider than the previous one by this fraction. With `-r 0.03`,
  each bin is 1.03 times wider than the previous one. This is the best choice when the plot has
  a logarithmic scale.

```{code-cell} ipython3
!HENrebin 002_cpds.h5 -r 0.03
!HENplot 002_cpds_rebin0.03.h5 --figname cospectrum.png
Image("cospectrum.png")
```

The plot shows the cospectrum multiplied by the frequency. We can see three different things:

- the wide bump below 2 Hz: the brightness changes randomly, on times of about one second or
  longer;
- the peak at 3 Hz, a **quasi-periodic oscillation** (QPO): the source flickers almost
  regularly;
- the very narrow peak close to 10 Hz, a **pulsation**: the neutron star rotates 9.9 times per
  second. {ref}`pulsation-searches-tutorial` explains how to study it.

Above 10 Hz there is only noise, that goes up and down around zero.

```{code-cell} ipython3
:tags: [remove-cell]

# This cell is not in the web page. It checks that the text above is true
import numpy as np
import simulate_observation as truth
from hendrics.io import load_events, load_pds

events = load_events("002A_nustar_fpma_ev.h5")
assert np.allclose(events.gti - truth.START, truth.GTI)
spectrum = load_pds("002_cpds.h5")
frequency, power = np.asarray(spectrum.freq), spectrum.power.real
qpo = (frequency > 2) & (frequency < 5)
smooth = np.convolve(power, np.ones(32) / 32, mode="same")
assert abs(frequency[qpo][np.argmax(smooth[qpo])] - truth.QPO[0]) < 0.3
high = frequency > 5
assert abs(frequency[high][np.argmax(power[high])] - truth.PULSE_FREQUENCY) < 0.01
noise = power[frequency > 11]
assert abs(noise.mean()) < 5 * noise.std() / np.sqrt(noise.size)
```

## Time lags

If the same change reaches one detector, or one energy band, later than the other, the cross
spectrum also measures the delay. `HENlags` calculates it at each frequency, and writes a text
file with three columns: frequency, lag in seconds, and its error.

```{code-cell} ipython3
!HENlags 002_cpds_rebin0.03.h5
!head -5 002_cpds_rebin0.03_lags.qdp
```

Here the two light curves have the same energies, so there should be no lag, and indeed the
values are compatible with zero. Lags become interesting between different energies: the
photons with higher energy could arrive later, for example, because they come from farther away.

## Fit the spectrum with XSpec

`HEN2xspec` saves a spectrum in a format that [XSpec](https://heasarc.gsfc.nasa.gov/xanadu/xspec/)
can read. With `--flx2xsp`, it also calls the HEASoft tool that makes the final files (you
need HEASoft for this):

    $ HEN2xspec 002_cpds_rebin0.03.h5 --flx2xsp

The new files are `002_cpds_rebin0.03.pha` and `002_cpds_rebin0.03.rsp`. For example, you can fit
them with three Lorentzian curves, one for each bump or peak:

    $ xspec
    XSPEC> data 002_cpds_rebin0.03.pha
    XSPEC> cpd /xw; setp ener; setp comm log y
    XSPEC> mo lore + lore + lore
    XSPEC> fit
    XSPEC> pl eufspe delchi

XSpec was made for energy spectra, so it calls "energy" what is a frequency here.

## All the steps with one command

`HENquicklook` runs the steps above for you: light curve, spectra, average of nearby frequencies,
and plots. It also calculates two new things:

- the **hardness ratio**: the number of photons with high energy, divided by the number with low
  energy. If it changes with time, the source is changing its spectrum;
- the **r.m.s. amplitude** in some ranges of frequency: how much the brightness changes on
  average, as a percentage of the mean brightness.

```{code-cell} ipython3
!HENquicklook 002A.evt 002B.evt -o first_look
!ls first_look/*.html first_look/*.png
```

Open the file `002_quicklook.html` with a web browser. It contains all the plots, the most important
numbers, the settings, and **the list of the commands** that give the same results one by one. You can
copy them, and change what you want. The page is a single file and does not contain the names of your
folders, so you can send it to your colleagues.

```{code-cell} ipython3
Image("first_look/002_fad_cpds_rebin0.03.png")
```

This is the same cospectrum as before, with two differences: it uses all the photons
in the files, and it is corrected for dead time (see {ref}`dead-time`).

Some settings depend on the mission and on the data. They are only a starting point: a good choice for one source can be
wrong for another. To change them, write them in a file:

```{code-cell} ipython3
!HENquicklook 002A.evt 002B.evt --write-config settings.yaml
!head -20 settings.yaml
```

Change the numbers in this file with a text editor. If you delete a line, `HENquicklook` chooses the
value. Then, use the file for this observation, or for others:

    $ HENquicklook 002A.evt 002B.evt -c settings.yaml -o new_look

```{code-cell} ipython3
:tags: [remove-cell]

# This cell is not in the web page. It checks that the text above is true
from pathlib import Path

page = Path("first_look/002_quicklook.html").read_text(encoding="utf-8")
assert "HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5" in page
assert "Some steps failed" not in page
corrected = load_pds("first_look/002_fad_cpds.h5")
assert corrected.deadtime_correction == "fad"
```

## What next?

- {ref}`data-exploration-tutorial`: choose the good data and the energies;
- {ref}`power-spectra-tutorial`: dead time, normalizations, models, and lags between energies;
- {ref}`pulsation-searches-tutorial`: find a pulsation and measure its frequency;
- {ref}`commands`: all the commands;
- if you have more than one file, many commands accept all of them together, and `--nproc 4`
  works on four files at the same time. To use many processors for a single long observation,
  see `HENparfspec`.
