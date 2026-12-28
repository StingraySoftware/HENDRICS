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

(variability-energy-tutorial)=
# Variability, energy and time

A source can be more variable at some energies than at others, and its variability can change with
time. This can tell us where the variability comes from. For example, if only the photons with high
energy are variable, probably those with low energy come from a different, quieter region.

You should know the ideas in {ref}`power-spectra-tutorial`. To follow this page on your computer,
download {download}`simulate_observation.py`, or the whole page as a
{nb-download}`notebook <variability_energy.ipynb>`.

```{code-cell} ipython3
!python simulate_observation.py
!HENreadevents 002A.evt 002B.evt
```

The light of our imaginary source has two parts: one is constant, with low energies, and the other is
variable, with energies up to 30 keV.

## How the variability changes with energy

`HENvarenergy --rms` measures the fractional r.m.s. amplitude (see {ref}`power-spectra-tutorial`) in more than
one energy band:

```{code-cell} ipython3
!HENvarenergy 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --cross-instr --rms --norm frac -b -6 --segment-size 100 --freq-interval 0.1 1 --energy-values 3 30 5 log
!grep -v "#" 002A_nustar_fpma_rms.ecsv
```

- `--energy-values 3 30 5 log` divides the energies from 3 to 30 keV in 5 bands. With `log`, the bands at
  higher energies are wider. With `lin`, they are all the same;
- `--freq-interval 0.1 1` only considers the variability between 0.1 and 1 Hz;
- `--segment-size` and `-b` are the length of the segments and of the bins, as in `HENfspec`;
- `--cross-instr` compares the two detectors, to avoid the problems with dead time.

The result is a text table. Its columns are the start and the end of the band (in keV), the
amplitude, and its error. `HENplot` plots it:

```{code-cell} ipython3
from IPython.display import Image

!HENplot 002A_nustar_fpma_rms.ecsv --figname rms.png
Image("rms.png", width=500)
```

The horizontal bars are the energy bands, and the vertical ones are the errors. To make your own
figures, you can read the table in Python with `Table.read("002A_nustar_fpma_rms.ecsv")`, where `Table`
is from `astropy.table`.

The amplitude is lower at 3–5 keV. This is right: many of those photons come from the constant part.

## How the lag changes with energy

With `--lag`, the command measures how late each band is, compared to the reference band chosen with
`--ref-band`:

```{code-cell} ipython3
!HENvarenergy 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --cross-instr --lag --ref-band 3 5 -b -6 --segment-size 100 --freq-interval 0.1 5 --energy-values 5 20 4 log
```

```{code-cell} ipython3
!HENplot 002A_nustar_fpma_lag.ecsv --figname lag.png
Image("lag.png", width=500)
```

The photons with higher energies arrive later. In the simulation, the photons at 10 keV are about 0.05 s
later than those at 3 keV.

The other options of `HENvarenergy` are:

- `--covariance`: similar to the r.m.s. amplitude, but it only measures the part that varies together
  with the reference band. It is better when there are few photons;
- `--count`: the number of photons in each band.

## How the variability changes with time

The quickest way to see it is the **excess variance**. We cut the light curve in pieces, and we measure how
much each of them varies, after subtracting the noise of the photons. With `--norm fvar` the result is
the fractional amplitude. See [Vaughan et al.
(2003)](https://ui.adsabs.harvard.edu/abs/2003MNRAS.345.1271V/abstract) for the details.

```{code-cell} ipython3
!HENlcurve 002A_nustar_fpma_ev.h5 -b 1 -e 3 30 -o one_second_lc.h5
!HENexcvar one_second_lc.h5 --chunk-length 200 --fraction-step 1 --norm fvar
!head -6 one_second_fvar.qdp
```

The columns are the time in the middle of each piece, half of its length, the amplitude, and its error.

```{code-cell} ipython3
!HENplot one_second_fvar.qdp --figname fvar.png
Image("fvar.png", width=500)
```

The amplitude is always about the same.

Files in QDP format do not say what they contain: `HENplot` understands it from the end of the name
(here, `_fvar.qdp`). If you change it, the labels of the plot will only be "Column 1" and "Column 2".

`--fraction-step 1` means that the pieces are one after the other. By default they overlap by half.
Do not use the default for now: because of [a known
problem](https://github.com/StingraySoftware/stingray/issues/1213), the last pieces can go beyond the
end of the good time intervals, and the results there are wrong.

## Power colors

**Power colors** ([Heil et al. 2015](https://ui.adsabs.harvard.edu/abs/2015MNRAS.448.3339H/abstract)) describe the
shape of a power spectrum with only two numbers. They are the ratios between the variability at different
frequencies, as the normal colors are the ratios between the photons at different energies. They are useful to see
if the shape changes with time, when there is not enough signal to fit a model.

```{code-cell} ipython3
!HENpowercolors 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --cross --segment-size 256 --rebin 4 -o power_colors.h5
```

`--cross` uses the two detectors together, and `--rebin 4` averages four segments for each point.
The frequencies are 1/256, 1/32, 1/4, 2, and 16 Hz. You can change them with `--frequency-edges`.

```{code-cell} ipython3
import matplotlib.pyplot as plt

from hendrics.io import load_data

colors = load_data("power_colors.h5")

plt.figure(figsize=(4.5, 3.5))
plt.errorbar(
    colors["pc1"], colors["pc2"], xerr=colors["pc1_err"], yerr=colors["pc2_err"], fmt="o"
)
plt.xlabel("(1/256–1/32 Hz) / (1/4–2 Hz)")
plt.ylabel("(1/32–1/4 Hz) / (2–16 Hz)");
```

The points are compatible with each other, so the shape of the spectrum does not change during the
observation.

```{warning}
At the moment, the first color is the *inverse* of the one of Heil et al. (2015). So, do not compare it
with the values in the literature, and do not use the *hue* and the source states that `HENplot` shows.
```

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import numpy as np
import simulate_observation as truth
from astropy.table import Table


def variance(f_min, f_max):
    """Variance of the variable part between two frequencies."""
    total = 0
    for center, width, rms in (truth.BROAD_NOISE, truth.QPO):
        area = np.arctan((np.array([0, f_min, f_max, 1000]) - center) / (width / 2))
        total += rms**2 * (area[2] - area[1]) / (area[3] - area[0])
    return total


def variable_photons(e_min, e_max):
    """Average number of photons per second in the variable part."""
    return truth.VARIABLE_RATE * (1 / e_min - 1 / e_max) / (1 / 3 - 1 / 30)


def variable_fraction(e_min, e_max):
    """Fraction of the photons that are in the variable part."""
    constant = truth.CONSTANT_RATE * (np.exp(3 - e_min) - np.exp(3 - e_max))
    variable = variable_photons(e_min, e_max)
    return variable / (variable + constant)


# Dead time makes the variability weaker
rate = truth.CONSTANT_RATE + truth.VARIABLE_RATE
rate /= 1 + truth.PULSE_AMPLITUDE  # The simulation removes some photons to make the pulsation
weaker = 1 / (1 + rate * truth.DEADTIME)

rms = Table.read("002A_nustar_fpma_rms.ecsv")
expected = np.array(
    [variable_fraction(row["start_energy"], row["stop_energy"]) for row in rms]
) * np.sqrt(variance(0.1, 1)) * weaker
assert np.all(np.abs(rms["spectrum"] - expected) < 4 * rms["error"] + 0.05 * expected)
assert rms["spectrum"][0] < 0.8 * rms["spectrum"][2]


def average_delay(e_min, e_max):
    energy = 1 / np.linspace(1 / e_max, 1 / e_min, 10001)
    return truth.LAG * np.log10(energy / 3).mean()


lag = Table.read("002A_nustar_fpma_lag.ecsv")
expected = np.array(
    [average_delay(row["start_energy"], row["stop_energy"]) for row in lag]
) - average_delay(3, 5)
assert np.all(np.abs(lag["spectrum"] - expected) < 4 * lag["error"])
assert np.sum(lag["spectrum"] / lag["error"]) > 5

fvar = np.genfromtxt("one_second_fvar.qdp", skip_header=2).T
assert fvar.shape[1] == 31  # 16 pieces in the first interval, 15 in the second
expected = variable_fraction(3, 30) * np.sqrt(variance(1 / 200, 0.5)) * weaker
assert abs(fvar[2].mean() / expected - 1) < 0.2

# The first color is upside down (see the warning above). If this is solved, update the text
expected = np.log10(variance(1 / 256, 1 / 32) / variance(1 / 4, 2))
assert abs(abs(np.log10(colors["pc1"].mean())) - abs(expected)) < 0.15
expected = np.log10(variance(1 / 32, 1 / 4) / variance(2, 16))
assert abs(np.log10(colors["pc2"].mean()) - expected) < 0.3
```

## What next?

- {ref}`dynamical-spectra-tutorial`: how the whole power spectrum changes with time;
- {ref}`quicklook-tutorial` and {ref}`power-spectra-tutorial`: the basics of frequency spectra;
- {ref}`commands`: all the commands.
