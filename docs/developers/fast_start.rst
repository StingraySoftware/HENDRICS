.. _fast-start:

Keeping the start of the commands fast
======================================

Each command, like ``HENrebin``, is a new Python session. Before doing anything, it
loads all the packages that are imported at the top of the HENDRICS files, also if
it only prints the help. Some packages take a long time to load, and most commands do
not use them.

**The rule.** Import these packages inside the functions that use them, not at the
top of the file:

* PINT, Matplotlib, pandas, scikit-image, ``imageio``;
* ``scipy.interpolate``, ``scipy.optimize``, ``scipy.signal``, ``scipy.stats``;
* ``astropy.modeling``;
* ``stingray.modeling`` and ``stingray.pulse``. The second one also loads PINT,
  Matplotlib and most of SciPy.

For example::

    def plot_something(x, y):
        import matplotlib.pyplot as plt

        plt.plot(x, y)

Do not do this for packages that take a few milliseconds, or that every command
needs (NumPy, ``stingray.events``...): it makes the code harder to read, and nothing
becomes faster.

**Optional packages.** To know if a package is installed, do not import it: use
``importlib.util.find_spec("imageio") is not None``. PINT is different, because
another package has the same name (``pint``, for the units of measurement). For this
reason, ``HAS_PINT`` and ``get_model`` in ``hendrics.base`` really import PINT, the
first time that some code asks for them. Import these two names inside the
functions, or PINT is loaded at the start again.

**How to check.** This lists the time spent to load each package, in microseconds::

    python -X importtime -c "import hendrics.rebin"

``hendrics/tests/test_imports.py`` fails if one of the main modules loads a slow
package at the start. Measure also a complete command, with some data: if the command
always uses the package, the time only moves from the start to a later moment.

**What remains.** Most of the time that remains is needed to load Stingray, that
loads Numba and parts of Astropy. ``HENphaseogram`` still loads everything at the
start: its window is made of Matplotlib objects, so it always needs it.
