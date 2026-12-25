Installation Instructions
=========================

Prerequisites
-------------

You'll need a recent python 3.12+ installation.
The main dependency is

1. `Stingray <https://github.com/stingraysoftware/stingray>`__ 3.0 or later,

which in turn depends on

2. `Numpy <https://numpy.org/>`__;

3. `Matplotlib <https://matplotlib.org/>`__;

4. `Scipy <https://scipy.org/>`__;

5. `Astropy <https://www.astropy.org/>`__;

6. `h5py <https://www.h5py.org/>`__ and `PyYAML <https://pyyaml.org/>`__, to save
   products as HDF5 files.

**Optional but recommended** dependencies are:

7. `Numba <https://numba.pydata.org>`__;

8. `pint <https://github.com/nanograv/pint/>`__;

9. the `netCDF4 python bindings <https://github.com/Unidata/netcdf4-python>`__, only
   to read the ``.nc`` files produced by HENDRICS before version 8.6.

You should also
have a working `HEASoft <https://heasarc.gsfc.nasa.gov/lheasoft/>`__
installation to produce the cleaned event files and to use
`XSpec <https://heasarc.gsfc.nasa.gov/xanadu/xspec/>`__.

Installing releases
-------------------
::

    $ pip install hendrics

The optional dependencies above are grouped into two extras, so that they do
not have to be listed by hand:

::

    $ pip install "hendrics[recommended]"

for ``numba``, or

::

    $ pip install "hendrics[all]"

which adds ``netcdf4``, ``pint-pulsar``, ``pandas``, ``imageio`` and
``scikit-image``. Note the quotes: without them the shell reads the square
brackets itself.

Before an important release, we publish a "release candidate", a preliminary version to
look for the last bugs. The commands above ignore it. To try it, write its version
explicitly, preferably in a new environment:

::

    $ pip install hendrics==9.0rc1

With ``uv``, add the release candidate of Stingray:
``uv pip install "hendrics==9.0rc1" "stingray>=3.0rc1"``.

If something does not work, or a result looks wrong, please open a
`new issue <https://github.com/StingraySoftware/HENDRICS/issues>`__.


Installing the Development version
----------------------------------

Download
~~~~~~~~

Download the distribution directory:

::

    $ git clone git@github.com:StingraySoftware/HENDRICS

Or

::

    $ git clone https://github.com/StingraySoftware/HENDRICS

To update the software, just run

::

    $ git pull

from the source directory (usually, the command gives troubleshooting
information if this doesn't work the first time).

Installation
~~~~~~~~~~~~

Install the dependencies above; then, enter the distribution directory and run

::

    $ pip install .

this will check for the existing dependencies and install the files in a
proper way. From that point on, executables will be somewhere in your
PATH and python libraries will be available in python scripts with the
usual

.. code-block :: python

    import hendrics
