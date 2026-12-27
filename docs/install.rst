.. _install:

Installation
============

You need Python 3.12 or later. We recommend installing HENDRICS in its own environment (a
separate folder with its own Python packages), so that it cannot conflict with other
programs:

::

    $ python -m venv hendrics_env
    $ source hendrics_env/bin/activate
    $ pip install "hendrics[recommended]"

This also installs the packages that HENDRICS needs, such as `Stingray
<https://docs.stingray.science>`__, and `Numba <https://numba.pydata.org>`__, which makes
many calculations much faster. The quotes are needed, because many shells give a meaning to
square brackets.

To check that it works, ask for the help of a command:

::

    $ HENreadevents --help

HENDRICS starts from cleaned event files. To make them, and to use `XSpec
<https://heasarc.gsfc.nasa.gov/xanadu/xspec/>`__, you also need `HEASoft
<https://heasarc.gsfc.nasa.gov/lheasoft/>`__.

Optional packages
-----------------

Some features need other packages. The names in square brackets install them together with
HENDRICS:

==================================  ==========================================================
Command                             What it adds
==================================  ==========================================================
``pip install hendrics``            Only the necessary packages
``"hendrics[recommended]"``         Numba, for speed
``"hendrics[all]"``                 Numba, and:

                                    - `PINT <https://github.com/nanograv/pint/>`__
                                      (``pint-pulsar``), to use pulsar parameter files
                                    - ``scikit-image``, to find better the peaks of the searches
                                      over frequency and frequency derivative
                                    - ``imageio``, for the animations of
                                      ``HENzsearch --transient``
                                    - ``pandas``, for two experimental Python functions
                                    - ``netCDF4``, to read the ``.nc`` files written by
                                      HENDRICS before version 8.6
``"hendrics[gpu]"``                 CuPy, to run some pulsation searches on an NVIDIA graphics
                                    card. It is often better to install CuPy separately: see
                                    :ref:`gpu`
==================================  ==========================================================

``HENparfspec --method mpi``, to use many computers of a cluster together, also needs
``mpi4py`` (``pip install mpi4py``) and an installation of MPI, the system that lets the
computers communicate.

Development version
-------------------

To use the latest changes, before they are released:

::

    $ git clone https://github.com/StingraySoftware/HENDRICS
    $ cd HENDRICS
    $ pip install -e ".[recommended]"

With ``-e``, the commands use the files in this folder, so ``git pull`` is enough to update
them. If you want to change the code, see :doc:`developers/contributing`.
