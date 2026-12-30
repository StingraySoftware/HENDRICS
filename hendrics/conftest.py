# This file is used to configure the behavior of pytest when using the Astropy
# test infrastructure. It needs to live inside the package in order for it to
# get picked up when running the tests inside an interpreter using
# packagename.test

import os

import pytest
from stingray.loggingconfig import setup_logger

from astropy import log

try:
    from pytest_astropy_header.display import (
        PYTEST_HEADER_MODULES,
        TESTED_VERSIONS,
    )

    ASTROPY_HEADER = True
except ImportError:
    ASTROPY_HEADER = False


try:
    import matplotlib as mpl
except ImportError:
    pass
else:
    mpl.use("Agg")


def pytest_configure(config):
    if ASTROPY_HEADER:
        config.option.astropy_header = True

        # Customize the following lines to add/remove entries from the list of
        # packages for which version numbers are displayed when running the tests.
        PYTEST_HEADER_MODULES.pop("Pandas", None)
        PYTEST_HEADER_MODULES["scikit-image"] = "skimage"

        from . import __version__

        packagename = os.path.basename(os.path.dirname(__file__))
        TESTED_VERSIONS[packagename] = __version__


@pytest.fixture(autouse=True)
def restore_log_level():
    """Put back the log level that a test found, because many commands change it for the whole run."""
    level, stingray_level = log.level, setup_logger().level
    yield
    log.setLevel(level)
    setup_logger().setLevel(stingray_level)
