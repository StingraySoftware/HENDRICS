# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Function to sum frequency spectra."""

from stingray.utils import assign_value_if_none

from astropy import log

from . import history
from .fspec import average_periodograms
from .io import HEN_FILE_EXTENSION, get_file_type, save_pds


@history.one_product()
def sum_fspec(files, outname=None):
    """Take a bunch of (C)PDSs and sums them."""
    # Read the first file, and hold on to it: the generator below would
    # otherwise read it a second time.
    ftype0, contents0 = get_file_type(files[0])
    pdstype = ftype0.replace("reb", "")
    outname = assign_value_if_none(outname, "tot_" + ftype0 + HEN_FILE_EXTENSION)

    def check_and_distribute_files(files):
        for i, f in enumerate(files):
            if i == 0:
                contents = contents0
            else:
                ftype, contents = get_file_type(f)
                assert ftype == ftype0, "Files must all be of the same kind"
            contents.fftlen = contents.segment_size
            yield contents

    tot_contents = average_periodograms(check_and_distribute_files(files), total=len(files))
    log.info(f"Saving {pdstype} to {outname}")
    save_pds(tot_contents, outname)

    return tot_contents


@history.command("HENsumfspec")
def main(args=None):
    """Main function called by the `HENsumfspec` command line script."""
    import argparse

    from .base import _add_default_args, set_up_logging

    description = "Sum (C)PDSs contained in different files"
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of (C)PDS files", nargs="+")

    parser.add_argument(
        "-o",
        "--outname",
        type=str,
        default=None,
        help="Output file name for summed (C)PDS. Default:" + " tot_(c)pds" + HEN_FILE_EXTENSION,
    )

    _add_default_args(parser, ["loglevel", "debug"])

    args = parser.parse_args(args)
    set_up_logging(args)

    sum_fspec(args.files, args.outname)
