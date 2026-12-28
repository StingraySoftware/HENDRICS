"""Test the data file written by ``HENplot -o``."""

import numpy as np
import pytest
from stingray import Powerspectrum

from hendrics import io, plot
from hendrics.io import HEN_FILE_EXTENSION


@pytest.fixture
def spectra(tmp_path):
    """Two files with power spectra, of 20 and 30 bins."""
    files = []
    for n in [20, 30]:
        pds = Powerspectrum()
        pds.freq = np.arange(1, n + 1) / 10
        pds.power = np.full(n, 2.0) + pds.freq
        pds.power_err = np.full(n, 0.1)
        pds.df, pds.m, pds.norm = 0.1, 400, "leahy"
        files.append(str(tmp_path / f"s{n}_pds{HEN_FILE_EXTENSION}"))
        io.save_pds(pds, files[-1])
    return files


def _plot(files, outfile):
    figname = str(outfile) + ".png"
    plot.main([*files, "--noplot", "--figname", figname, "-o", str(outfile)])
    return outfile.read_text()


def test_output_file_is_replaced(spectra, tmp_path):
    """A new run of HENplot replaces the data file, with its header, instead of adding to it."""
    first = _plot(spectra[:1], tmp_path / "first.qdp")
    _plot(spectra[1:], tmp_path / "second.qdp")

    assert first.startswith("READ SERR")
    assert _plot(spectra[:1], tmp_path / "second.qdp") == first


def test_output_file_has_the_data_of_all_input_files(spectra, tmp_path):
    """With more than one input file, a single run writes all the data in the same file."""
    single = [_plot([f], tmp_path / "single.qdp") for f in spectra]
    both = _plot(spectra, tmp_path / "both.qdp")

    n_lines = [len([line for line in s.splitlines() if "READ" not in line]) for s in single]
    assert len([line for line in both.splitlines() if "READ" not in line]) == sum(n_lines)


def test_output_file_cannot_be_an_input_file(spectra, capsys):
    """HENplot refuses to write over the file that it has to plot."""
    before = io.load_pds(spectra[0]).power
    with pytest.raises(SystemExit):
        plot.main([*spectra, "--noplot", "-o", spectra[0]])
    assert "is also an input file" in capsys.readouterr().err
    assert np.array_equal(io.load_pds(spectra[0]).power, before)
