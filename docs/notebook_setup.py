"""Prepare the execution of the tutorials when the documentation is built.

The tutorials are notebooks in Markdown format. Sphinx runs them each time, and the
documentation is not built if a command fails. In this way, they are also a test.

This file is used in two ways: ``conf.py`` calls :func:`prepare_notebooks`, and each notebook
runs this same file when it starts (see the end of the file).
"""

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def prepare_notebooks():
    """Tell the notebooks where to find the commands, and what to do when they start."""
    from cli_help import DOCS, get_scripts

    folder = Path(tempfile.mkdtemp(prefix="hendrics_docs_"))

    # The commands are created from the source code, so that the tutorials never use a
    # different version of HENDRICS that is installed in the same computer.
    commands = folder / "bin"
    commands.mkdir()
    for command, function in get_scripts().items():
        module, name = function.split(":")
        script = commands / command
        script.write_text(
            f"#!{sys.executable}\n"
            f"import sys\nsys.path.insert(0, {str(DOCS.parent)!r})\n"
            f"from {module} import {name}\n"
            # Without this line, multiprocessing would run the command again in each process
            f"if __name__ == '__main__':\n    {name}()\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)

    # IPython runs the files in this folder when a notebook starts
    startup = folder / "profile_default" / "startup"
    startup.mkdir(parents=True)
    shutil.copy(__file__, startup / "00-hendrics.py")

    os.environ["PATH"] = os.pathsep.join(
        [str(commands), str(Path(sys.executable).parent), os.environ["PATH"]]
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(DOCS.parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    os.environ["IPYTHONDIR"] = str(folder)
    os.environ["HENDRICS_TUTORIALS"] = str(DOCS / "tutorials")
    # The commands save the figures in files, without opening windows
    os.environ["MPLBACKEND"] = "agg"
    return folder


def run_command(command):
    """Run a line that starts with ``!``, and stop the notebook if it does not work.

    Normally, notebooks ignore the errors of these lines.
    """
    # The commands are those written in the tutorials
    result = subprocess.run(  # noqa: S602
        command, shell=True, capture_output=True, text=True, check=False
    )
    print(result.stdout, end="")
    if result.returncode != 0:
        raise RuntimeError(f"{command} failed:\n{result.stderr}")


def stop_if_display_fails(shell):
    """Stop the notebook if a result cannot be shown, e.g. a figure that does not exist.

    Normally, notebooks write the error in the page and continue. IPython only passes the
    error to ``showtraceback`` in this case. In the others, the notebook already stops.
    """
    original = shell.showtraceback

    def showtraceback(exc_tuple=None, *args, **kwargs):
        if exc_tuple is not None:
            raise exc_tuple[1]
        return original(exc_tuple, *args, **kwargs)

    shell.showtraceback = showtraceback


if "get_ipython" in globals():
    # We are in a notebook, in a temporary folder
    shutil.copy(Path(os.environ["HENDRICS_TUTORIALS"]) / "simulate_observation.py", ".")
    shell = get_ipython()  # noqa: F821
    shell.system = run_command
    stop_if_display_fails(shell)
    # Show the figures made in Python in the page (the commands save them in files instead)
    shell.run_line_magic("matplotlib", "inline")
