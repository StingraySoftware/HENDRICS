"""Get the help text of the scripts from the source code.

Used by ``conf.py``, to write the command line reference, and by ``test_docs.py``.
"""

import contextlib
import io
import os
import sys
import tomllib
from importlib import import_module
from pathlib import Path
from unittest import mock

DOCS = Path(__file__).parent


def get_scripts():
    """Get the names of the scripts, and the functions that they call."""
    with (DOCS.parent / "pyproject.toml").open("rb") as f:
        return dict(sorted(tomllib.load(f)["project"]["scripts"].items()))


def get_help(command):
    """Get the help text of a command line script.

    The function behind the script is called here, instead of the script, so that the
    text always comes from the version of HENDRICS that is being documented.
    """
    module_name, function_name = get_scripts()[command].split(":")
    main = getattr(import_module(module_name), function_name)
    output = io.StringIO()
    with (
        mock.patch.object(sys, "argv", [command, "--help"]),
        mock.patch.dict(os.environ, {"COLUMNS": "80"}),
        contextlib.redirect_stdout(output),
        contextlib.suppress(SystemExit),
    ):
        main()
    return output.getvalue()


def write_command_line_reference():
    """Write the page with the help of all the scripts."""
    text = ["Command line reference", "======================", ""]
    text += ["This is what each command prints with the ``--help`` option.", ""]
    for command in get_scripts():
        text += [f".. _{command}:", "", command, "-" * len(command), "", "::", ""]
        text += [f"    {line}".rstrip() for line in get_help(command).splitlines()]
        text += ["", ""]
    (DOCS / "scripts" / "cli.rst").write_text("\n".join(text), encoding="utf-8")
