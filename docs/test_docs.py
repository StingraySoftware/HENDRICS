"""Check that the documentation agrees with the scripts."""

import re
from importlib import import_module

import pytest
from cli_help import DOCS, get_help, get_scripts

SCRIPTS = get_scripts()
# The page on version 9.0 says that these do not exist anymore
REMOVED = ["HENdumpdyn", "HENfspec --nproc"]
PAGES = [
    DOCS.parent / "README.rst",
    *(
        page
        for pattern in ("*.rst", "*.md")
        for page in sorted(DOCS.rglob(pattern))
        # The changelog describes old versions, the reference is made from the scripts
        if page.relative_to(DOCS).parts[0] not in ("_build", "changes", "scripts")
    ),
]


def find_commands(text):
    """Find the commands, in code blocks or in the text, and the options they use."""
    # Commands on more than one line
    text = re.sub(r"\\\n\s*", " ", text)
    for command, arguments in re.findall(r"(?:\$ |!|`)(HEN(?!DRICS)\w+)([^`\n]*)", text):
        yield command, re.findall(r"(?<!\S)--?[A-Za-z][\w-]*", arguments)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_commands_and_options_exist(page):
    """The commands in the documentation exist, and have the options we say."""
    wrong = []
    for command, options in find_commands(page.read_text(encoding="utf-8")):
        if command not in SCRIPTS:
            wrong.append(command)
        elif options:
            known = re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", get_help(command))
            wrong += [f"{command} {option}" for option in options if option not in known]
    assert [name for name in wrong if name not in REMOVED] == []


@pytest.mark.parametrize("command", SCRIPTS)
def test_script_points_to_a_function(command):
    """Every command in pyproject.toml points to a function that exists."""
    module_name, function_name = SCRIPTS[command].split(":")
    assert callable(getattr(import_module(module_name), function_name))


def test_all_commands_are_in_the_table():
    """The table of the commands has all of them, once."""
    table = re.findall(r"\* - :ref:`(HEN\w+)`", (DOCS / "commands.rst").read_text(encoding="utf-8"))
    assert sorted(table) == sorted(SCRIPTS)


def test_all_commands_are_in_the_reference():
    """The reference was updated after adding or removing a script."""
    reference = (DOCS / "scripts" / "cli.rst").read_text(encoding="utf-8")
    assert re.findall(r"^\.\. _(HEN\w+):", reference, flags=re.MULTILINE) == list(SCRIPTS)


def test_wrong_options_are_found():
    """The search above also works for commands on more than one line."""
    text = (
        "::\n\n    $ HENplot a.h5 \\\n        --bad -b 3\n\nUse ``HENfold -n 32``.\n\n!HENfold -f 1"
    )
    assert list(find_commands(text)) == [
        ("HENplot", ["--bad", "-b"]),
        ("HENfold", ["-n"]),
        ("HENfold", ["-f"]),
    ]
