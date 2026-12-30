# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Remember which commands created a file.

The history of a file is a text with one line per step, from the oldest to the newest::

    2026-12-28 10:00:00 UTC | HENDRICS 9.0 | Stingray 3.0 | HENreadevents 002A.evt

It is saved with the data, under the name ``hen_history``. In the file, long lines continue
in the next one, that starts with ``+``. There are two things to know:

+ the command that is running. The decorator :func:`command`, on the main function of
  each command, registers it at the start and forgets it at the end;
+ the files that were read to make the new one. The functions that load files call
  :func:`note_input`. The decorator :func:`one_product` and the function
  :func:`one_at_a_time` keep apart the inputs of different output files.

People share their files: names of folders are never saved.
"""

import contextlib
import functools
import os
import re
import shlex
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from astropy import log

HISTORY_KEY = "hen_history"
# In HDF5 files, each line of the metadata takes as much space as the longest one: with
# hundreds of lines, a long command would make the file much larger
MAX_LINE_LENGTH = 76
CONTINUATION = "+ "

FROM_PYTHON = "(called from Python, not with a command)"

# The line about the command that is running, or None if there is no command
_command_line = ContextVar("hendrics_command_line", default=None)
# The histories of the files read until now, or None if nobody needs them
_inputs = ContextVar("hendrics_inputs", default=None)


def _is_expression(text):
    """Tell a formula, such as ``(counts/2 > 3)``, from the name of a file."""
    if re.match(r"~|/|\.\.?/|\\|[A-Za-z]:", text):
        return False
    # ``pathlib`` raises an error if the text is too long to be the name of a file
    if os.path.exists(text) or os.path.isdir(os.path.dirname(text)):  # noqa: PTH112
        return False
    return re.search(r"[<>()&|*]|==|!=", text) is not None


def remove_folders(argument):
    """Remove the names of the folders from an argument of a command.

    Examples
    --------
    >>> remove_folders("/home/me/data/002A.evt")
    '002A.evt'
    >>> remove_folders("--output=data/new.h5")
    '--output=new.h5'
    >>> remove_folders("-odata/new.h5")
    '-onew.h5'
    >>> remove_folders("C:\\\\Users\\\\me\\\\002A.evt")
    '002A.evt'
    >>> remove_folders("/home/me/")
    'FOLDER'
    >>> remove_folders("counts/2 > 3")
    'counts/2 > 3'
    """
    argument = " ".join(str(argument).splitlines())
    if "/" not in argument and "\\" not in argument:
        return argument

    option = re.match(r"(--[\w-]+=|-[A-Za-z]=?)(.*)", argument)
    if option:
        return option[1] + remove_folders(option[2])

    home = Path.home()
    if _is_expression(argument):
        return argument.replace(str(home), "~")

    name = re.split(r"[/\\]", argument)[-1]
    # The name of a folder can be the name of the user, as in /home/me
    if name in ("", home.name) or os.path.isdir(argument):  # noqa: PTH112
        return "FOLDER"
    return name


def _new_line(command):
    """Write the line of the history about a command that starts now."""
    import stingray

    from . import __version__

    date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    versions = f"HENDRICS {__version__ or 'unknown'} | Stingray {stingray.__version__}"
    return f"{date} | {versions} | {command}"


@contextlib.contextmanager
def one_product():
    """Forget the files read before, because a new output file starts here.

    To be used as a decorator, ``@one_product()``, on the functions that
    read some files and write what they calculate from them. At the end,
    the function that called this one remembers all the files.
    """
    outer = _inputs.get()
    inner = []
    token = _inputs.set(inner)
    try:
        yield
    finally:
        _inputs.reset(token)
        if outer is not None:
            outer.extend(inner)


def one_at_a_time(files):
    """Loop over files that have nothing to do with each other.

    At each step, forget the files that were read in the previous steps.
    """
    inputs = _inputs.get()
    n_before = len(inputs or [])
    for file in files:
        if inputs is not None:
            del inputs[n_before:]
        yield file


def command(name):
    """Register a command in the history of the files that it saves.

    To be used as a decorator on the main function of the command, which accepts the list
    of arguments, or None to use the ones of the command line.

    Parameters
    ----------
    name : str
        The name of the command, e.g. ``HENfspec``
    """

    def decorator(main):
        @functools.wraps(main)
        def wrapper(args=None):
            if _command_line.get() is not None:
                # Called by another command, which is the one that the user wrote
                return main(args)
            arguments = sys.argv[1:] if args is None else args
            text = shlex.join([name] + [remove_folders(arg) for arg in arguments])
            token = _command_line.set(_new_line(text))
            try:
                with one_product():
                    return main(args)
            finally:
                _command_line.reset(token)

        return wrapper

    return decorator


def _set_up_worker(line, log_level):
    """Register the command, and set up the messages, in a new process."""
    from .base import print_log_to_stderr, set_log_level, show_warnings_as_log_messages

    _command_line.set(line)
    set_log_level(log_level)
    show_warnings_as_log_messages()
    print_log_to_stderr()


def for_workers():
    """Get the arguments of ``multiprocessing.Pool`` that tell the workers what they need.

    This is the command that is running, and which messages to print.

    The new processes do not know what is happening in the one that started
    them.
    """
    return {"initializer": _set_up_worker, "initargs": (_command_line.get(), log.level)}


def get_history(obj):
    """Get the history of an object, or of a dictionary, as a list of lines."""
    obj = getattr(obj, "meta", obj)
    text = obj.get(HISTORY_KEY) if isinstance(obj, dict) else getattr(obj, HISTORY_KEY, None)
    text = str(text or "").replace("\n" + CONTINUATION, " ")
    # Stingray joins the texts of two objects with a comma
    lines = [line.lstrip(",") for line in text.splitlines()]
    return [line for line in lines if line]


def note_input(obj):
    """Register the history of something that was just loaded from a file."""
    inputs = _inputs.get()
    if inputs is not None:
        inputs.append(get_history(obj))
    return obj


def merge_histories(histories):
    """Merge the lines of many histories: no repetitions, and sorted by date."""
    lines = dict.fromkeys(line for history in histories for line in history)
    # The date is at the start of the line. Lines with the same date keep their order
    return sorted(lines, key=lambda line: line.split(" | ")[0])


def to_text(lines):
    """Transform a list of lines into the text that is saved.

    Examples
    --------
    >>> lines = ["date | versions | HENfspec " + "a_long_file_name.h5  " * 10, "date | HENrebin"]
    >>> text = to_text(lines)
    >>> max(len(line) for line in text.splitlines()) <= MAX_LINE_LENGTH
    True
    >>> get_history({HISTORY_KEY: text}) == lines
    True
    """
    text = ""
    for line in lines:
        short_line, *words = line.split(" ")
        for word in words:
            if len(short_line) + 1 + len(word) > MAX_LINE_LENGTH:
                text += short_line + "\n"
                short_line = CONTINUATION + word
            else:
                short_line += " " + word
        text += short_line + "\n"
    return text


def updated_history(obj):
    """Get the text to save with an object: the history of its inputs, and a new line."""
    lines = merge_histories([*(_inputs.get() or []), get_history(obj)])
    new_line = _command_line.get() or _new_line(FROM_PYTHON)
    return to_text([line for line in lines if line != new_line] + [new_line])


def format_history(obj):
    """Write the history in a way that is easy to read."""
    lines = get_history(obj)
    if not lines:
        return "History: not available (the file was made by an older version)"
    text = ["History:"]
    for i, line in enumerate(lines, start=1):
        *info, what = line.split(" | ", maxsplit=3)
        text += [f"{i:3d}. {', '.join(info)}", f"     {what}"]
    return "\n".join(text)
