"""Command line entry points for the commands that write output files.

The main functions of these commands return the names of the files they write, so
that the Python code that calls them can use the names. The commands installed by
``pip`` run ``sys.exit(function())``, though, and ``sys.exit`` treats any value that is
not ``None`` as an error: the names were printed and the exit code was 1.

The functions here call the main function, print the file names, and return nothing,
so that the exit code is 0 when the command succeeds.
"""


def _print_output_files(output_files):
    """Print the names of the output files, one per line."""
    if not output_files:
        return
    if isinstance(output_files, str):
        # Some main functions only write one file, and return its name
        output_files = [output_files]
    print("Output files:")
    for filename in output_files:
        print(filename)


def _make_script(module_name, function_name):
    """Create a command line entry point that calls ``module_name.function_name``.

    The module is imported when the command runs, not when this file is
    imported, so that starting HENDRICS stays fast.
    """

    def script():
        from importlib import import_module

        main = getattr(import_module(module_name), function_name)
        _print_output_files(main())

    script.__doc__ = f"Command line entry point for ``{module_name}.{function_name}``."
    return script


accelsearch = _make_script("hendrics.efsearch", "main_accelsearch")
efsearch = _make_script("hendrics.efsearch", "main_efsearch")
excvar = _make_script("hendrics.exvar", "main")
joinevents = _make_script("hendrics.read_events", "main_join")
lags = _make_script("hendrics.timelags", "main")
powercolors = _make_script("hendrics.power_colors", "main")
scramble = _make_script("hendrics.fake", "main_scramble")
splitevents = _make_script("hendrics.read_events", "main_splitevents")
varenergy = _make_script("hendrics.varenergy", "main")
zsearch = _make_script("hendrics.efsearch", "main_zsearch")
