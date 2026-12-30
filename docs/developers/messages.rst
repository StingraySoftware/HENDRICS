Messages of the commands
========================

HENDRICS commands print three kinds of messages. Choose the function from what the message is for:

+ **Results**, that the user asked for: ``print``. They go to the standard output, so that users
  can save them in a file with ``HENzsearch ... > results.txt``.
+ **Progress**, such as "Loading file...": ``log.info``, or ``log.debug`` for the details that are
  only useful to find a bug. The user does not see them, unless they use ``--loglevel INFO`` or
  ``--debug``.
+ **Possible problems** that do not stop the analysis: ``warnings.warn``. People who use HENDRICS
  from Python can hide them, or turn them into errors, with the ``warnings`` module of Python.

Two more cases:

+ if a command cannot process one file and continues with the others, use ``log.error`` with the
  name of the file and the reason, and finish with an exit code different from 0;
+ if you catch an error of any kind (``except Exception``), never hide it: tell the user, and add
  ``log.debug(traceback.format_exc())``, which shows the line of code that failed.

``log`` is the logger of Astropy (``from astropy import log``).

New commands
------------

Add the options with ``_add_default_args(parser, ["loglevel", "debug"])``, and call
``set_up_logging(args)`` after reading the arguments. Both are in ``hendrics.base``. This function:

+ sets the log level of HENDRICS and Stingray;
+ prints each warning in a single line, only if the log level allows it;
+ prints all log messages to the standard error, apart from the results.

New processes do not know about these settings. If the command uses ``multiprocessing.Pool``,
create it with ``Pool(n, **history.for_workers())``.
