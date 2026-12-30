# Instructions for AI coding agents

This file is for AI agents (Claude Code, Codex, Copilot, Cursor, ...) working on
HENDRICS. It is adapted from the one in Stingray. The human-readable version of
these rules is [Stingray's AI policy](https://docs.stingray.science/en/latest/ai_policy.html),
which HENDRICS follows too. Follow both, and `CONTRIBUTING.md`. Where they
differ, this file describes what HENDRICS does.

You are assisting a human contributor. They submit the work and they answer for
it. Your job is to make it easy for them to understand, check and defend every
line.

## Before writing code

- Check that the human needs HENDRICS for their research, or is solving an issue
  labelled `accepted`. Bulk contributions (many pull requests across unrelated projects)
  get low priority and may be closed without a review: see "How we prioritize
  contributions" in `CONTRIBUTING.md`, and tell the human.
- Agree on a plan with the human first. Say which files change, which tests you
  will add, and what the changelog entry will say. If you need to deviate from
  the agreed plan, stop and discuss it.
- Most of the calculations are done by Stingray. If the problem is there, tell
  the human that it should be solved in Stingray, instead of working around it
  in HENDRICS.
- Keep changes small. One pull request does one thing. Do not refactor, rename
  or reformat code that the task does not need.
- If you think a different algorithm is faster or more accurate than the
  existing one, prove it with a benchmark or a numerical comparison before
  changing it, and show the numbers to the human.

## Tests first

- Use test-driven development. For a bug fix, first write a test that
  reproduces the bug, run it, and confirm it **fails on `main`**. Then fix the
  code and confirm it passes.
- For a new feature, write the tests that describe the expected behaviour
  together with, or before, the code.
- Every new test has a one- or two-sentence docstring saying what it checks.
- Keep tests few and fast; CI time matters. Prefer one test that checks a
  property well over many near-duplicates. Use small arrays and short light
  curves. Use `pytest.mark.parametrize` instead of copy-pasted tests.
- Tests live in `hendrics/tests/`, in the file for the module under test.
- Run the tests that cover your change, e.g.
  `pytest hendrics/tests/test_efsearch.py`. In some files, the tests use the
  output of the tests before them: run the whole file, not single tests.
- New tests write their output in pytest's `tmp_path`, not in
  `hendrics/tests/data`.

## No monkeypatching or mocking, unless unavoidable

- Do not use `monkeypatch`, `unittest.mock` or similar to replace HENDRICS's
  own functions or to force a code path. Build real inputs that reach that code
  path instead.
- Changing the working directory or an environment variable during a test
  (`monkeypatch.chdir`, `monkeypatch.setenv`) is fine.
- The other usual acceptable case is an **optional dependency** (netCDF4, PINT,
  CuPy, ...): test both the installed and not-installed branch, preferably
  with `pytest.importorskip` or by checking the `HAS_<PACKAGE>` flag. If you
  think a mock is needed for anything else, explain why to the human first.

## Code style

- Formatting and linting are done by ruff through pre-commit (line length 100).
  Before every commit run:

  ```bash
  pre-commit run --all-files
  ```

  (or `tox -e codestyle`, which is what CI runs). New files must be
  `git add`-ed first, or pre-commit skips them.
- Follow the style of the surrounding code. Do not make purely stylistic
  changes to lines you are not otherwise touching.
- Every public function, class and method has a numpydoc docstring
  (`Parameters`, `Returns`, and a short runnable example when possible).
- Do not add new required dependencies. Optional dependencies must not be
  needed to import HENDRICS or to run commands that do not use them.
- Use `warnings.warn` for warnings, specific exception classes
  (`ValueError`, `TypeError`, ...) for errors, and `from astropy import log`
  for messages about the progress of the work. Use `print` only for the results
  that a command shows to the user.

## Documentation

- Update the documentation (`docs/`, docstrings, the help of the command-line
  options) when behaviour changes. Use words that a first-year Physics student
  can understand.
- The commands and options in the pages are tested: after changing them, run
  `pytest test_docs.py` in `docs/`.
- The tutorials in `docs/tutorials/` run when the documentation is built, and
  the build stops if they fail. Keep them fast. See "Documentation" in
  `CONTRIBUTING.md`.

## Changelog entry (towncrier)

- Each pull request adds a file `docs/changes/<PR number>.<type>.rst`, where
  type is one of `breaking`, `feature`, `bugfix`, `doc`, `deprecation`,
  `removal`, `trivial` (see `docs/changes/README.rst`). If the PR number is not
  known yet, ask the human, or rename the file once the pull request exists.
- Write **one sentence**, aimed at users, not developers: what changed for
  them. Use double backticks for code. Example:

  ```rst
  ``HENjoinevents`` stops with an error if the files are from different instruments.
  ```

- Only a pull request with heavy work touching several features may have a
  longer entry (a short list). Do not describe the implementation.

## Commits and pull requests

- One logical change per commit, with a **one-line** commit message
  describing what the commit does.
- If a commit only changes the documentation, put `[docs only]` in its message:
  CI then skips the tests of the code.
- **Never** add `Co-Authored-By:`, `Generated with ...` or similar AI
  attribution lines to commit messages, pull request descriptions or code
  comments. The human contributor is the author and takes full responsibility.
  How AI was used goes in the pull request description (see below), not in the
  git history.
- Do not push, open pull requests, or post comments on GitHub unless the human
  explicitly asks you to in that session.
- When drafting a pull request description, keep it short and factual, and
  include one line saying which AI tool was used and for what (e.g. "Tests and
  first draft of the fix written with Claude Code; reviewed and edited by me").
- Do not commit scratch files, notes, plots or handoff documents.

## When you finish

Tell the human, in plain words: what changed, which tests you added and that
they fail on `main` (for bug fixes), what you could not check, and the
commands to reproduce your checks. They must be able to explain the change to a
reviewer without you.
