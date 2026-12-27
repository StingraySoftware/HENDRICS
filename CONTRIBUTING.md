Contributions from everyone, experienced and inexperienced, are welcome!
If you don't know where to start, look at the open [Issues](https://github.com/StingraySoftware/HENDRICS/issues)
and/or get involved in our [Slack channel ](https://join.slack.com/t/stingraysoftware/shared_invite/zt-49kv4kba-mD1Y~s~rlrOOmvqM7mZugQ).

Please follow the [Astropy contribution guidelines](https://docs.astropy.org/en/latest/development/quickstart.html),
and the [Astropy coding guidelines](https://docs.astropy.org/en/stable/development/codeguide.html#coding-style-conventions).
This code is written in Python 3.12+
Tests run at each commit during Pull Requests, so it is easy to single out points in the code that break this compatibility.

## Changelog entries

Every pull request should come with a short changelog fragment: a file in
`docs/changes/` named after the pull request number, e.g. `123.bugfix.rst`.
The fragments are collected into `CHANGELOG.rst` at release time by
[towncrier](https://towncrier.readthedocs.io/), so nothing needs to be edited
in `CHANGELOG.rst` by hand.

See [`docs/changes/README.rst`](https://github.com/StingraySoftware/HENDRICS/blob/main/docs/changes/README.rst) for the available
entry types, naming rules and writing guidelines.

## Documentation

The documentation is in `docs/`. To build it:

```
pip install -e ".[docs,test]"
cd docs
pytest test_docs.py  # Do the commands and the options in the pages exist?
sphinx-build -W -T -b html . _build/html
```

Then, open `docs/_build/html/index.html` in a browser.

Many tutorials are notebooks written in Markdown (`docs/tutorials/*.md`). You can edit them as
normal text, or open them in Jupyter with the `jupytext` extension. Their results are not saved
in the repository: Sphinx runs the notebooks when it builds the documentation, and stops if a
command fails. So the tutorials are also a test of HENDRICS. To write a new one:

- copy the first lines, until the second `---`, from another tutorial;
- use the observation simulated by `docs/tutorials/simulate_observation.py`, so that readers can
  repeat everything, and we know the right answers;
- put the commands in `{code-cell}` blocks, with `!` in front;
- at the end of a section, compare the results with the true values, in a cell with the tag
  `remove-cell`. The page does not show it, but the build stops if the result is wrong;
- keep it fast: all the tutorials together should run in a few minutes.

Sphinx only runs a notebook again if its code changed. After changing HENDRICS or the simulation,
delete `docs/_build` to run them all.

## Making a release

Releases reach PyPI (the Python Package Index, where `pip` finds packages)
automatically. Only maintainers can make one:

1. Check that the tests pass on `main`.
2. On GitHub, create a [new release](https://github.com/StingraySoftware/HENDRICS/releases/new)
   with a new tag, `v` followed by the version number, e.g. `v9.0`. Describe the
   main changes, starting from the ones that can break existing scripts. For a
   trial version, use a tag like `v9.0rc1` and tick "Set as a pre-release".
3. The `release.yml` workflow compiles the changelog and builds the package.
   It then waits: open its run in the
   [Actions page](https://github.com/StingraySoftware/HENDRICS/actions/workflows/release.yml)
   and approve the upload.
4. Merge the pull request with the compiled changelog that the workflow opens.
   GitHub does not start the tests on it, because a workflow created it.

If something fails before the upload, nothing is published. A version that is on
PyPI can never be replaced: to correct it, release a new one. Do not upload
packages by hand.

This needs three settings, which are already in place: HENDRICS on PyPI trusts
the workflow `release.yml` in the environment `pypi`; that environment exists on
GitHub and requires the approval of a maintainer; and GitHub Actions is allowed
to create pull requests.
