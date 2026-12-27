# Contributing to ncalg-salmon

Thank you for considering a contribution. This document explains the project
scope, how to set up a development environment, and how issues and pull
requests are handled.

Participation is also covered by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Vision and scope

ncalg-salmon is a Python library for noncommutative polynomials and the
quotients defined by rewriting rules. It covers the Weyl algebra, enveloping
algebras, q-deformed algebras, star products, and the matrix models used for
entropy, quantum channels, and Gaussian states.

In scope:

- Exact and truncated computations on free algebras and rewriting quotients
- Built-in algebras, morphisms, series, and related certificates
- Star products, symbol maps, and the matrix checks used by the library
- Tests, documentation examples, and API pages for public operations

Out of scope:

- A general-purpose computer algebra system
- Numerical PDE solvers or interactive notebook front ends
- Features that do not fit the rewriting and matrix-model interface above

A request that falls outside this scope may be declined. A fork is welcome
when a different direction is needed.

## Development setup

Requires Python 3.10 or newer. Runtime dependencies are SymPy and NumPy.

```bash
git clone https://github.com/salmonsnare/ncalg-salmon.git
cd ncalg-salmon
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test,docs]"
```

## Tests and documentation checks

Run the test suite with warnings treated as errors:

```bash
pytest -W error
```

Documentation examples live in `docs/examples/` and in the Python blocks of
`README.md`. Check them with:

```bash
python docs/check_examples.py
```

Build the Sphinx HTML documentation, including the example and API inventory
checks, with:

```bash
bash docs/build.sh
```

The same checks run in continuous integration on every pull request. A public
function should have a NumPy-style English docstring, an API page entry, and
tests. Add a guide section when a new public operation needs a worked example.
See [`docs/contributing.rst`](docs/contributing.rst) for the documentation
conventions.

## Issue reports

Search existing issues before opening a new one. Use the GitHub issue forms:

- [Bug report](https://github.com/salmonsnare/ncalg-salmon/issues/new?template=bug_report.yml)
- [Feature request](https://github.com/salmonsnare/ncalg-salmon/issues/new?template=feature_request.yml)

A useful bug report includes the package version, Python version, a minimal
reproduction, the result you observed, and the result you expected.

Do not open a public issue for a security vulnerability. Follow
[SECURITY.md](SECURITY.md).

Questions about using the library belong in [SUPPORT.md](SUPPORT.md).

## Pull requests

1. Open an issue first for a new feature or a change in public behaviour, so
   the scope can be confirmed before implementation.
2. Keep each pull request focused on one change.
3. Add or update tests for the behaviour you change.
4. Update documentation examples and API pages when the public interface
   changes.
5. Run `pytest -W error`, `python docs/check_examples.py`, and
   `bash docs/build.sh` before requesting review.
6. Fill in the pull request template, including the related issue and the
   test and documentation checklist.

Small documentation fixes may be submitted without a prior issue.

## Maintainer response expectations

This project is maintained by one person on a volunteer, part-time basis.
Please keep discussion on the public issue tracker.

You can expect an initial response to a new issue or pull request within
14 days. If there has been no reply after that, a single ping on the thread
is appropriate. Review, requested changes, or a decision to decline may take
longer when the change is large or when other work is queued.

A contribution is accepted only when it matches the project scope, includes
the required tests and documentation, and passes continuous integration.
Declining a change is a decision about project scope and capacity, not about
the person who submitted it.
