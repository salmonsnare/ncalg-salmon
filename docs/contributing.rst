Contributing
============

Tests live in ``tests/`` and run with pytest. Warnings are treated as errors:

.. code-block:: bash

   pytest -W error

Documentation examples live in ``docs/examples``. Each script is executed by
``docs/check_examples.py``, and the Sphinx pages include the marked regions
with ``literalinclude``. A published snippet that no longer matches the
library fails that check.

.. code-block:: bash

   python docs/check_examples.py
   python -m sphinx -W --keep-going -b html docs docs/_build/html

Docstrings use the NumPy style and are written in English. Add a guide
section when a new public operation needs a worked example, and add the
symbol to the corresponding API page.

Public functions use inline type annotations. The package ships a
``py.typed`` marker. A typed sample can be checked with mypy when that
optional tool is installed.

Property tests live in ``tests/test_properties.py``. They use Hypothesis
with seed ``20261226``. Replay that file with:

.. code-block:: bash

   pytest tests/test_properties.py

Run the benchmark suite with:

.. code-block:: bash

   python benchmarks/run.py

The suite checks mathematical results. Timings are printed and are not
used as pass or fail conditions. ``python benchmarks/run.py`` also writes
``benchmarks/results.json`` with environment versions, degree, and peak
memory. The family ``[d^n, x^n]`` in the free algebra is the documented
blow-up example.

Check that every exported name is covered by an API page with:

.. code-block:: bash

   python docs/check_api_inventory.py
