Installation
============

ncalg-salmon requires Python 3.10 or newer. From a checkout:

.. code-block:: bash

   pip install -e .
   pip install -e ".[test]"
   pip install -e ".[docs]"

The runtime dependencies are SymPy and NumPy. The ``test`` extra installs
pytest. The ``docs`` extra installs Sphinx and the Furo theme.

After installation, the command-line interface is available as ``ncalg``
or ``python -m ncalg``. For example:

.. code-block:: bash

   python -m ncalg reduce --algebra weyl --expr "d*x"
   python -m ncalg confluence --algebra heisenberg
   python -m ncalg latex --expr "1/3"

Build the HTML documentation with:

.. code-block:: bash

   bash docs/build.sh

The script runs every documentation example and then builds the pages with
warnings treated as errors.
