Quickstart
==========

The first Weyl algebra is the quotient of the free algebra on ``x`` and ``d``
by ``[d, x] = 1``. Normal order puts every ``x`` to the left of every ``d``.

.. literalinclude:: examples/quickstart.py
   :language: python
   :start-after: # docs:example weyl
   :end-before: # docs:end weyl

``format_poly`` prints the unit as ``1``. The reduced form of ``dx`` is
``1 + xd``.

The Heisenberg algebra uses the same pattern, with ``[X, Y] = Z`` and ``Z``
central.

.. literalinclude:: examples/quickstart.py
   :language: python
   :start-after: # docs:example heisenberg
   :end-before: # docs:end heisenberg

The :doc:`user guide <guide/index>` covers symbolic coefficients, completion,
star products, and quantum channels.
