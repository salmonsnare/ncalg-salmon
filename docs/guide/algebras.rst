Built-in algebras and brackets
==============================

Each constructor returns a quotient whose rewriting system has already been
checked for confluence. Normal forms can therefore be compared directly:
two elements of the quotient are equal when their reductions agree. The
Toeplitz relation ``x y = 1`` is one-sided, so ``y x`` is an idempotent and
the algebra has zero divisors. The Laurent algebra imposes both ``x y = 1``
and ``y x = 1``.

The constructors in :mod:`ncalg.algebras` return confluent quotients.

- :func:`~ncalg.algebras.weyl_a1` is ``[d, x] = 1``.
- :func:`~ncalg.algebras.heisenberg` is ``[X, Y] = Z`` with ``Z`` central.
- :func:`~ncalg.algebras.toeplitz` is ``x y = 1``.
- :func:`~ncalg.algebras.contact_weyl` adjoins a central generator.
- :func:`~ncalg.algebras.enveloping_algebra` builds ``U(g)`` from structure
  constants and checks the Jacobi identity. :func:`~ncalg.algebras.sl2` and
  :func:`~ncalg.algebras.so3_enveloping` are the standard cases. The normal
  words are the PBW monomials in increasing generators.

q-deformed algebras
-------------------

The quantum plane satisfies ``y x = q x y``. The q-Weyl algebra satisfies
``d x = q x d + 1`` and specialises to the ordinary Weyl algebra at
``q = 1``. :func:`~ncalg.algebras.quantum_sl2` implements
``U_q(sl_2)`` with generators ``e``, ``f``, ``K``, and ``K^{-1}``.

.. literalinclude:: ../examples/algebras.py
   :language: python
   :start-after: # docs:example sl2-q
   :end-before: # docs:end sl2-q

Clifford, Grassmann, and brackets
---------------------------------

A Grassmann algebra has ``a^2 = 0`` and ``b a = -a b``. A Clifford algebra
with the standard form has ``a^2 = 1`` and the same anticommutation.
:func:`~ncalg.poly.supercommutator` is the graded commutator.

.. literalinclude:: ../examples/algebras.py
   :language: python
   :start-after: # docs:example clifford
   :end-before: # docs:end clifford

:func:`~ncalg.brackets.check_bracket_type` tests the Jacobi identity, the
Jordan identity, or the Leibniz rule on a finite list of samples. The
commutator of an associative algebra is a Lie bracket.

.. literalinclude:: ../examples/algebras.py
   :language: python
   :start-after: # docs:example brackets
   :end-before: # docs:end brackets

Further families
----------------

:func:`~ncalg.families.quantum_torus` adjoins inverses to the quantum plane.
:func:`~ncalg.families.down_up` presents the down-up algebras, with PBW words
``u^i (d u)^j d^k``. Path algebras, Temperley–Lieb algebras, Hecke algebras
of type A, and the Sklyanin algebra are constructed by
:func:`~ncalg.families.path_algebra`, :func:`~ncalg.families.temperley_lieb`,
:func:`~ncalg.families.hecke_a`, and :func:`~ncalg.families.sklyanin`.

.. literalinclude:: ../examples/algebras.py
   :language: python
   :start-after: # docs:example families
   :end-before: # docs:end families

Hochschild homology, quadratic duals, and the Hopf maps of ``U_q(sl_2)``,
the Sweedler algebra, and Taft algebras are documented in
:doc:`../api/homology`, :doc:`../api/koszul`, and :doc:`../api/hopf`.

See :doc:`../api/algebras`, :doc:`../api/families`, and :doc:`../api/brackets`.
