Rewriting, completion, and constructions
========================================

Reduction is deterministic once a monomial order is fixed: the largest
reducible subword is replaced, and the process repeats. Degree-lexicographic
order compares length first and then the alphabet. A weighted order is used
when a central generator should count twice, as in the contact extension of
the Weyl algebra.

:func:`~ncalg.diagnostics.diagnose_rewriting` classifies confluence and
termination as ``verified``, ``failed``, or ``unknown``. A bounded
admissibility check is reported as ``unknown``.

A rewriting rule replaces a word by a linear combination of words that are
smaller in a monomial order. An overlap is a word that contains two leading
words. The diamond lemma says that the system is confluent when every overlap
and inclusion reduces to the same polynomial. The irreducible words are then
a basis of the quotient.

Knuth–Bendix completion adds the unresolved differences as new rules.
:func:`~ncalg.rewrite.complete` returns a
:class:`~ncalg.rewrite.CompletionResult`. The built-in systems for the Weyl,
Heisenberg, Toeplitz, and Laurent algebras are already confluent. The
example :func:`~ncalg.algebras.diamond_failure` is not: completion forces
``x`` to zero.

.. literalinclude:: ../examples/rewriting.py
   :language: python
   :start-after: # docs:example completion
   :end-before: # docs:end completion

Homomorphisms, tensor products, and Ore extensions
--------------------------------------------------

:class:`~ncalg.morphisms.AlgebraHom` is specified on generators. It is well
defined when every source relation maps to zero in the target. The standard
map sends the Heisenberg generators ``(X, Y, Z)`` to ``(d, x, 1)`` in the
Weyl algebra.

.. literalinclude:: ../examples/rewriting.py
   :language: python
   :start-after: # docs:example homomorphism
   :end-before: # docs:end homomorphism

:func:`~ncalg.algebras.tensor_product` places two quotients side by side and
lets generators from different factors commute.
:func:`~ncalg.algebras.ore_extension` adjoins a generator ``t`` with
``t a = sigma(a) t + delta(a)``. The Weyl algebra is the Ore extension of
``k[x]`` by the ordinary derivative.

.. literalinclude:: ../examples/rewriting.py
   :language: python
   :start-after: # docs:example tensor-ore
   :end-before: # docs:end tensor-ore

Reduction traces
----------------

:func:`~ncalg.trace.reduce_with_trace` records each replacement. The trace
replays to the same normal form.

.. literalinclude:: ../examples/rewriting.py
   :language: python
   :start-after: # docs:example trace
   :end-before: # docs:end trace

See :doc:`../api/rewrite`, :doc:`../api/morphisms`, and :doc:`../api/algebras`.
