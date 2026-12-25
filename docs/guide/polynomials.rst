Polynomials, coefficients, and I/O
==================================

The free algebra on an alphabet is the vector space of finite linear
combinations of words, with concatenation as the product. Two words that
differ only by order are different basis elements. A commutative polynomial
ring is the quotient that identifies those orders; the library keeps the
orders distinct until a rewriting system is imposed.

A noncommutative polynomial is a map from words to coefficients,

.. math::

   p = \sum_w c_w\, w.

The product concatenates words. Coefficients may be
:class:`fractions.Fraction` values or SymPy expressions. A coefficient is
zero when ``sympy.cancel(sympy.expand(c)) == 0``, so rational functions of a
parameter cancel before a term is dropped.

Parsing, LaTeX, SymPy, and JSON
-------------------------------

:func:`~ncalg.io.parse_poly` accepts sums, products, parentheses, and
nonnegative powers. :func:`~ncalg.io.latex_poly` writes the same polynomial
for a paper. :func:`~ncalg.io.to_sympy` uses noncommutative symbols, and
:func:`~ncalg.io.to_json` stores coefficients as strings so a round trip
recovers the polynomial.

.. literalinclude:: ../examples/polynomials.py
   :language: python
   :start-after: # docs:example parse-and-latex
   :end-before: # docs:end parse-and-latex

.. literalinclude:: ../examples/polynomials.py
   :language: python
   :start-after: # docs:example sympy-json
   :end-before: # docs:end sympy-json

Substitution, reversal, and the formal adjoint
----------------------------------------------

:func:`~ncalg.poly.substitute` replaces each generator by a polynomial.
:func:`~ncalg.poly.reverse` reverses every word and is an anti-automorphism
of the free algebra. On the Weyl algebra the formal adjoint sends ``x`` to
``x`` and ``d`` to ``-d``, up to the chosen convention in
:func:`~ncalg.representations.formal_adjoint`. The opposite algebra is
obtained by reversing the rewriting rules; see
:func:`~ncalg.rewrite.opposite`.

.. literalinclude:: ../examples/polynomials.py
   :language: python
   :start-after: # docs:example substitute-reverse
   :end-before: # docs:end substitute-reverse

Multi-character names
---------------------

:class:`~ncalg.alphabet.Alphabet` accepts identifiers such as ``x1`` and
``d1``. The rewriting core interns those names to single characters, and
:func:`~ncalg.poly.format_poly` prints the display names.

.. literalinclude:: ../examples/polynomials.py
   :language: python
   :start-after: # docs:example multi-character
   :end-before: # docs:end multi-character

See :doc:`../api/poly` and :doc:`../api/io`.
