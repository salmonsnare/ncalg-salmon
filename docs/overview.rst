Overview
========

A polynomial in :class:`~ncalg.poly.NCPoly` is a finite linear combination of
words. Generators are single characters, and the empty word is the unit.
Multiplication concatenates words, so ``dx`` and ``xd`` are distinct until a
rewriting system identifies them.

A :class:`~ncalg.rewrite.Rewriter` stores rules that replace a leading word by
a polynomial of smaller words. When every overlap resolves, Bergman's diamond
lemma says that the irreducible words form a basis of the quotient. That is
the normal-order basis of the Weyl algebra and the PBW basis of an enveloping
algebra.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Piece
     - In ncalg-salmon
   * - Free polynomial
     - :class:`~ncalg.poly.NCPoly`
   * - Rewriting system
     - :class:`~ncalg.rewrite.Rewriter`
   * - Quotient algebra
     - :class:`~ncalg.rewrite.QuotientAlgebra`
   * - Homomorphism
     - :class:`~ncalg.morphisms.AlgebraHom`
   * - Star product
     - :func:`~ncalg.moyal.moyal`, :func:`~ncalg.moyal.normal_product`
   * - Quantum channel
     - :class:`~ncalg.statmech.KrausChannel`

The user guide follows the same order: polynomials, rewriting, built-in
algebras, series and cohomology, phase space, and representations.

References
----------

- G. M. Bergman, The diamond lemma for ring theory, Adv. Math. 29 (1978)
- J. E. Moyal, Quantum mechanics as a statistical theory, Proc. Camb. Phil. Soc. 45 (1949)
- A. Peres, Separability criterion for density matrices, Phys. Rev. Lett. 77 (1996)
