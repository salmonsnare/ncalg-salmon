"""Algebra homomorphisms between quotient algebras.

A homomorphism is determined by the images of the source generators. It
descends to the quotient when every source relation maps to zero in the
target. Kernels on filtered pieces are rational linear algebra.
"""

from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly, _as_coeff, substitute, word
from ncalg.rewrite import solve_nullspace


def _image_poly(value):
    if isinstance(value, NCPoly):
        return value
    if isinstance(value, dict):
        return NCPoly(value)
    if isinstance(value, str):
        return word(value)
    raise TypeError(f"generator images must be polynomials or words; got {value!r}")


def _rational_or_raise(value, what):
    coeff = _as_coeff(value)
    if isinstance(coeff, Fraction):
        return coeff
    if isinstance(coeff, sp.Basic) and coeff.is_Rational:
        return Fraction(int(coeff.p), int(coeff.q))
    raise TypeError(
        f"{what} requires rational coefficients; "
        f"got symbolic value {value!r}. Specialize parameters first."
    )


class AlgebraHom:
    """Homomorphism of quotient algebras given on generators.

    Parameters
    ----------
    source : QuotientAlgebra
        Domain.
    target : QuotientAlgebra
        Codomain.
    images : dict of str to NCPoly or str
        Image of each source letter, as a polynomial in the target alphabet.
        Images need not be words.

    Examples
    --------
    >>> from ncalg import AlgebraHom, heisenberg, weyl_a1, word
    >>> phi = AlgebraHom(heisenberg(), weyl_a1(), {"X": word("d"), "Y": word("x"), "Z": word("")})
    >>> phi.is_well_defined()[0]
    True
    """

    def __init__(self, source, target, images):
        self.source = source
        self.target = target
        self.images = {}
        for letter in source.alphabet:
            if letter not in images:
                raise ValueError(f"missing image for source generator {letter!r}")
            self.images[letter] = _image_poly(images[letter])

    def apply_free(self, poly):
        """Apply the generator map in the free algebra, without reducing.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the source alphabet.

        Returns
        -------
        NCPoly
        """
        return substitute(poly, self.images)

    def is_well_defined(self):
        """Check that every source relation maps to zero in the target.

        Returns
        -------
        ok : bool
            True when every rule ``lhs - rhs`` maps to zero.
        failures : list of tuple
            Each item is ``(lhs, rhs, image)`` for a relation whose image
            is nonzero after reduction in the target.
        """
        failures = []
        for lhs, rhs in self.source.rewriter.rules.items():
            relation = word(lhs) - NCPoly(rhs)
            image = self.target.reduce(self.apply_free(relation))
            if image:
                failures.append((lhs, NCPoly(rhs), image))
        return (not failures), failures

    def __call__(self, poly):
        """Apply the homomorphism and reduce in the target.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the source alphabet.

        Returns
        -------
        NCPoly
            Normal form of the image in the target.
        """
        reduced = self.source.reduce(poly)
        return self.target.reduce(self.apply_free(reduced))

    def compose(self, other):
        """Return ``self ∘ other``.

        Parameters
        ----------
        other : AlgebraHom
            Map applied first. Its target must be this map's source.

        Returns
        -------
        AlgebraHom
        """
        if other.target.alphabet != self.source.alphabet:
            raise ValueError("compose requires other.target to match self.source")
        images = {}
        for letter in other.source.alphabet:
            images[letter] = self.apply_free(other.images[letter])
        return AlgebraHom(other.source, self.target, images)

    def kernel_basis(self, maxlen):
        """Basis of the kernel on normal polynomials of length at most ``maxlen``.

        The linear algebra is rational. Symbolic coefficients raise
        ``TypeError``.

        Parameters
        ----------
        maxlen : int
            Maximum word length of the unknown source polynomial.

        Returns
        -------
        words : list of str
            Source normal words of length at most ``maxlen``.
        vectors : list of list of Fraction
            Nullspace basis. A vector ``(c_w)`` is the element ``sum c_w w``.
        """
        words = self.source.normal_words(maxlen)
        columns = []
        for text in words:
            image = self(word(text))
            columns.append(image)
        output_words = sorted({key for poly in columns for key in poly})
        rows = []
        for key in output_words:
            rows.append(
                [_rational_or_raise(col.get(key, 0), "kernel_basis") for col in columns]
            )
        if not rows:
            rows = [[0] * len(words)]
        try:
            return words, solve_nullspace(rows, len(words))
        except TypeError as exc:
            raise TypeError(
                "kernel_basis requires rational coefficients in the images; "
                "specialize symbolic parameters first"
            ) from exc

    def image_rank(self, maxlen):
        """Rank of the images of source normal words of length at most ``maxlen``.

        Parameters
        ----------
        maxlen : int
            Maximum source word length.

        Returns
        -------
        int
        """
        words = self.source.normal_words(maxlen)
        images = [self(word(text)) for text in words]
        output_words = sorted({key for poly in images for key in poly})
        if not words:
            return 0
        if not output_words:
            return 0
        rows = []
        for poly in images:
            rows.append(
                [_rational_or_raise(poly.get(key, 0), "image_rank") for key in output_words]
            )
        return int(sp.Matrix(rows).rank())


def identity(algebra):
    """Identity homomorphism of a quotient algebra.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Domain and codomain.

    Returns
    -------
    AlgebraHom
    """
    images = {letter: word(letter) for letter in algebra.alphabet}
    return AlgebraHom(algebra, algebra, images)
