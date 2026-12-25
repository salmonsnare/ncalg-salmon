"""Quadratic duals and truncated Koszul Hilbert certificates."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import sympy as sp

from ncalg.poly import NCPoly, word
from ncalg.rewrite import QuotientAlgebra, Rewriter


def _relation_polynomials(algebra):
    relations = []
    for lhs, rhs in algebra.rewriter.rules.items():
        relations.append(word(lhs) - NCPoly(rhs))
    return relations


def is_quadratic(algebra) -> bool:
    """Return whether every relation is homogeneous of degree 2.

    A rule is quadratic when its left-hand side has length 2 and every word
    on the right-hand side has length 2. Constant terms are not quadratic.
    Non-quadratic algebras such as ``sl2`` and ``down_up`` return false.
    No homogenisation is applied. Clifford algebras have constant terms, so
    they return false; :func:`koszul_hilbert_certificate` uses the associated
    graded presentation, which drops those constants.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    bool
    """
    if not algebra.rewriter.rules:
        return True
    for lhs, rhs in algebra.rewriter.rules.items():
        if len(lhs) != 2:
            return False
        if any(len(text) != 2 for text in rhs):
            return False
        for coeff in rhs.values():
            if isinstance(coeff, sp.Basic) and not coeff.is_Rational:
                raise TypeError("quadratic checks require rational coefficients")
    return True


def _graded_quadratic(algebra):
    """Drop terms of degree below 2 when every left-hand side is quadratic."""
    rules = {}
    for lhs, rhs in algebra.rewriter.rules.items():
        if len(lhs) != 2:
            return None
        graded = {text: coeff for text, coeff in rhs.items() if len(text) == 2}
        rules[lhs] = graded
    return QuotientAlgebra(Rewriter(rules), algebra.alphabet, algebra.name)


def _require_quadratic(algebra):
    if not is_quadratic(algebra):
        raise ValueError("algebra is not quadratic")


def quadratic_dual(algebra):
    """Quadratic dual on the same alphabet.

    The dual relations are a basis of the orthogonal complement of the
    relation space inside the span of length-2 words.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quadratic quotient with rational coefficients.

    Returns
    -------
    QuotientAlgebra
    """
    _require_quadratic(algebra)
    alphabet = algebra.alphabet
    monomials = ["".join(pair) for pair in product(alphabet, repeat=2)]
    rows = []
    for relation in _relation_polynomials(algebra):
        rows.append([Fraction(relation.terms.get(text, 0)) for text in monomials])
    if rows:
        matrix = sp.Matrix(rows)
        nullspace = matrix.nullspace()
    else:
        nullspace = [sp.eye(len(monomials))[:, i] for i in range(len(monomials))]
    rules = {}
    for vector in nullspace:
        terms = {
            monomials[i]: Fraction(int(vector[i]))
            for i in range(len(monomials))
            if vector[i] != 0
        }
        if not terms:
            continue
        lead = max(terms, key=lambda text: (len(text), text))
        coeff = terms[lead]
        rules[lead] = {text: -value / coeff for text, value in terms.items() if text != lead}
    dual = QuotientAlgebra(Rewriter(rules), alphabet, (algebra.name or "A") + "!")
    return dual


def koszul_hilbert_certificate(algebra, order):
    """Compare ``H_A(t) H_{A^!}(-t)`` with 1 up to degree ``order``.

    A true result is evidence, not a proof, of Koszulity. A false result
    proves that the truncated identity fails.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quadratic quotient.
    order : int
        Truncation degree.

    Returns
    -------
    ok : bool
    series : sympy.Expr
        Truncated product minus 1.
    """
    from ncalg.growth import hilbert_series

    if not is_quadratic(algebra):
        graded = _graded_quadratic(algebra)
        if graded is None or not is_quadratic(graded):
            raise ValueError("algebra is not quadratic")
        algebra = graded
    dual = quadratic_dual(algebra)
    t = sp.symbols("t")
    left = hilbert_series(algebra, order, variable=t)
    right = hilbert_series(dual, order, variable=-t)
    product_series = sp.expand(left * right)
    truncated = sum(product_series.coeff(t, degree) * t**degree for degree in range(order + 1))
    difference = sp.expand(truncated - 1)
    return difference == 0, difference
