"""Coefficient domains and parameter checks."""

from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly
from ncalg.rewrite import QuotientAlgebra, Rewriter


def coefficient_domain(poly):
    """Return ``rational`` or ``symbolic`` for a polynomial.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    str
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    for coeff in terms.values():
        if isinstance(coeff, Fraction):
            continue
        if isinstance(coeff, int):
            continue
        if isinstance(coeff, sp.Basic) and coeff.is_Rational:
            continue
        return "symbolic"
    return "rational"


def require_nonzero(expression, substitutions=None):
    """Raise ``ValueError`` when a denominator vanishes.

    Parameters
    ----------
    expression : sympy expression
        Denominator.
    substitutions : dict, optional
        Parameter values.

    Returns
    -------
    expression
        The simplified denominator.
    """
    value = sp.sympify(expression)
    if substitutions:
        value = sp.simplify(value.subs(substitutions))
    if value == 0:
        raise ValueError(f"denominator vanished: {expression}")
    return value


def parameterised_relation(q, x="X", y="Y"):
    """Algebra of the relation ``y x - q x y = 1``.

    The rule is ``y x -> q x y + 1``. Substituting ``q = 1`` gives the
    Weyl relation.

    Parameters
    ----------
    q : coefficient
        Parameter.
    x, y : str
        Generators. ``y`` must be larger than ``x`` in character order.

    Returns
    -------
    QuotientAlgebra
    """
    if y <= x:
        raise ValueError("parameterised generators must satisfy y > x")
    require_nonzero(1)
    algebra = QuotientAlgebra(
        Rewriter({y + x: {x + y: q, "": 1}}),
        x + y,
        "parameterised-relation",
    )
    algebra.parameter = q
    return algebra
