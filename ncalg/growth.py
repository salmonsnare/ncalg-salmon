"""Hilbert series, Hilbert polynomials, and Gelfand–Kirillov dimension.

The counts come from normal words of a rewriting presentation. They describe
the associated graded algebra of the length filtration, or of a weighted
filtration when ``weights`` is given. A Gelfand–Kirillov dimension estimated
from finitely many values assumes that the rewriting system is confluent and
that the Hilbert function is eventually polynomial.
"""

from __future__ import annotations

import warnings

import sympy as sp

from ncalg.poly import weighted_degree


def _warn_if_inconfluent(algebra):
    ok, _failures, _count = algebra.check_confluence()
    if not ok:
        warnings.warn(
            "Hilbert data are estimated from normal words of a rewriting "
            "system that failed check_confluence; the values assume unique "
            "normal forms",
            stacklevel=3,
        )


def _degree(text, weights):
    if weights is None:
        return len(text)
    return weighted_degree(text, weights)


def _enumeration_length(maxlen, weights):
    if not weights:
        return maxlen
    positive = [weight for weight in weights.values() if weight > 0]
    if not positive:
        return maxlen
    return maxlen


def _normal_words_upto(algebra, maxlen, weights):
    length = _enumeration_length(maxlen, weights)
    words = algebra.normal_words(length)
    return [text for text in words if _degree(text, weights) <= maxlen]


def cumulative_growth(algebra, maxlen, weights=None) -> list[int]:
    """Dimensions ``dim F_L`` for ``L = 0 .. maxlen``.

    ``F_L`` is spanned by normal words of length at most ``L``, or of
    weighted degree at most ``L`` when ``weights`` is given.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Filtered quotient.
    maxlen : int
        Largest filtration degree.
    weights : dict of str to int, optional
        Letter weights. Default is length.

    Returns
    -------
    list of int
    """
    _warn_if_inconfluent(algebra)
    words = _normal_words_upto(algebra, maxlen, weights)
    counts = []
    for degree in range(maxlen + 1):
        counts.append(sum(1 for text in words if _degree(text, weights) <= degree))
    return counts


def hilbert_series(algebra, order, weights=None, variable=None) -> sp.Expr:
    """Truncated Hilbert series ``sum dim(F_n / F_{n-1}) t^n``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Filtered quotient.
    order : int
        Highest degree kept.
    weights : dict of str to int, optional
        Letter weights. Default is length. The contact grading uses
        ``deg(nu) = 2`` and ``deg(x) = deg(d) = 1``.
    variable : sympy symbol, optional
        Series variable. Default is ``t``.

    Returns
    -------
    sympy.Expr
    """
    _warn_if_inconfluent(algebra)
    symbol = sp.symbols("t") if variable is None else variable
    words = _normal_words_upto(algebra, order, weights)
    series = 0
    for degree in range(order + 1):
        count = sum(1 for text in words if _degree(text, weights) == degree)
        series += count * symbol**degree
    return sp.expand(series)


def _fit_polynomial(values, start):
    """Fit ``dim F_L`` for ``L >= start`` and verify the fit."""
    points = list(range(start, len(values)))
    if len(points) < 2:
        return None
    variable = sp.symbols("L")
    max_degree = len(points) - 1
    for degree in range(max_degree + 1):
        if len(points) < degree + 1:
            break
        sample = points[: degree + 1]
        matrix = sp.Matrix([[point**power for power in range(degree + 1)] for point in sample])
        rhs = sp.Matrix([values[point] for point in sample])
        try:
            coeffs = matrix.solve(rhs)
        except ValueError:
            continue
        polynomial = sum(coeffs[power] * variable**power for power in range(degree + 1))
        if all(sp.simplify(polynomial.subs(variable, point) - values[point]) == 0 for point in points):
            return sp.expand(polynomial)
    return None


def hilbert_polynomial(algebra, maxlen, weights=None, start=None):
    """Fit a polynomial in ``L`` to ``dim F_L`` for ``L >= start``.

    The fit is checked on every computed value from ``start`` through
    ``maxlen``. The estimate assumes a confluent rewriting system and
    eventual polynomial growth. If no polynomial fits, the result is
    ``None``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Filtered quotient.
    maxlen : int
        Largest degree used in the fit.
    weights : dict of str to int, optional
        Letter weights.
    start : int, optional
        First degree used in the fit. Default is 0, then 1 if degree 0
        does not fit.

    Returns
    -------
    sympy.Expr or None
        Polynomial in the symbol ``L``.
    """
    values = cumulative_growth(algebra, maxlen, weights)
    if start is None:
        fitted = _fit_polynomial(values, 0)
        if fitted is not None:
            return fitted
        return _fit_polynomial(values, 1)
    return _fit_polynomial(values, start)


def gk_dimension(algebra, maxlen, weights=None) -> int | None:
    """Degree of the fitted Hilbert polynomial.

    The value is estimated from ``dim F_L`` for ``L <= maxlen`` and assumes
    a confluent rewriting system. It is ``None`` when no Hilbert polynomial
    fits the computed range.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Filtered quotient.
    maxlen : int
        Largest degree used in the estimate.
    weights : dict of str to int, optional
        Letter weights.

    Returns
    -------
    int or None
    """
    polynomial = hilbert_polynomial(algebra, maxlen, weights)
    if polynomial is None:
        return None
    variable = sp.symbols("L")
    return int(sp.degree(sp.Poly(sp.expand(polynomial), variable)))
