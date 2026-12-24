"""Truncated noncommutative formal power series.

Series are truncated by filtration degree: word length by default, or
:func:`~ncalg.poly.weighted_degree` when weights are given. Multiplication
drops terms above the truncation order. An optional reducer is applied after
each product.
"""

from __future__ import annotations

from fractions import Fraction

from ncalg.poly import NCPoly, add, mul, scale, weighted_degree, word


def _term_degree(text, weights):
    if weights is None:
        return len(text)
    return weighted_degree(text, weights)


def _truncate_poly(poly, order, weights):
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    return NCPoly(
        {text: coeff for text, coeff in terms.items() if _term_degree(text, weights) <= order}
    )


def _reduce_poly(poly, reducer):
    if reducer is None:
        return NCPoly(poly)
    return reducer.reduce(poly)


class NCSeries:
    """Noncommutative series truncated at a filtration order.

    Parameters
    ----------
    poly : NCPoly or dict
        Finite polynomial, truncated on construction.
    order : int
        Highest filtration degree kept.
    reducer : object, optional
        Object with a ``reduce`` method.
    weights : dict of str to int, optional
        Letter weights. Default is word length.
    """

    def __init__(self, poly, order, reducer=None, weights=None):
        self.order = order
        self.reducer = reducer
        self.weights = weights
        reduced = _reduce_poly(poly, reducer)
        self.poly = _truncate_poly(reduced, order, weights)

    def truncate(self, order) -> "NCSeries":
        """Return the series truncated at ``order``.

        Parameters
        ----------
        order : int
            New truncation order.

        Returns
        -------
        NCSeries
        """
        return NCSeries(self.poly, order, self.reducer, self.weights)

    def polynomial(self) -> NCPoly:
        """Return the truncated polynomial.

        Returns
        -------
        NCPoly
        """
        return NCPoly(self.poly)

    def _coerce(self, other):
        if isinstance(other, NCSeries):
            return other
        return NCSeries(other, self.order, self.reducer, self.weights)

    def __add__(self, other):
        other = self._coerce(other)
        order = min(self.order, other.order)
        return NCSeries(self.poly + other.poly, order, self.reducer, self.weights)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other = self._coerce(other)
        order = min(self.order, other.order)
        return NCSeries(self.poly - other.poly, order, self.reducer, self.weights)

    def __neg__(self):
        return NCSeries(-self.poly, self.order, self.reducer, self.weights)

    def __mul__(self, other):
        if not isinstance(other, (NCSeries, NCPoly, dict)):
            return NCSeries(
                scale(self.poly, other), self.order, self.reducer, self.weights
            )
        other = self._coerce(other)
        order = min(self.order, other.order)
        product = mul(self.poly, other.poly)
        return NCSeries(product, order, self.reducer, self.weights)

    def __rmul__(self, other):
        if isinstance(other, (int, Fraction)) or not isinstance(other, (NCPoly, dict, NCSeries)):
            return NCSeries(scale(self.poly, other), self.order, self.reducer, self.weights)
        return NCSeries(other, self.order, self.reducer, self.weights) * self

    def __pow__(self, exponent):
        if exponent < 0:
            raise ValueError("negative powers need inverse_series")
        out = NCSeries(word(""), self.order, self.reducer, self.weights)
        for _ in range(exponent):
            out = out * self
        return out

    def __eq__(self, other):
        other = self._coerce(other)
        return self.polynomial() == other.polynomial()

    def __repr__(self):
        return f"NCSeries({self.poly}, order={self.order})"


def _as_series(value, order, reducer, weights=None):
    if isinstance(value, NCSeries):
        return NCSeries(value.poly, order, reducer if reducer is not None else value.reducer, weights)
    return NCSeries(value, order, reducer, weights)


def exp_series(a, order, reducer=None) -> NCSeries:
    """Truncated exponential ``sum a^n / n!``.

    Parameters
    ----------
    a : NCPoly or NCSeries
        Exponent.
    order : int
        Truncation order.
    reducer : object, optional
        Reducer applied after multiplication.

    Returns
    -------
    NCSeries
    """
    # Compute in the free algebra and reduce at the end. Intermediate
    # reduction can lower degree and break truncated cancellations.
    series = _as_series(a, order, None)
    total = NCSeries(word(""), order, None, series.weights)
    term = NCSeries(word(""), order, None, series.weights)
    for n in range(1, order + 1):
        term = term * series
        total = total + term * Fraction(1, _factorial(n))
        if not term.poly:
            break
    if reducer is not None:
        return NCSeries(reducer.reduce(total.poly), order, reducer, series.weights)
    return total


def log_series(one_plus_a, order, reducer=None) -> NCSeries:
    """Truncated logarithm ``log(1 + a)`` for ``a`` with zero constant term.

    Parameters
    ----------
    one_plus_a : NCPoly or NCSeries
        Series whose constant term is 1.
    order : int
        Truncation order.
    reducer : object, optional
        Reducer applied after multiplication.

    Returns
    -------
    NCSeries

    Raises
    ------
    ValueError
        If the constant term is not 1.
    """
    series = _as_series(one_plus_a, order, None)
    constant = series.poly.get("", 0)
    if constant != 1:
        raise ValueError("log_series expects a series with constant term 1")
    increment = NCSeries(series.poly - word(""), order, None, series.weights)
    total = NCSeries(NCPoly(), order, None, series.weights)
    power = NCSeries(word(""), order, None, series.weights)
    for n in range(1, order + 1):
        power = power * increment
        sign = 1 if n % 2 else -1
        total = total + power * Fraction(sign, n)
        if not power.poly:
            break
    if reducer is not None:
        return NCSeries(reducer.reduce(total.poly), order, reducer, series.weights)
    return total


def geometric_series(a, order, reducer=None) -> NCSeries:
    """Truncated geometric series ``sum_{n >= 0} a^n``.

    Parameters
    ----------
    a : NCPoly or NCSeries
        Ratio.
    order : int
        Truncation order.
    reducer : object, optional
        Reducer applied after multiplication.

    Returns
    -------
    NCSeries
    """
    series = _as_series(a, order, None)
    total = NCSeries(word(""), order, None, series.weights)
    term = NCSeries(word(""), order, None, series.weights)
    for _ in range(order + 1):
        term = term * series
        if not term.poly:
            break
        total = total + term
    if reducer is not None:
        return NCSeries(reducer.reduce(total.poly), order, reducer, series.weights)
    return total


def inverse_series(u, order, reducer=None) -> NCSeries:
    """Inverse of a series with invertible constant term.

    If ``u = c (1 - a)`` with ``a`` of positive valuation, the inverse is
    ``c^{-1} sum a^n``.

    Parameters
    ----------
    u : NCPoly or NCSeries
        Series to invert.
    order : int
        Truncation order.
    reducer : object, optional
        Reducer applied after multiplication.

    Returns
    -------
    NCSeries

    Raises
    ------
    ValueError
        If the constant term is zero.
    """
    series = _as_series(u, order, None)
    constant = series.poly.get("", 0)
    if constant == 0:
        raise ValueError("inverse_series requires a nonzero constant term")
    inverse_constant = 1 / constant
    normalized = series * inverse_constant
    increment = NCSeries(word("") - normalized.poly, order, None, series.weights)
    inverse = geometric_series(increment, order, None) * inverse_constant
    if reducer is not None:
        return NCSeries(reducer.reduce(inverse.poly), order, reducer, series.weights)
    return inverse


def _factorial(n):
    value = 1
    for k in range(2, n + 1):
        value *= k
    return value


def ad_power(a, b, n, reducer=None) -> NCPoly:
    """Iterated adjoint ``ad_a^n(b)``.

    Parameters
    ----------
    a, b : NCPoly or dict
        Elements.
    n : int
        Number of commutators.
    reducer : object, optional
        Reducer applied after each commutator.

    Returns
    -------
    NCPoly
    """
    from ncalg.poly import comm

    value = NCPoly(b)
    if reducer is not None:
        value = reducer.reduce(value)
    for _ in range(n):
        value = comm(a, value)
        if reducer is not None:
            value = reducer.reduce(value)
    return value


def adjoint_exponential(a, b, order, reducer=None) -> NCPoly:
    """Truncated adjoint exponential ``sum_{n=0}^{order} ad_a^n(b) / n!``.

    This is the truncation of ``exp(a) b exp(-a)``.

    Parameters
    ----------
    a, b : NCPoly or dict
        Elements.
    order : int
        Highest adjoint power kept.
    reducer : object, optional
        Reducer applied after each commutator.

    Returns
    -------
    NCPoly
    """
    total = NCPoly()
    for n in range(order + 1):
        total = add(total, ad_power(a, b, n, reducer), Fraction(1, _factorial(n)))
        if reducer is not None:
            total = reducer.reduce(total)
    return total


def bch(a, b, order, reducer=None) -> NCPoly:
    """Baker–Campbell–Hausdorff series truncated at total degree ``order``.

    The series is computed as ``log(exp(a) exp(b))`` from truncated
    noncommutative series. Word length is the filtration degree.

    Parameters
    ----------
    a, b : NCPoly or dict
        Elements.
    order : int
        Truncation degree.
    reducer : object, optional
        Reducer applied after multiplication and at the end.

    Returns
    -------
    NCPoly
    """
    product = exp_series(a, order, None) * exp_series(b, order, None)
    value = log_series(product, order, None).polynomial()
    if reducer is not None:
        value = reducer.reduce(value)
    return value
