"""Moyal product, normal and anti-normal products, and the symbol calculus.

The relation is ``[u, v]_* = u*v - v*u = -I*hbar``. The three products are
bidifferential operators on the commutative product. The vacuum symbol,
one-sided inverses, and the divergent constant term of a product of
exponentials are included.
"""

from __future__ import annotations

import sympy as sp

# Default phase-space coordinates. Symbols with these names and no assumptions
# compare equal wherever they are created.
u, v, hbar = sp.symbols("u v hbar")


def bidifferential(f, g, alpha, beta, max_order=8, left=None, right=None):
    """Bidifferential product truncated at ``max_order``.

    The operator is
    ``exp(alpha * d_u(left) d_v(right) + beta * d_v(left) d_u(right))``,
    applied to commutative polynomials and expanded. The sum stops at the
    sum of the total degrees, and also at ``max_order``.

    Parameters
    ----------
    f, g : sympy expression
        Factors. They must be polynomials in the two coordinates.
    alpha, beta : sympy expression
        Coefficients of ``d_u(left) d_v(right)`` and ``d_v(left) d_u(right)``.
    max_order : int, optional
        Highest total order kept. Default 8.
    left, right : sympy symbol, optional
        Coordinates. Default :data:`u` and :data:`v`.

    Returns
    -------
    sympy.Expr
        Expanded product.
    """
    uu = u if left is None else left
    vv = v if right is None else right
    f = sp.expand(f)
    g = sp.expand(g)
    if f == 0 or g == 0:
        return sp.Integer(0)
    deg_f = sp.Poly(f, uu, vv).total_degree()
    deg_g = sp.Poly(g, uu, vv).total_degree()
    nmax = min(max_order, deg_f + deg_g)
    acc = 0
    for n in range(nmax + 1):
        for k in range(n + 1):
            fd = sp.diff(f, uu, n - k, vv, k)
            gd = sp.diff(g, vv, n - k, uu, k)
            acc += (
                alpha ** (n - k)
                * beta**k
                * sp.binomial(n, k)
                / sp.factorial(n)
                * fd
                * gd
            )
    return sp.expand(acc)


def moyal_fixed_order(f, g, order, deformation=None, left=None, right=None):
    """Moyal product through a fixed derivative order.

    Unlike :func:`moyal`, this does not read the total degree, so the factors
    may be exponentials. Derivatives that vanish are simply zero terms.

    Parameters
    ----------
    f, g : sympy expression
        Factors.
    order : int
        Highest total order kept.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
        Unexpanded sum. Callers that need a polynomial should expand it.
    """
    uu = u if left is None else left
    vv = v if right is None else right
    hh = hbar if deformation is None else deformation
    beta = sp.I * hh / 2
    alpha = -sp.I * hh / 2
    acc = 0
    for n in range(order + 1):
        for k in range(n + 1):
            coeff = beta ** (n - k) * alpha**k / (sp.factorial(n - k) * sp.factorial(k))
            acc += coeff * sp.diff(f, vv, n - k, uu, k) * sp.diff(g, uu, n - k, vv, k)
    return acc


def moyal(f, g, deformation=None, max_order=8, left=None, right=None):
    """Moyal product with ``[u, v] = -I * deformation``.

    Coefficients are ``alpha = -I*hbar/2`` and ``beta = I*hbar/2``. On
    polynomials the product is associative. The constant term of the product
    of two exponential series need not converge.

    Parameters
    ----------
    f, g : sympy expression
        Polynomials in the coordinates.
    deformation : sympy expression, optional
        The constant ``hbar``. Default :data:`hbar`.
    max_order : int, optional
        Truncation. Default 8.
    left, right : sympy symbol, optional
        Coordinates. Default :data:`u` and :data:`v`.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    return bidifferential(f, g, -sp.I * hh / 2, sp.I * hh / 2, max_order, left, right)


def normal_product(f, g, deformation=None, max_order=8, left=None, right=None):
    """Normal-ordered product ``exp(I*hbar * d_v(left) d_u(right))``.

    ``u * v = u v`` and ``v * u = u v + I*hbar``. In this order ``v`` stands
    on the right.

    Parameters
    ----------
    f, g : sympy expression
        Polynomials.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    max_order : int, optional
        Truncation. Default 8.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    return bidifferential(f, g, 0, sp.I * hh, max_order, left, right)


def antinormal_product(f, g, deformation=None, max_order=8, left=None, right=None):
    """Anti-normal product ``exp(-I*hbar * d_u(left) d_v(right))``.

    ``v * u = u v`` and ``u * v = u v - I*hbar``.

    Parameters
    ----------
    f, g : sympy expression
        Polynomials.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    max_order : int, optional
        Truncation. Default 8.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    return bidifferential(f, g, -sp.I * hh, 0, max_order, left, right)


def moyal_sided(f, g, coefficient, left, right, side="left"):
    """Moyal product whose sum is bounded by the degree of one factor.

    The summand of order ``n`` and index ``k`` is
    ``coefficient**n / n! * binom(n, k) * (-1)**k
    * (d_u^{n-k} d_v^k f) * (d_v^{n-k} d_u^k g)``.
    With ``coefficient = -I*hbar/2`` this is the Moyal product. Bounding the
    sum by the degree of one factor is exact when that factor is a polynomial,
    including a truncated exponential series.

    Parameters
    ----------
    f, g : sympy expression
        Factors. The factor named by ``side`` must be a polynomial in
        ``left`` and ``right``.
    coefficient : sympy expression
        The constant in ``exp(c (d_u d_v - d_v d_u))``.
    left, right : sympy symbol
        Coordinates.
    side : {"left", "right"}, optional
        Which factor's total degree bounds the sum. Default ``"left"``.

    Returns
    -------
    sympy.Expr
    """
    f = sp.expand(f)
    g = sp.expand(g)
    source = f if side == "left" else g
    if source == 0:
        return sp.Integer(0)
    deg = sp.Poly(source, left, right).total_degree()
    acc = 0
    for n in range(deg + 1):
        for k in range(n + 1):
            fd = sp.diff(f, left, n - k, right, k) if (n - k or k) else f
            gd = sp.diff(g, right, n - k, left, k) if (n - k or k) else g
            acc += coefficient**n / sp.factorial(n) * sp.binomial(n, k) * (-1) ** k * fd * gd
    return sp.expand(acc)


def exp_bidiff(f, g, ops, max_order=10):
    """Exponential of a sum of bidifferential operators, with the commutative product.

    ``ops`` is a list of triples ``(X, Y, coeff)`` meaning the summand
    ``coeff * X(left) * Y(right)``. On polynomials the exponential is finite
    once ``max_order`` meets the degree.

    Parameters
    ----------
    f, g : sympy expression
        Factors.
    ops : sequence of tuple
        Each item is ``(operator_on_left, operator_on_right, coefficient)``.
    max_order : int, optional
        Highest power of the operator. Default 10.

    Returns
    -------
    sympy.Expr
    """
    state = [(sp.expand(f), sp.expand(g), sp.Integer(1))]
    total = sp.expand(f * g)
    for n in range(1, max_order + 1):
        new = []
        for fp, gp, co in state:
            for xf, yg, coeff in ops:
                new.append((sp.expand(xf(fp)), sp.expand(yg(gp)), co * coeff))
        state = new
        total += sum(co * fp * gp for fp, gp, co in state) / sp.factorial(n)
        if all(fp == 0 or gp == 0 for fp, gp, _co in state):
            break
    return sp.expand(total)


def star_from(f, g, prod, ops, max_order=8):
    """Exponential of bidifferential operators, combined by ``prod``.

    ``prod(f, g)`` is a product already defined, and ``ops`` is an additional
    exponent. This nests one star product inside another.

    Parameters
    ----------
    f, g : sympy expression
        Factors.
    prod : callable
        Binary product used at every order, including order zero.
    ops : sequence of tuple
        Triples ``(X, Y, coeff)`` as in :func:`exp_bidiff`.
    max_order : int, optional
        Highest power. Default 8.

    Returns
    -------
    sympy.Expr
    """
    state = [(sp.expand(f), sp.expand(g), sp.Integer(1))]
    total = prod(f, g)
    for n in range(1, max_order + 1):
        new = []
        for fp, gp, co in state:
            for xf, yg, coeff in ops:
                new.append((sp.expand(xf(fp)), sp.expand(yg(gp)), co * coeff))
        state = new
        total += sum(co * prod(fp, gp) for fp, gp, co in state) / sp.factorial(n)
        if all(fp == 0 or gp == 0 for fp, gp, _co in state):
            break
    return sp.expand(total)


def wedge_action(f, g, kappa, prod, d_left, d_right, max_order=8):
    """Product ``f exp(kappa (d_left ∧ d_right)) g`` using ``prod``.

    The wedge is ``d_left(left) d_right(right) - d_right(left) d_left(right)``.
    With the Moyal product as ``prod``, ``kappa = -I*hbar/2``, and the inner
    derivations of ``u`` and ``v``, the result is the commutative product.

    Parameters
    ----------
    f, g : sympy expression
        Factors.
    kappa : sympy expression
        Coefficient of the wedge.
    prod : callable
        Product used to combine differentiated factors.
    d_left, d_right : callable
        Derivations.
    max_order : int, optional
        Highest power of the wedge. Default 8.

    Returns
    -------
    sympy.Expr
    """
    ops = [(d_left, d_right, kappa), (d_right, d_left, -kappa)]
    return star_from(f, g, prod, ops, max_order)


def moyal_term(f, g, order, deformation=None, left=None, right=None):
    """Homogeneous bidifferential term of degree ``order`` in the Moyal product.

    Associativity is the equality, at each total degree, of the two ways of
    associating these terms.

    Parameters
    ----------
    f, g : sympy expression
        Polynomials.
    order : int
        Homogeneous degree in the bidifferential expansion.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    hh = hbar if deformation is None else deformation
    coeff = -sp.I * hh / 2
    acc = sum(
        coeff**order
        * sp.binomial(order, j)
        * (-1) ** j
        * sp.diff(f, uu, order - j, vv, j)
        * sp.diff(g, vv, order - j, uu, j)
        for j in range(order + 1)
    )
    return sp.expand(acc / sp.factorial(order))


def order_change(expr, coeff, max_order, left=None, right=None):
    """Apply ``exp(coeff * d_u d_v)`` to a polynomial.

    ``coeff = -I*hbar/2`` takes a normal-ordered symbol to a Weyl symbol.
    The opposite sign is the inverse. On polynomials the sum is finite once
    ``max_order`` meets the degree.

    Parameters
    ----------
    expr : sympy expression
        Polynomial.
    coeff : sympy expression
        Coefficient of ``d_u d_v``.
    max_order : int
        Highest derivative order kept.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    return sp.expand(
        sum(coeff**n / sp.factorial(n) * sp.diff(expr, uu, n, vv, n) for n in range(max_order + 1))
    )


def poisson(f, g, left=None, right=None):
    """Poisson bracket ``f_u g_v - f_v g_u``.

    ``(f * g - g * f) / (I*hbar)`` tends to the negative of this bracket as
    ``hbar -> 0``. For ``u**2`` and ``v**2`` the identity is exact.

    Parameters
    ----------
    f, g : sympy expression
        Functions of the coordinates.
    left, right : sympy symbol, optional
        Coordinates. Default :data:`u` and :data:`v`.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    return sp.diff(f, uu) * sp.diff(g, vv) - sp.diff(f, vv) * sp.diff(g, uu)


def associator(product, f, g, h):
    """``(f*g)*h - f*(g*h)`` for a binary ``product``.

    Vanishing on polynomials means the product is associative on those
    elements. A divergent series of constant terms is a failure of
    associativity for exponential symbols.

    Parameters
    ----------
    product : callable
        Binary product.
    f, g, h : sympy expression
        Elements.

    Returns
    -------
    sympy.Expr
    """
    return sp.expand(product(product(f, g), h) - product(f, product(g, h)))


def truncate_total_degree(expr, order, left=None, right=None):
    """Drop monomials ``left**i right**j`` with ``i + j > order``.

    Parameters
    ----------
    expr : sympy expression
        Polynomial in the two coordinates.
    order : int
        Maximum total degree kept.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    polynomial = sp.Poly(sp.expand(expr), uu, vv)
    return sum(co * uu**i * vv**j for (i, j), co in polynomial.terms() if i + j <= order)


def equal_upto_degree(left_expr, right_expr, order, left=None, right=None):
    """Compare two polynomials on terms of total degree at most ``order``.

    Parameters
    ----------
    left_expr, right_expr : sympy expression
        Polynomials in the two coordinates.
    order : int
        Terms with ``i + j <= order`` must agree.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    bool
    """
    uu = u if left is None else left
    vv = v if right is None else right
    diff = sp.expand(left_expr - right_expr)
    if diff == 0:
        return True
    polynomial = sp.Poly(diff, uu, vv)
    return all(sp.simplify(co) == 0 for (i, j), co in polynomial.terms() if i + j <= order)


def series_exp(z, order):
    """Truncated exponential ``sum_{k=0}^{order} z^k / k!``.

    Parameters
    ----------
    z : sympy expression
        Exponent.
    order : int
        Last power kept.

    Returns
    -------
    sympy.Expr
    """
    return sum(z**k / sp.factorial(k) for k in range(order + 1))


def half_inverse_series(rate, order, left=None, right=None):
    """Truncation of ``(1/u) (1 - exp(rate * u * v))``.

    The series is ``- sum_{k>=1} rate^k u^{k-1} v^k / k!``. For
    ``rate = 2*I/hbar`` this is a left inverse of ``u`` for the Moyal
    product. The opposite rate is a right inverse.

    Parameters
    ----------
    rate : sympy expression
        Coefficient in the exponential.
    order : int
        Largest ``k`` kept.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    return -sum(rate**k * uu ** (k - 1) * vv**k / sp.factorial(k) for k in range(1, order + 1))


def vacuum_symbol(deformation=None, left=None, right=None):
    """Weyl symbol ``2 exp((2*I/hbar) u v)`` of the vacuum projector.

    Parameters
    ----------
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    hh = hbar if deformation is None else deformation
    return 2 * sp.exp((2 * sp.I / hh) * uu * vv)


def vacuum_series(order, deformation=None, left=None, right=None):
    """Truncation of :func:`vacuum_symbol` through degree ``order`` in ``u v``.

    Parameters
    ----------
    order : int
        Largest power of ``u v`` kept.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    hh = hbar if deformation is None else deformation
    return 2 * series_exp((2 * sp.I / hh) * uu * vv, order)


def geometric_constant_ratio(rate_left, rate_right, deformation=None):
    """Base ``-c**2 * rate_left * rate_right`` of the constant-term series.

    The degree-``K`` truncation of
    ``exp(rate_left*u*v) * exp(rate_right*u*v)`` has constant term
    ``sum_{k=0}^{K} (-c**2 * rate_left * rate_right)**k`` with
    ``c = -I*hbar/2``. Absolute value at least 1 means the constant term
    diverges. For the vacuum symbol squared the base is ``-1``.

    Parameters
    ----------
    rate_left, rate_right : sympy expression
        Coefficients of ``u v`` in the two exponentials.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    c = -sp.I * hh / 2
    return sp.simplify(-(c**2) * rate_left * rate_right)


def iota_coefficients(expr):
    """Send ``I`` to ``-I`` in a commutative polynomial.

    Reversing a product and applying this map is an anti-automorphism of the
    Moyal product: ``iota(f*g) = iota(g)*iota(f)``.

    Parameters
    ----------
    expr : sympy expression
        Polynomial with complex rational coefficients.

    Returns
    -------
    sympy.Expr
    """
    return sp.expand(sp.expand(expr).subs(sp.I, -sp.I))


def sl2_pullback(expr, matrix, left=None, right=None):
    """Pull a function back along ``(u, v) -> M^{-1}(u, v)``.

    ``matrix`` is ``(a, b, c, d)``. When ``det M = 1``,
    ``M^{-1} = [[d, -b], [-c, a]]``, and the Moyal product is invariant
    under this pullback.

    Parameters
    ----------
    expr : sympy expression
        Function of the coordinates.
    matrix : tuple
        ``(a, b, c, d)``.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    a, b, c, d = matrix
    return sp.expand(expr.subs({uu: d * uu - b * vv, vv: -c * uu + a * vv}, simultaneous=True))


def translate(expr, shift_u, shift_v, left=None, right=None):
    """Pull back along ``(u, v) -> (u + shift_u, v + shift_v)``.

    Translation is an isomorphism of the commutative product, the normal
    product, the anti-normal product, and the Moyal product.

    Parameters
    ----------
    expr : sympy expression
        Function of the coordinates.
    shift_u, shift_v : sympy expression
        Translation amounts.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    return sp.expand(expr.subs({uu: uu + shift_u, vv: vv + shift_v}, simultaneous=True))


def coeff_monomial(expr, i, j, left=None, right=None):
    """Coefficient of ``left**i * right**j``.

    Parameters
    ----------
    expr : sympy expression
        Polynomial in the two coordinates.
    i, j : int
        Exponents.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    uu = u if left is None else left
    vv = v if right is None else right
    return sp.Poly(sp.expand(expr), uu, vv).coeff_monomial(uu**i * vv**j)


def normal_ordered_operator(coeffs, psi, variable, deformation):
    """Apply ``sum c_{mn} u^m v^n`` as ``u = x`` and ``v = I*hbar d/dx``.

    This operator model does not use the Moyal product. It checks the vacuum
    and the one-sided inverse independently.

    Parameters
    ----------
    coeffs : dict of tuple to sympy expression
        ``(m, n) -> coefficient`` of ``u^m v^n``.
    psi : sympy expression
        Polynomial in ``variable``.
    variable : sympy symbol
        The line coordinate.
    deformation : sympy expression
        ``hbar``.

    Returns
    -------
    sympy.Expr
    """
    out = 0
    for (m, n), co in coeffs.items():
        out += co * variable**m * (sp.I * deformation) ** n * sp.diff(psi, variable, n)
    return sp.expand(out)


def vacuum_operator(psi, variable, deformation, order=8):
    """Truncated normal-ordered vacuum acting on a polynomial.

    ``sum_{n=0}^{order} (I/hbar)^n x^n (I*hbar d/dx)^n / n!``. On polynomials
    of degree at most ``order`` this is evaluation at 0.

    Parameters
    ----------
    psi : sympy expression
        Polynomial.
    variable : sympy symbol
        Coordinate.
    deformation : sympy expression
        ``hbar``.
    order : int, optional
        Truncation. Default 8.

    Returns
    -------
    sympy.Expr
    """
    return sp.expand(
        sum(
            (sp.I / deformation) ** n
            * variable**n
            * (sp.I * deformation) ** n
            * sp.diff(psi, variable, n)
            / sp.factorial(n)
            for n in range(order + 1)
        )
    )


def half_inverse_operator(psi, variable):
    """``(psi - psi(0)) / x``, a left inverse of multiplication by ``x``.

    On polynomials this cancels the root at the origin. It is not a right
    inverse: constants are not in the image of multiplication by ``x``.

    Parameters
    ----------
    psi : sympy expression
        Polynomial.
    variable : sympy symbol
        Coordinate.

    Returns
    -------
    sympy.Expr
    """
    return sp.cancel((psi - psi.subs(variable, 0)) / variable)
