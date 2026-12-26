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


def star_expansion(f, g, order, product="moyal", deformation=None, left=None, right=None):
    """Formal expansion ``sum_{n<=order} hbar^n C_n(f, g)``.

    Parameters
    ----------
    f, g : sympy expression
        Polynomial factors.
    order : int
        Highest power of the deformation parameter.
    product : str, optional
        ``moyal``, ``normal``, or ``antinormal``.
    deformation : sympy expression, optional
        Deformation parameter. Default :data:`hbar`.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    dict
        ``product`` and ``coefficients`` ``C_0`` through ``C_order``.
    """
    if order < 0:
        raise ValueError("order must be nonnegative")
    hh = hbar if deformation is None else deformation
    if product == "moyal":
        expr = moyal_fixed_order(f, g, order, hh, left, right)
    elif product == "normal":
        expr = normal_product(f, g, hh, order, left, right)
    elif product == "antinormal":
        expr = antinormal_product(f, g, hh, order, left, right)
    else:
        raise ValueError("product must be moyal, normal, or antinormal")
    expanded = sp.expand(expr)
    coefficients = [sp.expand(expanded.coeff(hh, n)) for n in range(order + 1)]
    truncated = sum(coefficients[n] * hh**n for n in range(order + 1))
    return {"product": sp.expand(truncated), "coefficients": coefficients}


def star_associativity_residual(f, g, h, order, product="moyal", deformation=None):
    """Residual of formal associativity through ``order``.

    Parameters
    ----------
    f, g, h : sympy expression
        Polynomials.
    order : int
        Truncation order.
    product : str, optional
        Product name.
    deformation : sympy expression, optional
        Deformation parameter.

    Returns
    -------
    sympy.Expr
        Coefficients of the residual through ``order``.
    """
    if order < 0:
        raise ValueError("order must be nonnegative")
    left_pair = star_expansion(f, g, order, product, deformation)["product"]
    right_pair = star_expansion(g, h, order, product, deformation)["product"]
    left = star_expansion(left_pair, h, order, product, deformation)["product"]
    right = star_expansion(f, right_pair, order, product, deformation)["product"]
    hh = hbar if deformation is None else deformation
    residual = sp.expand(left - right)
    return sp.expand(sum(residual.coeff(hh, n) * hh**n for n in range(order + 1)))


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


def _symbol_coords(left, right, deformation):
    uu = u if left is None else left
    vv = v if right is None else right
    hh = hbar if deformation is None else deformation
    return uu, vv, hh


def normal_symbol(poly, x="x", d="d", left=u, right=v, deformation=None) -> sp.Expr:
    """Normal symbol of a Weyl polynomial.

    The identification is ``u = x`` and ``v = I * deformation * d``. Then
    ``[u, v] = -I * deformation`` matches the Moyal convention, while
    ``[d, x] = 1`` in the Weyl algebra. A normal monomial ``x^i d^j`` is sent
    to ``u^i (v / (I * deformation))^j``. The polynomial should already be in
    normal order.

    Parameters
    ----------
    poly : NCPoly or dict
        Weyl polynomial, preferably reduced.
    x, d : str, optional
        Generator letters.
    left, right : sympy symbol, optional
        Symbol coordinates. Default :data:`u` and :data:`v`.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`. Use ``1`` for rational coefficients.

    Returns
    -------
    sympy.Expr
    """
    from ncalg.poly import NCPoly, _to_sympy

    uu, vv, hh = _symbol_coords(left, right, deformation)
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    acc = 0
    for text, coeff in terms.items():
        if any(ch not in (x, d) for ch in text):
            raise ValueError(f"normal_symbol expects letters {x!r} and {d!r}")
        i = text.count(x)
        j = text.count(d)
        if text != x * i + d * j:
            raise ValueError("normal_symbol expects a normal word x^i d^j")
        acc += _to_sympy(coeff) * uu**i * (vv / (sp.I * hh)) ** j
    return sp.expand(acc)


def from_normal_symbol(expr, x="x", d="d", left=u, right=v, deformation=None):
    """Recover a normal-ordered Weyl polynomial from a normal symbol.

    Inverse of :func:`normal_symbol` on polynomials.

    Parameters
    ----------
    expr : sympy expression
        Polynomial in the symbol coordinates.
    x, d : str, optional
        Generator letters.
    left, right : sympy symbol, optional
        Symbol coordinates.
    deformation : sympy expression, optional
        ``hbar``. Default :data:`hbar`.

    Returns
    -------
    NCPoly
    """
    from ncalg.poly import NCPoly, word

    uu, vv, hh = _symbol_coords(left, right, deformation)
    expanded = sp.expand(expr)
    if expanded == 0:
        return NCPoly()
    poly = sp.Poly(expanded, uu, vv)
    out = NCPoly()
    for (i, j), coeff in poly.terms():
        out = out + word(x * i + d * j, coeff * (sp.I * hh) ** j)
    return out


def weyl_symbol(poly, x="x", d="d", left=u, right=v, deformation=None, max_order=8) -> sp.Expr:
    """Weyl symbol of a Weyl polynomial.

    The normal symbol is converted with :func:`order_change` and coefficient
    ``-I * deformation / 2``. The same identification ``v = I * deformation * d``
    is used as in :func:`normal_symbol`.

    Parameters
    ----------
    poly : NCPoly or dict
        Weyl polynomial.
    x, d : str, optional
        Generator letters.
    left, right : sympy symbol, optional
        Symbol coordinates.
    deformation : sympy expression, optional
        ``hbar``.
    max_order : int, optional
        Order-change truncation.

    Returns
    -------
    sympy.Expr
    """
    _uu, _vv, hh = _symbol_coords(left, right, deformation)
    symbol = normal_symbol(poly, x, d, left, right, hh)
    return order_change(symbol, -sp.I * hh / 2, max_order, left, right)


def antinormal_symbol(poly, x="x", d="d", left=u, right=v, deformation=None, max_order=8) -> sp.Expr:
    """Anti-normal symbol of a Weyl polynomial.

    Obtained from the normal symbol by :func:`order_change` with coefficient
    ``-I * deformation``.

    Parameters
    ----------
    poly : NCPoly or dict
        Weyl polynomial.
    x, d : str, optional
        Generator letters.
    left, right : sympy symbol, optional
        Symbol coordinates.
    deformation : sympy expression, optional
        ``hbar``.
    max_order : int, optional
        Order-change truncation.

    Returns
    -------
    sympy.Expr
    """
    _uu, _vv, hh = _symbol_coords(left, right, deformation)
    symbol = normal_symbol(poly, x, d, left, right, hh)
    return order_change(symbol, -sp.I * hh, max_order, left, right)


def from_weyl_symbol(expr, x="x", d="d", left=u, right=v, deformation=None, max_order=8):
    """Recover a Weyl polynomial from a Weyl symbol.

    Parameters
    ----------
    expr : sympy expression
        Weyl symbol.
    x, d : str, optional
        Generator letters.
    left, right : sympy symbol, optional
        Symbol coordinates.
    deformation : sympy expression, optional
        ``hbar``.
    max_order : int, optional
        Order-change truncation.

    Returns
    -------
    NCPoly
    """
    _uu, _vv, hh = _symbol_coords(left, right, deformation)
    normal = order_change(expr, sp.I * hh / 2, max_order, left, right)
    return from_normal_symbol(normal, x, d, left, right, hh)


ORDERINGS = ("normal", "antinormal", "weyl", "born-jordan")


def _ordering_to_weyl_coeff(source, hh):
    if source == "weyl":
        return 0
    if source == "normal":
        return -sp.I * hh / 2
    if source == "antinormal":
        return sp.I * hh / 2
    if source == "born-jordan":
        return 0
    raise ValueError(f"unknown ordering {source!r}")


def ordering_kernel(source, target, tau) -> sp.Expr:
    """Interpolation multiplier relating two orderings.

    ``tau = 0`` is normal ordering, ``tau = 1`` is anti-normal ordering, and
    ``tau = 1/2`` is Weyl ordering. Born-Jordan ordering averages ``tau``
    from 0 to 1, which produces the factor ``sinc``.

    Parameters
    ----------
    source, target : str
        Ordering names.
    tau : sympy expression
        Interpolation parameter.

    Returns
    -------
    sympy.Expr
    """
    if source not in ORDERINGS or target not in ORDERINGS:
        raise ValueError("ordering must be one of " + ", ".join(ORDERINGS))
    if target == "born-jordan" or source == "born-jordan":
        return sp.sinc(tau - sp.Rational(1, 2))
    return sp.exp(sp.I * (tau - sp.Rational(1, 2)))


def _weyl_to_born_jordan(expr, hh, max_order, left, right):
    """Convert a Weyl symbol to a Born-Jordan symbol by the sinc multiplier.

    On a monomial the Weyl-to-Born-Jordan factor is the average of
    ``exp(I * hbar * (tau - 1/2) * d_u d_v)`` and equals a combination of
    derivatives. For total degree at most 2 the factor is 1.
    """
    uu = u if left is None else left
    vv = v if right is None else right
    poly = sp.Poly(sp.expand(expr), uu, vv)
    acc = 0
    for (i, j), coeff in poly.terms():
        term = coeff * uu**i * vv**j
        # Average of order_change with coefficient -I*hh*(tau-1/2) over tau in [0,1].
        converted = 0
        steps = max(max_order, i, j, 1)
        # Exact average for polynomials: integrate the finite order-change sum.
        tau = sp.symbols("tau_bj")
        averaged = 0
        for n in range(max_order + 1):
            averaged += (
                sp.integrate((-sp.I * hh * (tau - sp.Rational(1, 2))) ** n, (tau, 0, 1))
                / sp.factorial(n)
                * sp.diff(term, uu, n, vv, n)
            )
        acc += averaged
        del steps
    return sp.expand(acc)


def _born_jordan_to_weyl(expr, hh, max_order, left, right):
    """Invert the Born-Jordan sinc conversion on polynomials."""
    uu = u if left is None else left
    vv = v if right is None else right
    # Apply the inverse operator degree by degree using the truncated series of 1/sinc.
    current = sp.expand(expr)
    # Solve BJ(weyl) = expr by applying the inverse differential operator.
    # For polynomials, iterate: start from the BJ symbol and correct by the
    # difference between identity and the BJ map.
    weyl = current
    for _ in range(max_order + 1):
        image = _weyl_to_born_jordan(weyl, hh, max_order, left, right)
        weyl = sp.expand(weyl + current - image)
    return weyl


def change_ordering(
    expr,
    source,
    target,
    deformation=None,
    left=None,
    right=None,
    max_order=8,
) -> sp.Expr:
    """Convert a symbol from one ordering to another.

    Conversions pass through the Weyl symbol. Normal to Weyl uses
    :func:`order_change` with ``-I * hbar / 2``. Born-Jordan conversion uses
    the averaged interpolation, whose multiplier is a ``sinc`` factor. On
    symbols of total degree at most 2, Born-Jordan and Weyl symbols agree.
    The Moyal convention is ``[u, v] = -I * hbar``.

    Parameters
    ----------
    expr : sympy expression
        Symbol in the source ordering.
    source, target : str
        One of :data:`ORDERINGS`.
    deformation : sympy expression, optional
        ``hbar``.
    left, right : sympy symbol, optional
        Coordinates.
    max_order : int, optional
        Truncation of the differential operators.

    Returns
    -------
    sympy.Expr
    """
    if source not in ORDERINGS or target not in ORDERINGS:
        raise ValueError("ordering must be one of " + ", ".join(ORDERINGS))
    hh = hbar if deformation is None else deformation
    if source == target:
        return sp.expand(expr)
    weyl = sp.expand(expr)
    if source == "born-jordan":
        weyl = _born_jordan_to_weyl(expr, hh, max_order, left, right)
    elif source != "weyl":
        weyl = order_change(expr, _ordering_to_weyl_coeff(source, hh), max_order, left, right)
    if target == "weyl":
        return sp.expand(weyl)
    if target == "born-jordan":
        return _weyl_to_born_jordan(weyl, hh, max_order, left, right)
    inverse = -_ordering_to_weyl_coeff(target, hh)
    return order_change(weyl, inverse, max_order, left, right)


def born_jordan_product(f, g, deformation=None, max_order=8, left=None, right=None) -> sp.Expr:
    """Product of two symbols written in Born-Jordan ordering.

    Both symbols are converted to Weyl ordering, multiplied with the Moyal
    product, and converted back to Born-Jordan ordering.

    Parameters
    ----------
    f, g : sympy expression
        Born-Jordan symbols.
    deformation : sympy expression, optional
        ``hbar``.
    max_order : int, optional
        Truncation.
    left, right : sympy symbol, optional
        Coordinates.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    left_w = change_ordering(f, "born-jordan", "weyl", hh, left, right, max_order)
    right_w = change_ordering(g, "born-jordan", "weyl", hh, left, right, max_order)
    product = moyal(left_w, right_w, hh, max_order, left, right)
    return change_ordering(product, "weyl", "born-jordan", hh, left, right, max_order)


def star_power(f, n, product=moyal, max_order=8, deformation=None) -> sp.Expr:
    """Star power ``f^{*n}``.

    Parameters
    ----------
    f : sympy expression
        Symbol.
    n : int
        Nonnegative exponent.
    product : callable, optional
        Star product. Default :func:`moyal`.
    max_order : int, optional
        Bidifferential truncation passed to ``product`` when accepted.

    Returns
    -------
    sympy.Expr
    """
    if n < 0:
        raise ValueError("star_power expects a nonnegative exponent")
    if n == 0:
        return sp.Integer(1)
    out = sp.expand(f)
    for _ in range(n - 1):
        try:
            out = product(f, out, deformation=deformation, max_order=max_order)
        except TypeError:
            out = product(f, out)
    return sp.expand(out)


def star_exponential(
    f, order, product=moyal, parameter=None, max_order=8, deformation=None
) -> sp.Expr:
    """Truncated star exponential ``sum parameter^n f^{*n} / n!``.

    The sum is truncated by the number of star factors ``order`` and by the
    bidifferential order ``max_order``.

    Parameters
    ----------
    f : sympy expression
        Symbol.
    order : int
        Highest star power kept.
    product : callable, optional
        One of :func:`moyal`, :func:`normal_product`, :func:`antinormal_product`.
    parameter : sympy expression, optional
        Multiplier of ``f``. Default 1.
    max_order : int, optional
        Bidifferential truncation.

    Returns
    -------
    sympy.Expr
    """
    scale = 1 if parameter is None else parameter
    total = sp.Integer(1)
    for n in range(1, order + 1):
        total += (
            scale**n * star_power(f, n, product, max_order, deformation) / sp.factorial(n)
        )
    return sp.expand(total)


def quadratic_star_exponential(matrix, coordinates=(u, v), deformation=None) -> sp.Expr:
    """Closed Moyal star exponential of a quadratic form, when it exists.

    For the oscillator matrix ``diag(1, 1)`` and parameter absorbed into the
    matrix, the closed form is checked against :func:`star_exponential`.
    A singular or divergent case raises ``ValueError``.

    The formula used for ``H = (u^2 + v^2) / 2`` and star exponential
    ``Exp_*(-t H)`` is
    ``sech(t * hbar / 2) * exp( -(u^2 + v^2) / hbar * tanh(t * hbar / 2) )``
    when the deformation is ``hbar`` and the Moyal bracket is
    ``[u, v] = -I * hbar``. The caller passes the quadratic coefficients in
    ``matrix`` and the time parameter as ``matrix`` scale through the
    oscillator case; a general 2 by 2 matrix is reduced to that normal form
    when it is a positive multiple of the identity.

    Parameters
    ----------
    matrix : sequence of sequence
        Quadratic form matrix. The oscillator is ``[[1, 0], [0, 1]]``.
    coordinates : tuple of sympy symbol, optional
        Phase-space coordinates.
    deformation : sympy expression, optional
        ``hbar``.

    Returns
    -------
    sympy.Expr
    """
    hh = hbar if deformation is None else deformation
    uu, vv = coordinates
    mat = sp.Matrix(matrix)
    if mat.shape != (2, 2):
        raise ValueError("quadratic_star_exponential expects a 2 by 2 matrix")
    if mat[0, 1] != 0 or mat[1, 0] != 0 or mat[0, 0] != mat[1, 1]:
        raise ValueError(
            "closed star exponential is implemented for isotropic quadratic forms; "
            "the given matrix is not a multiple of the identity"
        )
    scale = sp.simplify(mat[0, 0])
    if scale == 0:
        return sp.Integer(1)
    # Interpret the form as scale * (u^2 + v^2) / 2 only when scale is the
    # oscillator coefficient. For matrix = t * I, use H = (u^2+v^2)/2 and
    # parameter -t via the hyperbolic formula with t = scale.
    t = scale
    arg = sp.simplify(t * hh / 2)
    if arg.has(sp.zoo, sp.nan) or sp.cosh(arg) == 0:
        raise ValueError("quadratic star exponential diverges at this parameter")
    return sp.simplify(
        sp.exp(-(uu**2 + vv**2) / hh * sp.tanh(arg)) / sp.cosh(arg)
    )
