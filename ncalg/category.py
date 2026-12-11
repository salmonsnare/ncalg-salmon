"""Calculus algebra, Pauli matrices, the Casimir, and derivations.

Differentiation and integration from 0, the shift on ``x^n/n!``, Pauli
matrices, the ``so(3)`` Casimir, a derivation of the free algebra that does
not descend to the Weyl algebra, and the specialisation ``nu = -I*hbar``.
"""

from __future__ import annotations

import sympy as sp


def differentiation(expr, variable):
    """Derivative ``d/dx``.

    Parameters
    ----------
    expr : sympy expression
        Polynomial or other differentiable expression.
    variable : sympy symbol
        Independent variable.

    Returns
    -------
    sympy.Expr
    """
    return sp.diff(expr, variable)


def integral_from_zero(expr, variable):
    """Definite integral from 0 to ``variable``.

    On polynomials that vanish at the origin this is a right inverse of
    differentiation, and it is one generator of the calculus form of the
    Toeplitz algebra.

    Parameters
    ----------
    expr : sympy expression
        Integrand.
    variable : sympy symbol
        Both the upper limit and the variable of integration.

    Returns
    -------
    sympy.Expr
    """
    return sp.integrate(expr, (variable, 0, variable))


def evaluate_at_zero(expr, variable):
    """Value at the origin.

    Parameters
    ----------
    expr : sympy expression
        Expression.
    variable : sympy symbol
        Coordinate set to 0.

    Returns
    -------
    sympy.Expr
        An integer when the value is an integer.
    """
    value = expr.subs(variable, 0)
    if getattr(value, "is_integer", False):
        return sp.Integer(value)
    return value


def exponential_monomial(n, variable):
    """Basis vector ``x^n / n!``.

    Differentiation lowers the index and integration from 0 raises it.

    Parameters
    ----------
    n : int
        Nonnegative degree.
    variable : sympy symbol
        Coordinate.

    Returns
    -------
    sympy.Expr
    """
    return variable**n / sp.factorial(n)


def pauli_matrices():
    """Pauli matrices ``s1``, ``s2`` with ``s1**2 = s2**2 = 1`` and ``s1 s2 = -s2 s1``.

    Together with ``1`` and ``s1 s2`` they are a basis of ``M(2)``.
    ``s2`` is ``[[0, -I], [I, 0]]``.

    Returns
    -------
    tuple of sympy.Matrix
        ``(s1, s2)``.
    """
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    return s1, s2


def pauli_basis_rank():
    """Rank of ``{I, s1, s2, s1 s2}`` inside ``M(2)``.

    Returns
    -------
    int
        4 when the four matrices are a basis.
    """
    s1, s2 = pauli_matrices()
    basis = [sp.eye(2), s1, s2, s1 * s2]
    matrix = sp.Matrix([list(item.reshape(1, 4)) for item in basis])
    return int(matrix.rank())


def casimir_commutator():
    """``[Y^2, X] + [Z^2, X]`` after the ``so(3)`` relations.

    With ``[Y, X] = -Z`` and ``[Z, X] = Y`` one has
    ``[Y^2, X] = -(YZ + ZY)`` and ``[Z^2, X] = YZ + ZY``, so the sum is 0.
    That is ``[X^2 + Y^2 + Z^2, X] = 0``. The calculation expands commutators
    and does not use a matrix representation.

    Returns
    -------
    sympy.Expr
        The expanded sum, which is 0.
    """
    y, z = sp.symbols("Y Z", commutative=False)
    return sp.expand(-(y * z + z * y) + (z * y + y * z))


def derivation_obstruction():
    """Image of the canonical relation under ``D(x) = x``, ``D(d) = d``.

    Leibniz gives ``D(d x - x d - 1) = 2 (d x - x d) = 2 (d x - x d - 1) + 2``.
    The constant 2 is not in the relation ideal, so this derivation of the
    free algebra does not descend to the Weyl algebra.

    Returns
    -------
    value : sympy.Expr
        ``D`` applied to ``d x - x d - 1``.
    relation : sympy.Expr
        ``d x - x d - 1``.
    """
    d_symbol, x_symbol = sp.symbols("d_ x_", commutative=False)
    value = sp.expand(
        d_symbol * x_symbol + d_symbol * x_symbol - x_symbol * d_symbol - x_symbol * d_symbol
    )
    relation = sp.expand(d_symbol * x_symbol - x_symbol * d_symbol - 1)
    return value, relation


def central_charge(deformation=None):
    """Central value ``nu = -I*hbar``.

    Then ``hbar = I*nu``, and ``U(h) / (Z - nu)`` is the Weyl algebra with
    ``[u, v] = nu``.

    Parameters
    ----------
    deformation : sympy expression, optional
        ``hbar``. Default is a symbol named ``hbar``.

    Returns
    -------
    sympy.Expr
        ``-I*hbar``.
    """
    hh = sp.symbols("hbar") if deformation is None else deformation
    return -sp.I * hh


def hbar_leibniz_square(expr, variable, deformation):
    """``d^2(x^2 f)`` minus the normal-ordered operator, with ``[d, x] = hbar``.

    The operator ``d`` acts as ``hbar * d/dx``. The identity is
    ``d^2 x^2 = x^2 d^2 + 4 hbar x d + 2 hbar^2``.

    Parameters
    ----------
    expr : sympy expression
        Test function of ``variable``.
    variable : sympy symbol
        Coordinate.
    deformation : sympy expression
        ``hbar``.

    Returns
    -------
    sympy.Expr
        Difference, which is zero.
    """
    h = deformation
    left = h**2 * sp.diff(variable**2 * expr, variable, 2)
    right = (
        variable**2 * h**2 * sp.diff(expr, variable, 2)
        + 4 * h * variable * h * sp.diff(expr, variable)
        + 2 * h**2 * expr
    )
    return sp.expand(left - right)
