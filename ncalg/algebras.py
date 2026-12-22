"""Quotients of the free algebra: Weyl, Heisenberg, Toeplitz, contact Weyl.

Each constructor returns a :class:`~ncalg.rewrite.QuotientAlgebra` whose
rewriting rules are the defining relations, oriented toward a normal order.
"""

from __future__ import annotations

from ncalg.rewrite import QuotientAlgebra, Rewriter


def weyl_a1(x="x", d="d"):
    """First Weyl algebra ``A_1 = T(span{x, d}) / (d x - x d - 1)``.

    Normal order puts ``x`` left of ``d``. The rule is ``d x -> x d + 1``,
    so ``[d, x] = 1``.

    Parameters
    ----------
    x, d : str, optional
        One-character names of the generators. Defaults are ``"x"`` and ``"d"``.

    Returns
    -------
    QuotientAlgebra
    """
    rules = {d + x: {x + d: 1, "": 1}}
    return QuotientAlgebra(Rewriter(rules), x + d, "A1")


def heisenberg(x="X", y="Y", z="Z"):
    """Universal enveloping algebra of the Heisenberg Lie algebra.

    Relations ``[X, Y] = Z`` and ``[Z, X] = [Z, Y] = 0``, written as the
    PBW rules ``Y X -> X Y - Z``, ``Z X -> X Z``, ``Z Y -> Y Z``.
    Normal words are ``X^i Y^j Z^k``.

    Parameters
    ----------
    x, y, z : str, optional
        One-character names. Defaults ``"X"``, ``"Y"``, ``"Z"``. The
        characters must satisfy ``x < y < z`` so that the rules decrease the
        monomial order used here.

    Returns
    -------
    QuotientAlgebra
    """
    rules = {
        y + x: {x + y: 1, z: -1},
        z + x: {x + z: 1},
        z + y: {y + z: 1},
    }
    return QuotientAlgebra(Rewriter(rules), x + y + z, "U(h)")


def toeplitz(x="x", y="y"):
    """Jacobson–Toeplitz algebra ``k<x, y | x y = 1>``.

    Normal words are ``y^i x^j``. The relation says that ``y`` is a right
    inverse of ``x`` and ``x`` is a left inverse of ``y``.

    Parameters
    ----------
    x, y : str, optional
        One-character names. Defaults ``"x"`` and ``"y"``.

    Returns
    -------
    QuotientAlgebra
    """
    return QuotientAlgebra(Rewriter({x + y: {"": 1}}), x + y, "Toeplitz")


def contact_weyl(nu="n", x="x", d="d"):
    """Homogenised Weyl algebra ``[d, x] = nu`` with ``nu`` central.

    This is the algebraic contact Weyl algebra in one degree of freedom.
    The rules assume the character order ``nu < x < d``.

    Parameters
    ----------
    nu, x, d : str, optional
        One-character names. Defaults ``"n"``, ``"x"``, ``"d"``.

    Returns
    -------
    QuotientAlgebra
    """
    rules = {
        x + nu: {nu + x: 1},
        d + nu: {nu + d: 1},
        d + x: {x + d: 1, nu: 1},
    }
    return QuotientAlgebra(Rewriter(rules), nu + x + d, "contact")


def symplectic_weyl(letters, omega):
    """Weyl algebra ``T(V) / (v u - u v - omega(v, u))``.

    Generators are the characters of ``letters``, in increasing character
    order as the PBW order. For ``u > v`` the rule is
    ``u v -> v u + omega(u, v)``. ``omega`` is alternating: a stored pair
    ``(u, v) -> c`` also contributes ``omega(v, u) = -c``.

    The four-letter case ``letters="abce"`` with
    ``omega={("c","a"): 1, ("e","b"): 1}`` is the second Weyl algebra ``A_2``.

    Parameters
    ----------
    letters : str
        Generators in increasing order, one character each.
    omega : dict of tuple of str to coefficient
        Values of the symplectic form on pairs. Missing pairs are zero.
        Entries may be rational or symbolic, as for
        :class:`~ncalg.poly.NCPoly` coefficients.

    Returns
    -------
    QuotientAlgebra
    """

    def form(left, right):
        if (left, right) in omega:
            return omega[(left, right)]
        if (right, left) in omega:
            return -omega[(right, left)]
        return 0

    rules = {}
    for left in letters:
        for right in letters:
            if left > right:
                rhs = {right + left: 1}
                value = form(left, right)
                if value:
                    rhs[""] = value
                rules[left + right] = rhs
    return QuotientAlgebra(Rewriter(rules), letters, "T(V)/I(omega)")


def laurent(x="x", y="y"):
    """Laurent polynomials, presented by ``x y = y x = 1``.

    Both overlaps resolve, and normal words are powers of ``x`` or of ``y``.

    Parameters
    ----------
    x, y : str, optional
        One-character names. Defaults ``"x"`` and ``"y"``.

    Returns
    -------
    QuotientAlgebra
    """
    rules = {x + y: {"": 1}, y + x: {"": 1}}
    return QuotientAlgebra(Rewriter(rules), x + y, "Laurent")


def diamond_failure(x="x", y="y", z="z"):
    """Inconfluent system ``x y -> 0``, ``y z -> 1``.

    The overlap ``x y z`` reduces to 0 along ``x y`` and to ``x`` along
    ``y z``. Adding the rule ``x -> 0`` restores confluence.

    Parameters
    ----------
    x, y, z : str, optional
        One-character names. Defaults ``"x"``, ``"y"``, ``"z"``.

    Returns
    -------
    QuotientAlgebra
    """
    rules = {x + y: {}, y + z: {"": 1}}
    return QuotientAlgebra(Rewriter(rules), x + y + z, "diamond-failure")


def toeplitz_idempotent(x="x", y="y"):
    """Idempotent ``e = 1 - y x`` in the Toeplitz algebra.

    In the shift model, ``e`` projects onto the vacuum line. The polynomial
    returned here is unreduced; reduce it in :func:`toeplitz` before comparing
    normal forms.

    Parameters
    ----------
    x, y : str, optional
        Generator names, matching :func:`toeplitz`.

    Returns
    -------
    NCPoly
    """
    from ncalg.poly import word

    return word("") - word(y + x)


def toeplitz_matrix_unit(i, j, x="x", y="y"):
    """Matrix unit ``E_{ij} = y^i (1 - y x) x^j``, unreduced.

    After reduction in :func:`toeplitz`, ``E_{ij} E_{kl} = delta_{jk} E_{il}``.

    Parameters
    ----------
    i, j : int
        Nonnegative indices.
    x, y : str, optional
        Generator names.

    Returns
    -------
    NCPoly
    """
    from ncalg.poly import word

    return word(y * i) * toeplitz_idempotent(x, y) * word(x * j)
