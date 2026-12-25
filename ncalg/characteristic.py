"""Characteristic ideals and Bernstein data of Weyl left ideals."""

from __future__ import annotations

import sympy as sp

from ncalg.ideals import left_groebner_basis
from ncalg.poly import NCPoly


def _weyl_pairs(algebra):
    """Return ``(multipliers, derivatives)`` for ``A_1`` or a small ``A_n``."""
    letters = list(algebra.alphabet)
    if len(letters) == 2:
        # Historical A_1 order is the constructor order, usually x then d.
        # Prefer the letters named x and d when present.
        display = getattr(algebra, "display_alphabet", None)
        names = list(display.names) if display is not None else letters
        if set(names) >= {"x", "d"} or set(letters) >= {"x", "d"}:
            x = "x" if "x" in letters else letters[0]
            d = "d" if "d" in letters else letters[1]
            return [x], [d]
        return [letters[0]], [letters[1]]
    if len(letters) % 2 == 0:
        half = len(letters) // 2
        return letters[:half], letters[half:]
    raise ValueError("characteristic ideals are implemented for Weyl algebras")


def _exponents(text, letters):
    return tuple(text.count(letter) for letter in letters)


def principal_symbol(poly, algebra, filtration="order") -> sp.Expr:
    """Leading homogeneous symbol of a Weyl operator.

    The symbol of the multiplier ``x`` is the commutative variable ``x``,
    and the symbol of ``d`` is the dual variable ``xi``. In the order
    filtration the degree of ``x^i d^j`` is ``j``. In the Bernstein
    filtration the degree is ``i + j``.

    Parameters
    ----------
    poly : NCPoly
        Operator, reduced to normal order by the caller if needed.
    algebra : QuotientAlgebra
        Weyl algebra.
    filtration : str, optional
        ``"order"`` or ``"bernstein"``.

    Returns
    -------
    sympy.Expr
    """
    if filtration not in {"order", "bernstein"}:
        raise ValueError("filtration must be 'order' or 'bernstein'")
    poly = algebra.reduce(poly)
    if not poly:
        return sp.Integer(0)
    multipliers, derivatives = _weyl_pairs(algebra)
    letters = multipliers + derivatives
    symbols = {}
    for letter in multipliers:
        symbols[letter] = sp.symbols(letter if len(letter) == 1 else letter)
    for index, letter in enumerate(derivatives):
        symbols[letter] = sp.symbols("xi" if len(derivatives) == 1 else f"xi{index + 1}")

    def degree_of(text):
        if filtration == "order":
            return sum(text.count(letter) for letter in derivatives)
        return len(text)

    top = max(degree_of(text) for text in poly.terms)
    expr = sp.Integer(0)
    for text, coeff in poly.terms.items():
        if degree_of(text) != top:
            continue
        term = sp.Rational(coeff.numerator, coeff.denominator) if hasattr(coeff, "numerator") else sp.sympify(coeff)
        for letter in letters:
            term *= symbols[letter] ** text.count(letter)
        expr += term
    return sp.expand(expr)


def _symbol_variables(algebra):
    multipliers, derivatives = _weyl_pairs(algebra)
    variables = [sp.symbols(letter) for letter in multipliers]
    if len(derivatives) == 1:
        variables.append(sp.symbols("xi"))
    else:
        variables.extend(sp.symbols(f"xi{index + 1}") for index in range(len(derivatives)))
    return variables


def characteristic_ideal(algebra, generators, filtration="order") -> list[sp.Expr]:
    """Commutative Gröbner basis of the ideal of leading symbols.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Weyl algebra.
    generators : sequence of NCPoly
        Left-ideal generators.
    filtration : str, optional
        Filtration used for principal symbols.

    Returns
    -------
    list of sympy.Expr
        Gröbner basis of the characteristic ideal.
    """
    basis = left_groebner_basis(algebra, generators)
    symbols = [principal_symbol(item, algebra, filtration) for item in basis]
    symbols = [item for item in symbols if item != 0]
    variables = _symbol_variables(algebra)
    if not symbols:
        return [sp.Integer(0)]
    groebner = sp.groebner(symbols, *variables, order="grevlex")
    return [sp.expand(poly.as_expr()) for poly in groebner.polys]


def _is_zero_module(algebra, generators) -> bool:
    basis = left_groebner_basis(algebra, generators)
    return any(algebra.reduce(item) == NCPoly({"": 1}) or (
        len(item.terms) == 1 and "" in item.terms
    ) for item in basis)


def characteristic_dimension(algebra, generators, filtration="order") -> int:
    """Dimension of the characteristic variety.

    The zero module, whose left ideal contains 1, has dimension 0.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Weyl algebra.
    generators : sequence of NCPoly
        Left-ideal generators.
    filtration : str, optional
        Filtration.

    Returns
    -------
    int
    """
    if _is_zero_module(algebra, generators):
        return 0
    ideal = characteristic_ideal(algebra, generators, filtration)
    variables = _symbol_variables(algebra)
    if ideal == [sp.Integer(1)] or any(item == 1 for item in ideal):
        return 0
    # Dimension from the Gröbner basis: size of a maximal independent set.
    leading = []
    for item in ideal:
        poly = sp.Poly(item, *variables)
        leading.append(poly.LM(order=sp.grevlex).exponents)
    n = len(variables)
    best = 0
    from itertools import combinations

    for size in range(n, -1, -1):
        for chosen in combinations(range(n), size):
            independent = True
            for exponents in leading:
                if all(exponents[i] == 0 for i in range(n) if i not in chosen) and any(
                    exponents[i] > 0 for i in chosen
                ):
                    # leading monomial involves only chosen variables
                    if all(exponents[i] == 0 for i in range(n) if i not in chosen):
                        independent = False
                        break
            if independent:
                return size
        if best:
            break
    return 0


def bernstein_inequality_holds(algebra, generators) -> bool:
    """Return whether Bernstein's inequality holds for the left ideal.

    The zero module is reported as satisfying the inequality vacuously.
    Otherwise the characteristic dimension must be at least the number of
    Weyl pairs.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Weyl algebra.
    generators : sequence of NCPoly
        Left-ideal generators.

    Returns
    -------
    bool
    """
    if _is_zero_module(algebra, generators):
        return True
    multipliers, _derivatives = _weyl_pairs(algebra)
    return characteristic_dimension(algebra, generators) >= len(multipliers)
