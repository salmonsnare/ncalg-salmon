"""One-sided Groebner bases and ideal membership in filtered quotients.

Elements are written in the normal basis of the quotient. Leading monomials
are compared by total degree and then by a degree-reverse-lexicographic
order. Left and right S-polynomials are reduced in the quotient. A
Macaulay-style linear algebra test checks membership up to a degree bound.
"""

from __future__ import annotations

from fractions import Fraction

from ncalg.poly import NCPoly, _as_coeff, mul, word


def _normalise(poly, algebra):
    return algebra.reduce(poly)


def _monomial_key(text, order):
    if order not in {"degrevlex", "deglex"}:
        raise ValueError("order must be 'degrevlex' or 'deglex'")
    if order == "deglex":
        return (len(text), text)
    return (len(text), tuple(-ord(ch) for ch in reversed(text)))


def _leading_term(poly, order):
    if not poly.terms:
        return None, Fraction(0)
    text = max(poly.terms, key=lambda item: _monomial_key(item, order))
    return text, poly.terms[text]


def _exponents(text, algebra):
    return tuple(text.count(letter) for letter in algebra.alphabet)


def _divides_left(lead_g, lead_f, algebra):
    return all(a <= b for a, b in zip(_exponents(lead_g, algebra), _exponents(lead_f, algebra)))


def _quotient_monomial(lead_f, lead_g, algebra):
    pieces = []
    for letter, need, have in zip(
        algebra.alphabet, _exponents(lead_f, algebra), _exponents(lead_g, algebra)
    ):
        pieces.append(letter * (need - have))
    return "".join(pieces)


def _lcm_monomial(left, right, algebra):
    pieces = []
    for letter, a, b in zip(algebra.alphabet, _exponents(left, algebra), _exponents(right, algebra)):
        pieces.append(letter * max(a, b))
    return "".join(pieces)


def _as_fraction(value):
    coeff = _as_coeff(value)
    if isinstance(coeff, Fraction):
        return coeff
    raise TypeError("ideal computations require rational coefficients")


def reduce_left(poly, basis, algebra, order="degrevlex") -> NCPoly:
    """Reduce ``poly`` by left multiples of a left Groebner basis.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    basis : sequence of NCPoly
        Left Groebner basis in normal form.
    algebra : QuotientAlgebra
        Quotient.
    order : str, optional
        Monomial order.

    Returns
    -------
    NCPoly
        Remainder.
    """
    current = _normalise(poly, algebra)
    basis_nf = [_normalise(item, algebra) for item in basis if _normalise(item, algebra)]
    remainder = NCPoly()
    while current:
        lead, coeff = _leading_term(current, order)
        reduced = False
        for generator in basis_nf:
            lead_g, coeff_g = _leading_term(generator, order)
            if lead_g is None or not _divides_left(lead_g, lead, algebra):
                continue
            multiplier = _quotient_monomial(lead, lead_g, algebra)
            multiple = _normalise(mul(word(multiplier), generator), algebra)
            lead_m, coeff_m = _leading_term(multiple, order)
            if lead_m != lead:
                continue
            factor = _as_fraction(coeff) / _as_fraction(coeff_m)
            current = _normalise(current - multiple * factor, algebra)
            reduced = True
            break
        if not reduced:
            remainder = remainder + word(lead, coeff)
            current = _normalise(current - word(lead, coeff), algebra)
    return _normalise(remainder, algebra)


def reduce_right(poly, basis, algebra, order="degrevlex") -> NCPoly:
    """Reduce ``poly`` by right multiples of a right Groebner basis.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    basis : sequence of NCPoly
        Right Groebner basis.
    algebra : QuotientAlgebra
        Quotient.
    order : str, optional
        Monomial order.

    Returns
    -------
    NCPoly
    """
    current = _normalise(poly, algebra)
    basis_nf = [_normalise(item, algebra) for item in basis if _normalise(item, algebra)]
    remainder = NCPoly()
    while current:
        lead, coeff = _leading_term(current, order)
        reduced = False
        for generator in basis_nf:
            lead_g, coeff_g = _leading_term(generator, order)
            if lead_g is None or not _divides_left(lead_g, lead, algebra):
                continue
            multiplier = _quotient_monomial(lead, lead_g, algebra)
            multiple = _normalise(mul(generator, word(multiplier)), algebra)
            lead_m, coeff_m = _leading_term(multiple, order)
            if lead_m != lead:
                continue
            factor = _as_fraction(coeff) / _as_fraction(coeff_m)
            current = _normalise(current - multiple * factor, algebra)
            reduced = True
            break
        if not reduced:
            remainder = remainder + word(lead, coeff)
            current = _normalise(current - word(lead, coeff), algebra)
    return _normalise(remainder, algebra)


def _s_polynomial_left(left, right, algebra, order):
    lead_l, coeff_l = _leading_term(left, order)
    lead_r, coeff_r = _leading_term(right, order)
    lcm = _lcm_monomial(lead_l, lead_r, algebra)
    mult_l = _quotient_monomial(lcm, lead_l, algebra)
    mult_r = _quotient_monomial(lcm, lead_r, algebra)
    return _normalise(
        mul(word(mult_l), left) * _as_fraction(coeff_r)
        - mul(word(mult_r), right) * _as_fraction(coeff_l),
        algebra,
    )


def _s_polynomial_right(left, right, algebra, order):
    lead_l, coeff_l = _leading_term(left, order)
    lead_r, coeff_r = _leading_term(right, order)
    lcm = _lcm_monomial(lead_l, lead_r, algebra)
    mult_l = _quotient_monomial(lcm, lead_l, algebra)
    mult_r = _quotient_monomial(lcm, lead_r, algebra)
    return _normalise(
        mul(left, word(mult_l)) * _as_fraction(coeff_r)
        - mul(right, word(mult_r)) * _as_fraction(coeff_l),
        algebra,
    )


def left_groebner_basis(algebra, generators, order="degrevlex", max_degree=None) -> list[NCPoly]:
    """Left Groebner basis of the left ideal generated by ``generators``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient, typically :func:`~ncalg.algebras.weyl_a1`.
    generators : sequence of NCPoly
        Ideal generators.
    order : str, optional
        Monomial order. Default ``"degrevlex"``.
    max_degree : int, optional
        If given, discard S-polynomials whose normal form has larger degree.

    Returns
    -------
    list of NCPoly
    """
    basis = [_normalise(item, algebra) for item in generators]
    basis = [item for item in basis if item]
    pairs = [(i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))]
    while pairs:
        i, j = pairs.pop()
        spol = _s_polynomial_left(basis[i], basis[j], algebra, order)
        remainder = reduce_left(spol, basis, algebra, order)
        if not remainder:
            continue
        if max_degree is not None and max(len(text) for text in remainder.terms) > max_degree:
            continue
        basis.append(remainder)
        new_index = len(basis) - 1
        pairs.extend((k, new_index) for k in range(new_index))
    return basis


def right_groebner_basis(algebra, generators, order="degrevlex", max_degree=None) -> list[NCPoly]:
    """Right Groebner basis of the right ideal generated by ``generators``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    generators : sequence of NCPoly
        Ideal generators.
    order : str, optional
        Monomial order.
    max_degree : int, optional
        Optional degree cutoff for new S-polynomials.

    Returns
    -------
    list of NCPoly
    """
    basis = [_normalise(item, algebra) for item in generators]
    basis = [item for item in basis if item]
    pairs = [(i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))]
    while pairs:
        i, j = pairs.pop()
        spol = _s_polynomial_right(basis[i], basis[j], algebra, order)
        remainder = reduce_right(spol, basis, algebra, order)
        if not remainder:
            continue
        if max_degree is not None and max(len(text) for text in remainder.terms) > max_degree:
            continue
        basis.append(remainder)
        new_index = len(basis) - 1
        pairs.extend((k, new_index) for k in range(new_index))
    return basis


def in_left_ideal(poly, basis, algebra) -> bool:
    """Return whether ``poly`` reduces to zero by the left basis.

    Parameters
    ----------
    poly : NCPoly or dict
        Candidate.
    basis : sequence of NCPoly
        Left Groebner basis.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    bool
    """
    return not reduce_left(poly, basis, algebra)


def in_right_ideal(poly, basis, algebra) -> bool:
    """Return whether ``poly`` reduces to zero by the right basis.

    Parameters
    ----------
    poly : NCPoly or dict
        Candidate.
    basis : sequence of NCPoly
        Right Groebner basis.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    bool
    """
    return not reduce_right(poly, basis, algebra)


def macaulay_left_membership(poly, generators, algebra, max_degree) -> bool:
    """Bounded-degree left-ideal membership by linear algebra.

    Parameters
    ----------
    poly : NCPoly or dict
        Candidate of degree at most ``max_degree``.
    generators : sequence of NCPoly
        Ideal generators.
    algebra : QuotientAlgebra
        Quotient.
    max_degree : int
        Degree bound.

    Returns
    -------
    bool
    """
    words = algebra.normal_words(max_degree)
    columns = []
    for generator in generators:
        generator = _normalise(generator, algebra)
        degree_g = max((len(text) for text in generator.terms), default=0)
        for multiplier in algebra.normal_words(max_degree - degree_g):
            image = _normalise(mul(word(multiplier), generator), algebra)
            if image and max(len(text) for text in image.terms) <= max_degree:
                columns.append(image)
    target = _normalise(poly, algebra)
    # Solve columns * x = target by checking that adjoining target does not
    # increase rank.
    def rank(polys):
        if not polys:
            return 0
        rows = [[_as_fraction(item.get(text, 0)) for item in polys] for text in words]
        import sympy as sp

        return int(sp.Matrix(rows).rank())

    return rank(columns) == rank(columns + [target])


def macaulay_right_membership(poly, generators, algebra, max_degree) -> bool:
    """Bounded-degree right-ideal membership by linear algebra.

    Parameters
    ----------
    poly : NCPoly or dict
        Candidate.
    generators : sequence of NCPoly
        Ideal generators.
    algebra : QuotientAlgebra
        Quotient.
    max_degree : int
        Degree bound.

    Returns
    -------
    bool
    """
    words = algebra.normal_words(max_degree)
    columns = []
    for generator in generators:
        generator = _normalise(generator, algebra)
        degree_g = max((len(text) for text in generator.terms), default=0)
        for multiplier in algebra.normal_words(max_degree - degree_g):
            image = _normalise(mul(generator, word(multiplier)), algebra)
            if image and max(len(text) for text in image.terms) <= max_degree:
                columns.append(image)
    target = _normalise(poly, algebra)

    def rank(polys):
        if not polys:
            return 0
        rows = [[_as_fraction(item.get(text, 0)) for item in polys] for text in words]
        import sympy as sp

        return int(sp.Matrix(rows).rank())

    return rank(columns) == rank(columns + [target])
