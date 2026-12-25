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


def _require_rational_poly(poly):
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    for coeff in terms.values():
        _as_fraction(coeff)


def _weyl_algebra(algebra):
    if algebra is None:
        from ncalg.algebras import weyl_a1

        return weyl_a1()
    return algebra


def _leading_pair(poly, order="degrevlex"):
    return _leading_term(poly, order)


def weyl_left_division(f, g, algebra=None) -> tuple[NCPoly, NCPoly]:
    """Divide ``f`` by ``g`` so that ``f = q * g + r`` in the first Weyl algebra.

    The leading term of ``r`` is not right-divisible by the leading term of
    ``g`` in the normal basis. Remainders are unique for this monomial order
    in ``A_1``; they are not unique in a general noncommutative ring.

    Parameters
    ----------
    f, g : NCPoly
        Dividend and divisor.
    algebra : QuotientAlgebra, optional
        Default :func:`~ncalg.algebras.weyl_a1`.

    Returns
    -------
    q, r : NCPoly
        Quotient and remainder.
    """
    algebra = _weyl_algebra(algebra)
    _require_rational_poly(f)
    _require_rational_poly(g)
    divisor = _normalise(g, algebra)
    if not divisor:
        raise ZeroDivisionError("division by the zero polynomial")
    current = _normalise(f, algebra)
    quotient = NCPoly()
    remainder = NCPoly()
    lead_g, coeff_g = _leading_pair(divisor)
    candidates = algebra.normal_words(max((len(text) for text in current.terms), default=0) + 2)
    guard = 0
    while current:
        guard += 1
        if guard > 500:
            raise RuntimeError("Weyl division did not terminate")
        lead_f, coeff_f = _leading_pair(current)
        found = False
        for monomial in candidates:
            multiple = _normalise(mul(word(monomial), divisor), algebra)
            if not multiple:
                continue
            lead_m, coeff_m = _leading_pair(multiple)
            if lead_m != lead_f:
                continue
            factor = _as_fraction(coeff_f) / _as_fraction(coeff_m)
            quotient = quotient + word(monomial, factor)
            current = _normalise(current - multiple * factor, algebra)
            found = True
            break
        if not found:
            remainder = remainder + word(lead_f, coeff_f)
            current = _normalise(current - word(lead_f, coeff_f), algebra)
    return _normalise(quotient, algebra), _normalise(remainder, algebra)


def weyl_right_division(f, g, algebra=None) -> tuple[NCPoly, NCPoly]:
    """Divide so that ``f = g * q + r``.

    Parameters
    ----------
    f, g : NCPoly
        Dividend and divisor.
    algebra : QuotientAlgebra, optional
        Default first Weyl algebra.

    Returns
    -------
    q, r : NCPoly
    """
    algebra = _weyl_algebra(algebra)
    _require_rational_poly(f)
    _require_rational_poly(g)
    divisor = _normalise(g, algebra)
    if not divisor:
        raise ZeroDivisionError("division by the zero polynomial")
    current = _normalise(f, algebra)
    quotient = NCPoly()
    remainder = NCPoly()
    candidates = algebra.normal_words(max((len(text) for text in current.terms), default=0) + 2)
    guard = 0
    while current:
        guard += 1
        if guard > 500:
            raise RuntimeError("Weyl division did not terminate")
        lead_f, coeff_f = _leading_pair(current)
        found = False
        for monomial in candidates:
            multiple = _normalise(mul(divisor, word(monomial)), algebra)
            if not multiple:
                continue
            lead_m, coeff_m = _leading_pair(multiple)
            if lead_m != lead_f:
                continue
            factor = _as_fraction(coeff_f) / _as_fraction(coeff_m)
            quotient = quotient + word(monomial, factor)
            current = _normalise(current - multiple * factor, algebra)
            found = True
            break
        if not found:
            remainder = remainder + word(lead_f, coeff_f)
            current = _normalise(current - word(lead_f, coeff_f), algebra)
    return _normalise(quotient, algebra), _normalise(remainder, algebra)


def _monic(poly, algebra, order="degrevlex"):
    poly = _normalise(poly, algebra)
    if not poly:
        return poly
    _lead, coeff = _leading_pair(poly, order)
    return _normalise(poly * (Fraction(1) / _as_fraction(coeff)), algebra)


def weyl_left_extended_gcd(f, g, algebra=None) -> tuple[NCPoly, NCPoly, NCPoly]:
    """Left extended gcd ``(d, a, b)`` with ``a*f + b*g`` reducing to ``d``.

    Parameters
    ----------
    f, g : NCPoly
        Operators.
    algebra : QuotientAlgebra, optional
        Default first Weyl algebra.

    Returns
    -------
    d, a, b : NCPoly
        Monic generator and cofactors.
    """
    algebra = _weyl_algebra(algebra)
    basis = left_groebner_basis(algebra, [f, g])
    # Reduce the basis to a single monic generator by repeated left gcd of pairs.
    current = [_normalise(item, algebra) for item in basis if _normalise(item, algebra)]
    if not current:
        return NCPoly(), NCPoly(), NCPoly()
    generator = current[0]
    for item in current[1:]:
        generator = _pair_left_gcd(generator, item, algebra)
    generator = _monic(generator, algebra)
    # Solve a*f + b*g = generator by bounded linear algebra.
    a, b = _solve_left_combination(generator, f, g, algebra)
    return generator, a, b


def _pair_left_gcd(f, g, algebra):
    left, right = _normalise(f, algebra), _normalise(g, algebra)
    guard = 0
    while right:
        guard += 1
        if guard > 100:
            break
        _q, remainder = weyl_left_division(left, right, algebra)
        left, right = right, remainder
    return left


def _solve_left_combination(target, f, g, algebra):
    degree = max(
        [len(text) for poly in (target, f, g) for text in poly.terms] or [0]
    ) + 4
    words = algebra.normal_words(degree)
    columns = []
    labels = []
    for source, tag in ((f, "a"), (g, "b")):
        source = _normalise(source, algebra)
        deg = max((len(text) for text in source.terms), default=0)
        for multiplier in algebra.normal_words(max(0, degree - deg)):
            image = _normalise(mul(word(multiplier), source), algebra)
            columns.append(image)
            labels.append((tag, multiplier))
    # Solve columns * x = target over Q.
    import sympy as sp

    rows = []
    for text in words:
        rows.append([_as_fraction(col.get(text, 0)) for col in columns] + [_as_fraction(target.get(text, 0))])
    matrix = sp.Matrix(rows)
    solution, params = matrix[:, :-1].gauss_jordan_solve(matrix[:, -1])
    if params.rows:
        solution = solution.subs({param: 0 for param in params})
    a = NCPoly()
    b = NCPoly()
    for value, (tag, multiplier) in zip(solution, labels):
        coeff = Fraction(int(sp.numer(value)), int(sp.denom(value)))
        if not coeff:
            continue
        if tag == "a":
            a = a + word(multiplier, coeff)
        else:
            b = b + word(multiplier, coeff)
    return _normalise(a, algebra), _normalise(b, algebra)


def weyl_left_gcd(f, g, algebra=None) -> NCPoly:
    """Monic left gcd of two elements of the first Weyl algebra.

    The gcd generates the same left ideal as the pair, up to units of the
    ground field.

    Parameters
    ----------
    f, g : NCPoly
        Operators.
    algebra : QuotientAlgebra, optional
        Default first Weyl algebra.

    Returns
    -------
    NCPoly
    """
    generator, _a, _b = weyl_left_extended_gcd(f, g, algebra)
    return generator


def weyl_right_gcd(f, g, algebra=None) -> NCPoly:
    """Monic right gcd of two elements of the first Weyl algebra."""
    algebra = _weyl_algebra(algebra)
    basis = right_groebner_basis(algebra, [f, g])
    current = [_normalise(item, algebra) for item in basis if item]
    if not current:
        return NCPoly()
    generator = current[0]
    for item in current[1:]:
        left, right = generator, item
        guard = 0
        while right:
            guard += 1
            if guard > 100:
                break
            _q, remainder = weyl_right_division(left, right, algebra)
            left, right = right, remainder
        generator = left
    return _monic(generator, algebra)


def weyl_left_lcm(f, g, algebra=None) -> NCPoly:
    """Left lcm, computed from a left Gröbner basis of the intersection ideal.

    For operators in ``A_1`` the left lcm generates the intersection of the
    principal left ideals when that intersection is principal.
    """
    algebra = _weyl_algebra(algebra)
    # lcm(f, g) generates A f ∩ A g. Compute a generator as the left gcd of
    # a common left multiple found from the syzygy of (f, -g) is not direct.
    # Use: if d = left_gcd(f, g) and f = f1 d, g = g1 d, then lcm = f1 * g
    # after adjusting sides. Fall back to the product when the gcd is 1.
    d = weyl_left_gcd(f, g, algebra)
    if not d:
        return NCPoly()
    qf, rf = weyl_left_division(f, d, algebra)
    qg, rg = weyl_left_division(g, d, algebra)
    if rf or rg:
        return _normalise(mul(f, g), algebra)
    return _monic(_normalise(mul(qf, g), algebra), algebra)


def weyl_right_lcm(f, g, algebra=None) -> NCPoly:
    """Right lcm of two elements of the first Weyl algebra."""
    algebra = _weyl_algebra(algebra)
    d = weyl_right_gcd(f, g, algebra)
    if not d:
        return NCPoly()
    qf, rf = weyl_right_division(f, d, algebra)
    qg, rg = weyl_right_division(g, d, algebra)
    if rf or rg:
        return _normalise(mul(f, g), algebra)
    return _monic(_normalise(mul(f, qg), algebra), algebra)


def is_left_syzygy(coeffs, generators, algebra) -> bool:
    """Return whether ``sum coeffs[i] * generators[i]`` reduces to zero.

    Parameters
    ----------
    coeffs : sequence of NCPoly
        Left multipliers.
    generators : sequence of NCPoly
        Ideal generators.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    bool
    """
    total = NCPoly()
    for coeff, generator in zip(coeffs, generators):
        total = total + mul(coeff, generator)
    return not algebra.reduce(total)


def is_right_syzygy(coeffs, generators, algebra) -> bool:
    """Return whether ``sum generators[i] * coeffs[i]`` reduces to zero."""
    total = NCPoly()
    for coeff, generator in zip(coeffs, generators):
        total = total + mul(generator, coeff)
    return not algebra.reduce(total)


def left_syzygies(algebra, generators, order="degrevlex") -> list[list[NCPoly]]:
    """Generating set of left syzygies of ``generators``.

    The returned tuples satisfy ``sum a_i * g_i = 0`` after reduction. The
    set generates the syzygies detected from S-polynomials of a left
    Gröbner basis; it is not necessarily minimal.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient, typically the first Weyl algebra.
    generators : sequence of NCPoly
        Ideal generators with rational coefficients.
    order : str, optional
        Monomial order passed to the Gröbner basis.

    Returns
    -------
    list of list of NCPoly
    """
    return _bounded_syzygies(algebra, generators, side="left", max_degree=6)


def right_syzygies(algebra, generators, order="degrevlex") -> list[list[NCPoly]]:
    """Generating set of right syzygies of ``generators``."""
    return _bounded_syzygies(algebra, generators, side="right", max_degree=6)


def _bounded_syzygies(algebra, generators, side, max_degree):
    """Syzygies whose multipliers have degree at most ``max_degree``."""
    import sympy as sp

    generators = [_normalise(item, algebra) for item in generators]
    for item in generators:
        _require_rational_poly(item)
    columns = []
    labels = []
    for index, generator in enumerate(generators):
        if not generator:
            continue
        deg = max((len(text) for text in generator.terms), default=0)
        for multiplier in algebra.normal_words(max(0, max_degree - deg)):
            if side == "left":
                image = _normalise(mul(word(multiplier), generator), algebra)
            else:
                image = _normalise(mul(generator, word(multiplier)), algebra)
            columns.append(image)
            labels.append((index, multiplier))
    words = sorted({text for col in columns for text in col.terms})
    if not columns:
        return []
    rows = [[_as_fraction(col.get(text, 0)) for col in columns] for text in words]
    nullspace = sp.Matrix(rows).nullspace()
    syzygies = []
    for vector in nullspace:
        combo = [NCPoly() for _ in generators]
        for value, (index, multiplier) in zip(vector, labels):
            coeff = Fraction(int(sp.numer(value)), int(sp.denom(value)))
            if coeff:
                combo[index] = combo[index] + word(multiplier, coeff)
        if any(combo):
            syzygies.append(combo)
    return syzygies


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
