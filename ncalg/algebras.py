"""Quotients of the free algebra: Weyl, Heisenberg, Toeplitz, contact Weyl.

Each constructor returns a :class:`~ncalg.rewrite.QuotientAlgebra` whose
rewriting rules are the defining relations, oriented toward a normal order.
Enveloping algebras, q-deformations, tensor products, Ore extensions, and
Clifford algebras are built from the same rewriting presentation.
"""

from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly, _as_coeff, _is_zero, add, mul, substitute, word
from ncalg.rewrite import QuotientAlgebra, Rewriter


def _display_pair(left, right):
    """Intern two generator names and return display alphabet and internal letters."""
    from ncalg.alphabet import Alphabet

    alphabet = Alphabet([left, right])
    return alphabet, alphabet.intern_name(left), alphabet.intern_name(right)


def weyl_a1(x: str = "x", d: str = "d") -> QuotientAlgebra:
    """First Weyl algebra ``A_1 = T(span{x, d}) / (d x - x d - 1)``.

    Normal order puts ``x`` left of ``d``. The rule is ``d x -> x d + 1``,
    so ``[d, x] = 1``.

    Parameters
    ----------
    x, d : str, optional
        Generator names. Defaults are ``"x"`` and ``"d"``. Names may be
        multi-character identifiers; one-character names keep the historical
        word encoding.

    Returns
    -------
    QuotientAlgebra
    """
    alphabet, x_i, d_i = _display_pair(x, d)
    rules = {d_i + x_i: {x_i + d_i: 1, "": 1}}
    display = None if alphabet.one_character else alphabet
    return QuotientAlgebra(Rewriter(rules), alphabet.internal_alphabet, "A1", display)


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
    return word(y * i) * toeplitz_idempotent(x, y) * word(x * j)


def _require_one_char(letter, what="generator"):
    if not isinstance(letter, str) or len(letter) != 1:
        raise ValueError(f"{what} must be a single character; got {letter!r}")


def _require_increasing_letters(letters):
    if not letters:
        raise ValueError("letters must be a nonempty string of generators")
    for ch in letters:
        _require_one_char(ch)
    if len(set(letters)) != len(letters):
        raise ValueError(f"letters must be distinct; got {letters!r}")
    if list(letters) != sorted(letters):
        raise ValueError(
            "letters must be in increasing character order; "
            f"got {letters!r}"
        )


def _as_poly(value):
    if isinstance(value, NCPoly):
        return value
    if isinstance(value, dict):
        return NCPoly(value)
    if isinstance(value, str):
        return word(value)
    return word("", value)


def _poly_terms(poly):
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    return {w: c for w, c in terms.items() if not _is_zero(_as_coeff(c))}


def _q_parameter(q):
    if isinstance(q, Fraction):
        value = q
    elif isinstance(q, int):
        value = Fraction(q)
    elif isinstance(q, sp.Basic):
        value = q
    else:
        try:
            value = Fraction(q)
        except (TypeError, ValueError):
            value = sp.sympify(q)
    if value == 0:
        raise ValueError("q must be nonzero")
    return value


def _lie_bracket_table(letters, brackets):
    table = {(a, a): NCPoly() for a in letters}
    for i, a in enumerate(letters):
        for b in letters[i + 1 :]:
            table[(b, a)] = NCPoly()
            table[(a, b)] = NCPoly()
    for key, value in brackets.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"bracket keys must be pairs of letters; got {key!r}")
        left, right = key
        if left not in letters or right not in letters:
            raise ValueError(f"bracket letters must belong to {letters!r}; got {key!r}")
        image = _as_poly(value)
        if left == right:
            if image:
                raise ValueError(f"[{left}, {left}] must be zero")
            continue
        if left > right:
            table[(left, right)] = image
            table[(right, left)] = -image
        else:
            table[(right, left)] = -image
            table[(left, right)] = image
    return table


def _bracket_linear(table, left, poly, letters):
    acc = NCPoly()
    for text, coeff in _poly_terms(poly).items():
        if len(text) != 1 or text not in letters:
            raise ValueError(
                "Jacobi check requires brackets in the span of the generators; "
                f"got {poly}"
            )
        acc = add(acc, table[(left, text)], coeff)
    return acc


def _check_jacobi(letters, table):
    for a in letters:
        for b in letters:
            for c in letters:
                total = NCPoly()
                total = add(total, _bracket_linear(table, a, table[(b, c)], letters))
                total = add(total, _bracket_linear(table, b, table[(c, a)], letters))
                total = add(total, _bracket_linear(table, c, table[(a, b)], letters))
                if total:
                    raise ValueError(
                        "bracket table violates the Jacobi identity on "
                        f"({a}, {b}, {c}): residual {total}"
                    )


def enveloping_algebra(letters, brackets, name=None, check_jacobi=True):
    """Universal enveloping algebra from Lie brackets of the generators.

    Letters must be in increasing character order. For ``a > b`` the PBW
    rule is ``a b -> b a + [a, b]``. Missing brackets are zero. A pair
    ``(b, a)`` with ``b < a`` is accepted and negated. When
    ``check_jacobi`` is true, the Jacobi identity is verified on the
    generators and a ``ValueError`` is raised if it fails.

    Parameters
    ----------
    letters : str
        Generators in increasing character order, one character each.
    brackets : dict of tuple of str to NCPoly or dict
        Values of ``[a, b]``. Keys may be written in either order.
    name : str, optional
        Short name of the quotient.
    check_jacobi : bool, optional
        When true (default), reject a table that violates Jacobi.

    Returns
    -------
    QuotientAlgebra
    """
    _require_increasing_letters(letters)
    table = _lie_bracket_table(letters, brackets)
    if check_jacobi:
        _check_jacobi(letters, table)
    rules = {}
    for i, left in enumerate(letters):
        for right in letters[:i]:
            rhs = word(right + left) + table[(left, right)]
            rules[left + right] = rhs.terms
    return QuotientAlgebra(Rewriter(rules), letters, name or "U(g)")


def sl2(e="e", f="f", h="h"):
    """Enveloping algebra of ``sl_2``: ``[h, e] = 2 e``, ``[h, f] = -2 f``, ``[e, f] = h``.

    Parameters
    ----------
    e, f, h : str, optional
        One-character names. Defaults ``"e"``, ``"f"``, ``"h"``. The
        characters must be in increasing order.

    Returns
    -------
    QuotientAlgebra
    """
    letters = e + f + h
    brackets = {
        (h, e): {e: 2},
        (h, f): {f: -2},
        (e, f): {h: 1},
    }
    return enveloping_algebra(letters, brackets, name="U(sl2)")


def so3_enveloping(x="x", y="y", z="z"):
    """Enveloping algebra of ``so(3)``: ``[x, y] = z``, ``[y, z] = x``, ``[z, x] = y``.

    Parameters
    ----------
    x, y, z : str, optional
        One-character names. Defaults ``"x"``, ``"y"``, ``"z"``.

    Returns
    -------
    QuotientAlgebra
    """
    letters = x + y + z
    brackets = {
        (x, y): {z: 1},
        (y, z): {x: 1},
        (z, x): {y: 1},
    }
    return enveloping_algebra(letters, brackets, name="U(so3)")


def quantum_plane(q, x="x", y="y"):
    """Quantum plane ``y x = q x y``.

    For generic ``q`` the normal words are ``x^i y^j``. A root of unity can
    change the basis; :meth:`~ncalg.rewrite.QuotientAlgebra.check_confluence`
    reports whether the rewriting system remains confluent.

    Parameters
    ----------
    q : sympy expression or nonzero rational
        Deformation parameter.
    x, y : str, optional
        One-character names. Defaults ``"x"`` and ``"y"``. The characters
        must satisfy ``x < y``.

    Returns
    -------
    QuotientAlgebra
    """
    q = _q_parameter(q)
    _require_one_char(x)
    _require_one_char(y)
    if x == y:
        raise ValueError("quantum plane generators must be distinct")
    alphabet = "".join(sorted(x + y))
    return QuotientAlgebra(Rewriter({y + x: {x + y: q}}), alphabet, "quantum-plane")


def q_weyl(q, x="x", d="d"):
    """q-Weyl algebra ``d x = q x d + 1``.

    Specialising ``q = 1`` recovers :func:`weyl_a1`. Normal words are
    ``x^i d^j`` for generic ``q``.

    Parameters
    ----------
    q : sympy expression or nonzero rational
        Deformation parameter.
    x, d : str, optional
        One-character names. Defaults ``"x"`` and ``"d"``. The characters
        must satisfy ``x < d``.

    Returns
    -------
    QuotientAlgebra
    """
    q = _q_parameter(q)
    _require_one_char(x)
    _require_one_char(d)
    if x == d:
        raise ValueError("q-Weyl generators must be distinct")
    alphabet = "".join(sorted(x + d))
    return QuotientAlgebra(Rewriter({d + x: {x + d: q, "": 1}}), alphabet, "q-Weyl")


def quantum_sl2(q, e="e", f="f", k="K", ki="k"):
    """Quantised enveloping algebra ``U_q(sl_2)``.

    The relations are ``K e = q^2 e K``, ``K f = q^{-2} f K``,
    ``e f - f e = (K - K^{-1}) / (q - q^{-1})``, and ``K K^{-1} = 1``.
    The inverse of ``K`` is the generator ``ki``. Rules are oriented so
    that letters increase toward the right in character order, with
    ``K`` and ``ki`` inverse to each other.

    ``q`` is a SymPy symbol or a nonzero rational other than a root of
    ``q^2 = 1``. At a root of unity the basis may change; use
    :meth:`~ncalg.rewrite.QuotientAlgebra.check_confluence` to test the
    rewriting system.

    Parameters
    ----------
    q : sympy expression or rational
        Deformation parameter, not a root of ``q^2 = 1``.
    e, f, k, ki : str, optional
        One-character names of ``e``, ``f``, ``K``, and ``K^{-1}``.

    Returns
    -------
    QuotientAlgebra
    """
    q = _q_parameter(q)
    if q == 1 or q == -1:
        raise ValueError("quantum_sl2 requires q^2 != 1")
    letters = [e, f, k, ki]
    for letter in letters:
        _require_one_char(letter)
    if len(set(letters)) != 4:
        raise ValueError("quantum_sl2 generators must be distinct")
    alphabet = "".join(sorted(letters))
    denom = q - q ** (-1)
    # Move K and K^{-1} to the left of e and f, and cancel the inverse pair.
    # This orientation is confluent for generic q with the default letters.
    rules = {
        k + ki: {"": 1},
        ki + k: {"": 1},
        e + k: {k + e: q ** (-2)},
        f + k: {k + f: q**2},
        e + ki: {ki + e: q**2},
        f + ki: {ki + f: q ** (-2)},
    }
    # e f - f e = (K - K^{-1}) / (q - q^{-1})
    if e < f:
        rules[f + e] = {e + f: 1, k: -1 / denom, ki: 1 / denom}
    else:
        rules[e + f] = {f + e: 1, k: 1 / denom, ki: -1 / denom}
    return QuotientAlgebra(Rewriter(rules), alphabet, "Uq(sl2)")


def _rename_word(text, mapping):
    return "".join(mapping[ch] for ch in text)


def _rename_rules(rules, mapping):
    renamed = {}
    for lhs, rhs in rules.items():
        renamed[_rename_word(lhs, mapping)] = {
            _rename_word(text, mapping): coeff for text, coeff in rhs.items()
        }
    return renamed


def _factor_display_names(algebra, renamed, side):
    """Display names of a tensor factor, defaulting to the factor alphabet."""
    if renamed is None:
        display = getattr(algebra, "display_alphabet", None)
        if display is not None:
            return list(display.names)
        return list(algebra.alphabet)
    if isinstance(renamed, str) and all(len(ch) == 1 for ch in renamed):
        names = list(renamed)
    else:
        names = list(renamed)
    if len(names) != len(algebra.alphabet):
        raise ValueError(
            f"{side}_letters must have length {len(algebra.alphabet)}; got {renamed!r}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"{side} letters must be distinct; got {renamed!r}")
    return names


def _factor_letters(algebra, renamed, side):
    if renamed is None:
        letters = algebra.alphabet
    else:
        letters = renamed
    if len(letters) != len(algebra.alphabet):
        raise ValueError(
            f"{side}_letters must have length {len(algebra.alphabet)}; got {letters!r}"
        )
    for ch in letters:
        _require_one_char(ch, f"{side} letter")
    if len(set(letters)) != len(letters):
        raise ValueError(f"{side} letters must be distinct; got {letters!r}")
    return letters


def tensor_product(
    left,
    right,
    left_letters=None,
    right_letters=None,
    commute=True,
):
    """Tensor product of two quotient algebras, or their free product.

    Generators are single characters, so the factors must use disjoint
    letters. Pass ``left_letters`` and ``right_letters`` to rename them.
    When ``commute`` is true, letters of the two factors commute. When it
    is false, the result is the free product.

    Parameters
    ----------
    left, right : QuotientAlgebra
        Factors.
    left_letters, right_letters : str, optional
        Renamed generators of each factor. Default is the original alphabet.
    commute : bool, optional
        When true (default), impose ``b a = a b`` across the factors.

    Returns
    -------
    QuotientAlgebra
        The product. :func:`embed_left` and :func:`embed_right` recover the
        letter maps.
    """
    left_display = _factor_display_names(left, left_letters, "left")
    right_display = _factor_display_names(right, right_letters, "right")
    overlap = set(left_display) & set(right_display)
    if overlap:
        raise ValueError(
            "tensor-product factors must use disjoint letters; "
            f"overlap {sorted(overlap)}"
        )
    from ncalg.alphabet import Alphabet

    combined = Alphabet(list(left_display) + list(right_display))
    left_letters = "".join(combined.intern_name(name) for name in left_display)
    right_letters = "".join(combined.intern_name(name) for name in right_display)
    left_map = dict(zip(left.alphabet, left_letters))
    right_map = dict(zip(right.alphabet, right_letters))
    rules = {}
    rules.update(_rename_rules(left.rewriter.rules, left_map))
    rules.update(_rename_rules(right.rewriter.rules, right_map))
    if commute:
        for a in left_letters:
            for b in right_letters:
                if b > a:
                    rules[b + a] = {a + b: 1}
                elif a > b:
                    rules[a + b] = {b + a: 1}
    alphabet = "".join(sorted(left_letters + right_letters))
    name = f"{left.name} tensor {right.name}" if commute else f"{left.name} * {right.name}"
    display = None if combined.one_character else combined
    product = QuotientAlgebra(Rewriter(rules), alphabet, name, display)
    product.left_embedding = left_map
    product.right_embedding = right_map
    product.left_factor_alphabet = left.alphabet
    product.right_factor_alphabet = right.alphabet
    return product


def tensor_power(algebra, n, letters=None):
    """Tensor product of ``n`` copies of ``algebra``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Factor.
    n : int
        Number of copies. Must be positive.
    letters : str or sequence of str, optional
        Generators of the product, of total length ``n * len(algebra.alphabet)``,
        or one string of letters per copy. Required when ``n > 1``.

    Returns
    -------
    QuotientAlgebra
    """
    if n < 1:
        raise ValueError("tensor_power requires n >= 1")
    width = len(algebra.alphabet)
    if n == 1 and letters is None:
        return algebra
    if letters is None:
        raise ValueError("tensor_power needs disjoint letters for each copy")
    if isinstance(letters, str):
        if len(letters) != n * width:
            raise ValueError(
                f"letters must have length {n * width}; got {letters!r}"
            )
        copies = [letters[i * width : (i + 1) * width] for i in range(n)]
    else:
        copies = list(letters)
        if len(copies) != n:
            raise ValueError(f"expected {n} letter strings; got {len(copies)}")
    product = QuotientAlgebra(
        Rewriter(_rename_rules(algebra.rewriter.rules, dict(zip(algebra.alphabet, copies[0])))),
        "".join(sorted(copies[0])),
        algebra.name,
    )
    embeddings = [dict(zip(algebra.alphabet, copies[0]))]
    for index in range(1, n):
        product = tensor_product(
            product,
            algebra,
            left_letters=product.alphabet,
            right_letters=copies[index],
        )
        embeddings.append(dict(zip(algebra.alphabet, copies[index])))
    product.power_embeddings = embeddings
    product.name = f"{algebra.name}^{n}"
    return product


def embed_left(product, left):
    """Letter map of the left factor into a tensor product.

    Parameters
    ----------
    product : QuotientAlgebra
        Result of :func:`tensor_product`.
    left : QuotientAlgebra
        Left factor, used to name the source letters.

    Returns
    -------
    dict of str to str
    """
    mapping = getattr(product, "left_embedding", None)
    if mapping is None:
        raise ValueError("product was not built by tensor_product")
    if set(mapping) != set(left.alphabet):
        raise ValueError("left algebra does not match the product's left factor")
    return dict(mapping)


def embed_right(product, right):
    """Letter map of the right factor into a tensor product.

    Parameters
    ----------
    product : QuotientAlgebra
        Result of :func:`tensor_product`.
    right : QuotientAlgebra
        Right factor.

    Returns
    -------
    dict of str to str
    """
    mapping = getattr(product, "right_embedding", None)
    if mapping is None:
        raise ValueError("product was not built by tensor_product")
    if set(mapping) != set(right.alphabet):
        raise ValueError("right algebra does not match the product's right factor")
    return dict(mapping)


def _extend_sigma(text, images):
    return substitute(word(text), images)


def _extend_delta(text, sigma_images, delta_images):
    acc = NCPoly()
    for i, ch in enumerate(text):
        left = _extend_sigma(text[:i], sigma_images)
        mid = _as_poly(delta_images.get(ch, NCPoly()))
        right = word(text[i + 1 :])
        acc = add(acc, mul(mul(left, mid), right))
    return acc


def _identity_images(alphabet):
    return {ch: word(ch) for ch in alphabet}


def ore_extension(base, t, sigma=None, delta=None, name=None):
    """Ore extension ``R[t; sigma, delta]`` of a quotient algebra.

    The new rules are ``t a -> sigma(a) t + delta(a)`` for each generator
    ``a`` of ``base``, together with the rules of ``base``. ``sigma`` is an
    automorphism, given as images of the generators, and ``delta`` is a
    sigma-derivation. Both must respect the relations of ``base``. The
    resulting system is not required to be confluent; callers should run
    :meth:`~ncalg.rewrite.QuotientAlgebra.check_confluence`.

    Parameters
    ----------
    base : QuotientAlgebra
        Coefficient algebra ``R``.
    t : str
        New generator, a single character not used by ``base``.
    sigma : dict of str to NCPoly or str, optional
        Images of the base generators. Default is the identity.
    delta : dict of str to NCPoly or str, optional
        Images of the base generators. Default is zero.
    name : str, optional
        Short name of the extension.

    Returns
    -------
    QuotientAlgebra
    """
    _require_one_char(t, "Ore generator")
    if t in base.alphabet:
        raise ValueError(f"Ore generator {t!r} is already used by the base algebra")
    sigma_images = _identity_images(base.alphabet)
    if sigma is not None:
        for ch in base.alphabet:
            if ch in sigma:
                sigma_images[ch] = _as_poly(sigma[ch])
    delta_images = {ch: NCPoly() for ch in base.alphabet}
    if delta is not None:
        for ch in base.alphabet:
            if ch in delta:
                delta_images[ch] = _as_poly(delta[ch])
    for lhs, rhs in base.rewriter.rules.items():
        relation_lhs = _extend_sigma(lhs, sigma_images)
        relation_rhs = substitute(NCPoly(rhs), sigma_images)
        if base.reduce(add(relation_lhs, relation_rhs, -1)):
            raise ValueError(
                "sigma does not respect the base relations: "
                f"{lhs} -> {NCPoly(rhs)} maps to a nonzero element"
            )
        delta_lhs = _extend_delta(lhs, sigma_images, delta_images)
        delta_rhs = NCPoly()
        # Extend delta to the right-hand side by the sigma-derivation rule.
        for text, coeff in rhs.items():
            delta_rhs = add(delta_rhs, _extend_delta(text, sigma_images, delta_images), coeff)
        if base.reduce(add(delta_lhs, delta_rhs, -1)):
            raise ValueError(
                "delta is not a sigma-derivation on the base relations: "
                f"{lhs} -> {NCPoly(rhs)} is not preserved"
            )
    # Check the sigma-derivation rule on products of two generators.
    for a in base.alphabet:
        for b in base.alphabet:
            left = _extend_delta(a + b, sigma_images, delta_images)
            right = add(
                mul(sigma_images[a], delta_images[b]),
                mul(delta_images[a], word(b)),
            )
            if base.reduce(add(left, right, -1)):
                raise ValueError(
                    "delta is not a sigma-derivation on products of generators"
                )
    rules = dict(base.rewriter.rules)
    for a in base.alphabet:
        rhs = add(mul(sigma_images[a], word(t)), delta_images[a])
        rules[t + a] = rhs.terms
    alphabet = base.alphabet + t
    result = QuotientAlgebra(Rewriter(rules), alphabet, name or f"{base.name}[t;sigma,delta]")
    result.ore_confluence = result.check_confluence()
    return result


def weyl_ore(x="x", d="d"):
    """First Weyl algebra as the Ore extension ``k[x][d; d/dx]``.

    Parameters
    ----------
    x, d : str, optional
        One-character names. Defaults ``"x"`` and ``"d"``.

    Returns
    -------
    QuotientAlgebra
        Same presentation as :func:`weyl_a1`.
    """
    base = QuotientAlgebra(Rewriter({}), x, "k[x]")
    return ore_extension(base, d, delta={x: word("", 1)}, name="A1")


def _form_value(form, left, right):
    if form is None:
        return 1 if left == right else 0
    if (left, right) in form:
        return form[(left, right)]
    if (right, left) in form:
        return form[(right, left)]
    return 0


def clifford(letters, form=None, name=None):
    """Clifford algebra of a symmetric bilinear form.

    Increasing character order is the normal order. For ``j > i`` the rule
    is ``e_j e_i -> -e_i e_j + 2 g(e_i, e_j)``, and ``e_i^2 -> g(e_i, e_i)``.
    The default form is diagonal with ``g(e_i, e_i) = 1``.

    Parameters
    ----------
    letters : str
        Generators in increasing character order.
    form : dict of tuple of str to coefficient, optional
        Symmetric form. Missing pairs are zero, except that the default
        form is the identity matrix.
    name : str, optional
        Short name.

    Returns
    -------
    QuotientAlgebra
    """
    _require_increasing_letters(letters)
    rules = {}
    for i, left in enumerate(letters):
        square = _form_value(form, left, left)
        rules[left + left] = {"": square} if not _is_zero(_as_coeff(square)) else {}
        for right in letters[:i]:
            value = _form_value(form, right, left)
            rhs = {right + left: -1}
            if not _is_zero(_as_coeff(value)):
                rhs[""] = 2 * value
            rules[left + right] = rhs
    return QuotientAlgebra(Rewriter(rules), letters, name or "Clifford")


def grassmann(letters, name=None):
    """Grassmann algebra: Clifford algebra of the zero form.

    Parameters
    ----------
    letters : str
        Generators in increasing character order.
    name : str, optional
        Short name.

    Returns
    -------
    QuotientAlgebra
    """
    zeros = {(a, b): 0 for a in letters for b in letters}
    return clifford(letters, form=zeros, name=name or "Grassmann")

