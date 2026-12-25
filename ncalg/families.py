"""Additional algebra families: quantum torus, down-up, paths, diagrams, Hecke, Sklyanin, Taft."""

from __future__ import annotations

import math

import sympy as sp

from ncalg.poly import NCPoly, word
from ncalg.rewrite import QuotientAlgebra, Rewriter, complete, deglex
from ncalg.statmech import catalan_int


def quantum_torus(q, x="x", xi="X", y="y", yi="Y"):
    """Quantum torus ``y x = q x y`` with inverses ``xi = x^{-1}`` and ``yi = y^{-1}``.

    Default letters are ``x``, ``X``, ``y``, ``Y``. Inverse pairs cancel, and
    the remaining letters are ordered by the sorted alphabet. Specialising
    ``q = 1`` makes ``x`` and ``y`` commute.

    Parameters
    ----------
    q : sympy expression or nonzero rational
        Deformation parameter.
    x, xi, y, yi : str
        Distinct one-character names.

    Returns
    -------
    QuotientAlgebra
    """
    if q == 0:
        raise ValueError("q must be nonzero")
    letters = [x, xi, y, yi]
    if any(not isinstance(letter, str) or len(letter) != 1 for letter in letters):
        raise ValueError("quantum torus generators must be single characters")
    if len(set(letters)) != 4:
        raise ValueError("quantum torus generators must be distinct")
    rules = {
        x + xi: {"": 1},
        xi + x: {"": 1},
        y + yi: {"": 1},
        yi + y: {"": 1},
        y + x: {x + y: q},
        yi + x: {x + yi: 1 / q},
        y + xi: {xi + y: 1 / q},
        yi + xi: {xi + yi: q},
    }
    algebra = QuotientAlgebra(Rewriter(rules), "".join(sorted(letters)), "quantum-torus")
    algebra.inverse_letters = {x: xi, y: yi}
    return algebra


def quantum_torus_inverse_images(algebra):
    """Return the inverse-letter map stored on a quantum torus.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Algebra returned by :func:`quantum_torus`.

    Returns
    -------
    dict
    """
    images = getattr(algebra, "inverse_letters", None)
    if not images:
        raise ValueError("algebra is not a quantum torus")
    return dict(images)


def down_up(alpha, beta, gamma, d="d", u="u", r="r"):
    """Down-up algebra ``A(alpha, beta, gamma)``.

    The generators satisfy
    ``d^2 u = alpha d u d + beta u d^2 + gamma d`` and
    ``d u^2 = alpha u d u + beta u^2 d + gamma u``.
    When ``beta`` is nonzero the presentation rewrites ``u d^2`` and
    ``u^2 d``. The name ``r`` is reserved for ``d u`` and is not added as a
    generator. PBW words are ``u^i (d u)^j d^k``.

    The Heisenberg enveloping algebra is ``(2, -1, 0)`` with ``d = Y`` and
    ``u = X``. The enveloping algebra of ``sl_2`` is ``(2, -1, -2)`` with
    ``d = f`` and ``u = e``.

    Parameters
    ----------
    alpha, beta, gamma : coefficient
        Structure parameters. ``beta`` must be nonzero.
    d, u, r : str
        One-character names.

    Returns
    -------
    QuotientAlgebra
    """
    if beta == 0:
        raise ValueError("down_up requires beta != 0")
    for letter in (d, u, r):
        if not isinstance(letter, str) or len(letter) != 1:
            raise ValueError("down-up generators must be single characters")
    if d == u:
        raise ValueError("down-up generators must be distinct")
    rules = {
        u + d + d: {
            d + d + u: 1 / beta,
            d + u + d: -alpha / beta,
            d: -gamma / beta,
        },
        u + u + d: {
            d + u + u: 1 / beta,
            u + d + u: -alpha / beta,
            u: -gamma / beta,
        },
    }
    alphabet = "".join(sorted([d, u]))
    algebra = QuotientAlgebra(Rewriter(rules), alphabet, "down-up")
    algebra.down_up_parameters = (alpha, beta, gamma)
    algebra.auxiliary_letter = r
    return algebra


def down_up_pbw_word(i, j, k, d="d", u="u"):
    """PBW monomial ``u^i (d u)^j d^k``.

    Parameters
    ----------
    i, j, k : int
        Nonnegative exponents.
    d, u : str
        Generator letters.

    Returns
    -------
    str
    """
    if min(i, j, k) < 0:
        raise ValueError("PBW exponents must be nonnegative")
    return u * i + (d + u) * j + d * k


class Quiver:
    """Finite quiver.

    Parameters
    ----------
    vertices : sequence of str
        Vertex names.
    arrows : sequence of tuple
        Triples ``(name, source, target)``.
    """

    def __init__(self, vertices, arrows):
        self.vertices = list(vertices)
        self.arrows = [tuple(arrow) for arrow in arrows]
        if len(set(self.vertices)) != len(self.vertices):
            raise ValueError("quiver vertices must be distinct")
        names = [arrow[0] for arrow in self.arrows]
        if len(set(names)) != len(names):
            raise ValueError("quiver arrows must be distinct")
        for _name, source, target in self.arrows:
            if source not in self.vertices or target not in self.vertices:
                raise ValueError("arrow endpoints must be vertices")


def path_algebra(quiver, vertex_letters=None, arrow_letters=None):
    """Path algebra of a finite quiver.

    Vertex idempotents are orthogonal. An arrow is fixed by the idempotent
    of its source on the left and of its target on the right. A product of
    arrows is zero when they do not compose. The rewriting unit remains the
    empty word. :func:`path_algebra_unit` is the sum of the vertex idempotents.

    Parameters
    ----------
    quiver : Quiver
        Quiver.
    vertex_letters, arrow_letters : str, optional
        One-character names.

    Returns
    -------
    QuotientAlgebra
    """
    if vertex_letters is None:
        vertex_letters = "".join(chr(ord("e") + i) for i in range(len(quiver.vertices)))
    if arrow_letters is None:
        arrow_letters = "".join(chr(ord("a") + i) for i in range(len(quiver.arrows)))
    if len(vertex_letters) != len(quiver.vertices) or len(arrow_letters) != len(quiver.arrows):
        raise ValueError("quiver needs one letter per vertex and per arrow")
    letters = vertex_letters + arrow_letters
    if len(set(letters)) != len(letters) or any(len(ch) != 1 for ch in letters):
        raise ValueError("path-algebra letters must be distinct single characters")
    vertex = dict(zip(quiver.vertices, vertex_letters))
    arrow = {name: letter for (name, _s, _t), letter in zip(quiver.arrows, arrow_letters)}
    source = {arrow[name]: vertex[src] for name, src, _tgt in quiver.arrows}
    target = {arrow[name]: vertex[tgt] for name, _src, tgt in quiver.arrows}
    rules = {}
    for left in vertex_letters:
        rules[left + left] = {left: 1}
        for right in vertex_letters:
            if left != right:
                rules[left + right] = {}
    for letter in arrow_letters:
        for idem in vertex_letters:
            rules[idem + letter] = {letter: 1} if source[letter] == idem else {}
            rules[letter + idem] = {letter: 1} if target[letter] == idem else {}
    for left in arrow_letters:
        for right in arrow_letters:
            if target[left] != source[right]:
                rules[left + right] = {}
    algebra = QuotientAlgebra(Rewriter(rules), "".join(sorted(letters)), "path")
    algebra.vertex_letters = vertex_letters
    algebra.arrow_letters = arrow_letters
    algebra.quiver = quiver
    return algebra


def path_algebra_unit(algebra):
    """Sum of the vertex idempotents of a path algebra.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Path algebra.

    Returns
    -------
    NCPoly
    """
    letters = getattr(algebra, "vertex_letters", None)
    if not letters:
        raise ValueError("algebra is not a path algebra")
    total = NCPoly()
    for letter in letters:
        total = total + word(letter)
    return total


def admissible_paths(quiver, maxlen):
    """Admissible paths of length at most ``maxlen``.

    The empty path at a vertex is the tuple ``(vertex,)``. A longer path is
    the starting vertex followed by arrow names.

    Parameters
    ----------
    quiver : Quiver
        Quiver.
    maxlen : int
        Maximum number of arrows.

    Returns
    -------
    list of tuple
    """
    paths = [(vertex,) for vertex in quiver.vertices]
    frontier = [((vertex,), vertex) for vertex in quiver.vertices]
    for _length in range(maxlen):
        nxt = []
        for path, current in frontier:
            for name, source, target in quiver.arrows:
                if source == current:
                    item = path + (name,)
                    paths.append(item)
                    nxt.append((item, target))
        frontier = nxt
    return paths


def temperley_lieb(n, delta, letters=None):
    """Temperley–Lieb algebra ``TL_n(delta)``.

    Generators satisfy ``e_i^2 = delta e_i``, distant generators commute, and
    ``e_i e_{i+1} e_i = e_i``. The dimension is the Catalan number ``C_n``.
    Completion is run when the raw rules are not confluent.

    Parameters
    ----------
    n : int
        Index, ``2 <= n <= 6``.
    delta : coefficient
        Loop parameter.
    letters : str, optional
        ``n-1`` generator letters.

    Returns
    -------
    QuotientAlgebra
    """
    if n < 2 or n > 6:
        raise ValueError("temperley_lieb supports 2 <= n <= 6")
    if letters is None:
        letters = "".join(chr(ord("a") + i) for i in range(n - 1))
    if len(letters) != n - 1 or len(set(letters)) != n - 1:
        raise ValueError("temperley_lieb needs n-1 distinct letters")
    rules = {}
    for ch in letters:
        rules[ch + ch] = {ch: delta}
    for i in range(n - 2):
        left, right = letters[i], letters[i + 1]
        rules[left + right + left] = {left: 1}
        rules[right + left + right] = {right: 1}
    for i in range(n - 1):
        for j in range(i + 2, n - 1):
            left, right = sorted((letters[i], letters[j]))
            rules[right + left] = {left + right: 1}
    alphabet = "".join(sorted(letters))
    rewriter = Rewriter(rules)
    if not rewriter.check_confluence()[0]:
        rational = not isinstance(delta, sp.Basic) or bool(getattr(delta, "is_Rational", False))
        if rational:
            result = complete(rules, alphabet, max_rules=80, max_iterations=80)
            rewriter = result.rewriter
        else:
            specialised = {
                lhs: {text: (1 if coeff == delta else coeff) for text, coeff in rhs.items()}
                for lhs, rhs in rules.items()
            }
            result = complete(specialised, alphabet, max_rules=80, max_iterations=80)
            lifted = dict(rules)
            for lhs, rhs in result.rewriter.rules.items():
                if lhs not in lifted:
                    lifted[lhs] = dict(rhs)
            rewriter = Rewriter(lifted)
    return QuotientAlgebra(rewriter, alphabet, "TL")


def temperley_lieb_dimension(n):
    """Catalan number ``C_n``, the dimension of ``TL_n``.

    Parameters
    ----------
    n : int
        Index.

    Returns
    -------
    int
    """
    return catalan_int(n)


def temperley_lieb_normal_words(n, letters=None):
    """Normal words of the Temperley–Lieb presentation up to length ``2 n``.

    Parameters
    ----------
    n : int
        Index.
    letters : str, optional
        Generator letters.

    Returns
    -------
    list of str
    """
    algebra = temperley_lieb(n, 1, letters)
    return algebra.normal_words(2 * n)


def _hecke_rules(letters, q):
    rules = {}
    for ch in letters:
        rules[ch + ch] = {ch: q - 1, "": q}
    for i in range(len(letters) - 1):
        left, right = letters[i], letters[i + 1]
        first, second = left + right + left, right + left + right
        rules[max(first, second)] = {min(first, second): 1}
    for i in range(len(letters)):
        for j in range(i + 2, len(letters)):
            left, right = sorted((letters[i], letters[j]))
            rules[right + left] = {left + right: 1}
    return rules


def hecke_a(n, q, letters=None):
    """Iwahori–Hecke algebra of type ``A_{n-1}``.

    Generators satisfy ``T_i^2 = (q - 1) T_i + q`` and the braid relations.
    Specialising ``q = 1`` recovers the group algebra of ``S_n``. Rational
    presentations are completed. A symbolic presentation is lifted from the
    completion at ``q = 2``.

    Parameters
    ----------
    n : int
        ``2 <= n <= 4``.
    q : coefficient
        Hecke parameter.
    letters : str, optional
        ``n-1`` generator letters.

    Returns
    -------
    QuotientAlgebra
    """
    if n < 2 or n > 4:
        raise ValueError("hecke_a supports 2 <= n <= 4")
    if letters is None:
        letters = "".join(chr(ord("s") + i) for i in range(n - 1))
    if len(letters) != n - 1 or len(set(letters)) != len(letters):
        raise ValueError("hecke_a needs n-1 distinct letters")
    alphabet = "".join(sorted(letters))
    rules = _hecke_rules(letters, q)
    rational = not isinstance(q, sp.Basic) or bool(getattr(q, "is_Rational", False))
    if rational:
        result = complete(rules, alphabet, max_rules=80, max_iterations=80)
        rewriter = result.rewriter
    else:
        specialised = complete(
            _hecke_rules(letters, 2), alphabet, max_rules=80, max_iterations=80
        )
        lifted = dict(rules)
        for lhs, rhs in specialised.rewriter.rules.items():
            if lhs not in lifted:
                lifted[lhs] = {text: sp.sympify(coeff) for text, coeff in rhs.items()}
        rewriter = Rewriter(lifted)
    return QuotientAlgebra(rewriter, alphabet, "Hecke")


def hecke_a_dimension(n):
    """Dimension ``n!`` of the Hecke algebra of ``S_n``.

    Parameters
    ----------
    n : int
        Index.

    Returns
    -------
    int
    """
    return math.factorial(n)


def symmetric_group_algebra(n, letters=None):
    """Group algebra of ``S_n``, as the Hecke algebra at ``q = 1``.

    Parameters
    ----------
    n : int
        Index.
    letters : str, optional
        Generator letters.

    Returns
    -------
    QuotientAlgebra
    """
    return hecke_a(n, 1, letters)


def sklyanin_relations(a, b, c, x="x", y="y", z="z"):
    """Defining polynomials of the Sklyanin algebra.

    Parameters
    ----------
    a, b, c : coefficient
        Structure parameters.
    x, y, z : str
        Generators.

    Returns
    -------
    list of NCPoly
    """
    return [
        word(x + y, a) + word(y + x, b) + word(z + z, c),
        word(y + z, a) + word(z + y, b) + word(x + x, c),
        word(z + x, a) + word(x + z, b) + word(y + y, c),
    ]


def sklyanin(a, b, c, x="x", y="y", z="z"):
    """Sklyanin algebra on three generators.

    Relations are oriented by degree-lexicographic order and completed when
    the coefficients are rational. A leading coefficient that is identically
    zero raises ``ValueError``. The sample ``(1, 1, -1)`` has Hilbert
    dimensions ``1, 3, 6, 10, 15`` in degrees ``0`` through ``4``.

    Parameters
    ----------
    a, b, c : coefficient
        Parameters.
    x, y, z : str
        Distinct one-character generators.

    Returns
    -------
    QuotientAlgebra
    """
    letters = [x, y, z]
    if len(set(letters)) != 3 or any(len(letter) != 1 for letter in letters):
        raise ValueError("Sklyanin generators must be distinct single characters")
    alphabet = "".join(sorted(letters))
    order = deglex(alphabet)
    rules = {}
    pivots = (c, b, a)
    for relation, pivot in zip(sklyanin_relations(a, b, c, x, y, z), pivots):
        if pivot == 0 or (isinstance(pivot, sp.Basic) and pivot.equals(0)):
            raise ValueError("Sklyanin leading coefficient vanished")
        lead = order.leading_word(relation)
        coeff = relation.terms[lead]
        if coeff == 0 or (isinstance(coeff, sp.Basic) and coeff.equals(0)):
            raise ValueError("Sklyanin leading coefficient vanished")
        rules[lead] = {
            text: -sp.sympify(value) / sp.sympify(coeff)
            for text, value in relation.terms.items()
            if text != lead
        }
    rational = all(
        (not isinstance(value, sp.Basic)) or bool(value.is_Rational)
        for rhs in rules.values()
        for value in list(rhs.values()) + [1]
    )
    if rational:
        result = complete(rules, alphabet, max_rules=40, max_iterations=40)
        rewriter = result.rewriter
    else:
        rewriter = Rewriter(rules)
    return QuotientAlgebra(rewriter, alphabet, "Sklyanin")


def taft_algebra(n, root, g="g", x="x"):
    """Taft algebra of dimension ``n^2``.

    Relations ``g^n = 1``, ``x^n = 0``, and ``x g = root * g x``.

    Parameters
    ----------
    n : int
        Order, at least 2.
    root : coefficient
        Primitive ``n``-th root of unity.
    g, x : str
        Distinct one-character generators.

    Returns
    -------
    QuotientAlgebra
    """
    if n < 2:
        raise ValueError("Taft order must be at least 2")
    if g == x or len(g) != 1 or len(x) != 1:
        raise ValueError("Taft generators must be distinct single characters")
    rules = {g * n: {"": 1}, x * n: {}, x + g: {g + x: root}}
    alphabet = "".join(sorted([g, x]))
    return QuotientAlgebra(Rewriter(rules), alphabet, "Taft")


def sweedler_algebra(g="g", x="x"):
    """Sweedler four-dimensional Hopf algebra.

    This is the Taft algebra of order 2 at the root ``-1``.

    Parameters
    ----------
    g, x : str
        Generators.

    Returns
    -------
    QuotientAlgebra
    """
    return taft_algebra(2, -1, g, x)


def taft_hopf_maps(n, root, g="g", x="x"):
    """Coproduct, counit, and antipode data for the Taft algebra.

    ``Delta(g) = g tensor g``, ``Delta(x) = x tensor 1 + g tensor x``,
    ``eps(g) = 1``, ``eps(x) = 0``, ``S(g) = g^{n-1}``, and
    ``S(x) = -g^{n-1} x``.

    Parameters
    ----------
    n : int
        Order.
    root : coefficient
        Root of unity.
    g, x : str
        Generators.

    Returns
    -------
    dict
    """
    return {
        "n": n,
        "root": root,
        "g": g,
        "x": x,
        "coproduct": {g: {(g, g): 1}, x: {(x, ""): 1, (g, x): 1}},
        "counit": {g: 1, x: 0},
        "antipode": {g: word(g * (n - 1)), x: -word(g * (n - 1) + x)},
    }


def taft_antipode_order(n):
    """Antipode order ``2 n`` of the Taft algebra.

    Parameters
    ----------
    n : int
        Order.

    Returns
    -------
    int
    """
    return 2 * n
