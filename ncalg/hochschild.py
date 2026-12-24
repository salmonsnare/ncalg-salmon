"""Hochschild cohomology in degrees 0, 1, and 2 up to a length bound.

The computation uses normal words of a rewriting presentation. Results are
truncated: every returned space is the part visible up to ``maxlen``.
Coefficients must be rational, as for :func:`~ncalg.rewrite.centralizer`.
"""

from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly, _as_coeff, comm, extend_derivation, mul, word
from ncalg.rewrite import centralizer, solve_nullspace


def _require_rational_algebra(algebra, maxlen):
    for lhs, rhs in algebra.rewriter.rules.items():
        for coeff in rhs.values():
            value = _as_coeff(coeff)
            if not isinstance(value, Fraction):
                raise TypeError(
                    "Hochschild computations require rational coefficients; "
                    f"got symbolic value {coeff!r} in rule {lhs}. "
                    "Specialize parameters first."
                )
    # Touch a reduced commutator so a symbolic normal form fails early.
    sample = algebra.reduce(word(algebra.alphabet[0])) if algebra.alphabet else NCPoly()
    for coeff in sample.terms.values():
        if not isinstance(_as_coeff(coeff), Fraction):
            raise TypeError(
                "Hochschild computations require rational coefficients; "
                "specialize symbolic parameters first"
            )
    return algebra.normal_words(maxlen)


def _as_fraction(value):
    coeff = _as_coeff(value)
    if isinstance(coeff, Fraction):
        return coeff
    if isinstance(coeff, sp.Basic) and coeff.is_Rational:
        return Fraction(int(coeff.p), int(coeff.q))
    raise TypeError(
        "Hochschild computations require rational coefficients; "
        f"got symbolic value {value!r}. Specialize parameters first."
    )


def _nullspace_from_columns(columns, width):
    output_keys = sorted({key for column in columns for key in column})
    rows = []
    for key in output_keys:
        rows.append([column.get(key, Fraction(0)) for column in columns])
    if not rows:
        rows = [[Fraction(0)] * width]
    return solve_nullspace(rows, width)


def hochschild_h0(algebra, maxlen):
    """Centre of ``algebra`` on normal words of length at most ``maxlen``.

    This is Hochschild cohomology ``HH^0``, computed by
    :func:`~ncalg.rewrite.centralizer`.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient with rational coefficients.
    maxlen : int
        Length bound.

    Returns
    -------
    words : list of str
        Normal words of length at most ``maxlen``.
    vectors : list of list of Fraction
        Basis of the truncated centre.
    """
    _require_rational_algebra(algebra, maxlen)
    return centralizer(algebra, maxlen, list(algebra.alphabet))


def _derivation_coordinates(algebra, maxlen):
    words = algebra.normal_words(maxlen)
    labels = [(letter, text) for letter in algebra.alphabet for text in words]
    return words, labels


def _derivation_from_vector(algebra, labels, vector):
    images = {letter: NCPoly() for letter in algebra.alphabet}
    for (letter, text), coeff in zip(labels, vector):
        if coeff:
            images[letter] = images[letter] + word(text, coeff)
    return images


def derivations(algebra, maxlen):
    """Derivations whose generator images have length at most ``maxlen``.

    A derivation is determined by the images of the generators. Each
    rewriting rule must be preserved: the Leibniz extension of
    ``lhs - rhs`` reduces to zero.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient with rational coefficients.
    maxlen : int
        Length bound on the images of the generators.

    Returns
    -------
    labels : list of tuple
        Coordinates ``(generator, normal_word)``.
    vectors : list of list of Fraction
        Basis of the truncated derivation space.
    """
    _require_rational_algebra(algebra, maxlen)
    _words, labels = _derivation_coordinates(algebra, maxlen)
    columns = []
    for index, _label in enumerate(labels):
        vector = [Fraction(0)] * len(labels)
        vector[index] = Fraction(1)
        images = _derivation_from_vector(algebra, labels, vector)
        column = {}
        for rule_index, (lhs, rhs) in enumerate(algebra.rewriter.rules.items()):
            relation = word(lhs) - NCPoly(rhs)
            image = algebra.reduce(extend_derivation(relation, images))
            for text, coeff in image.terms.items():
                column[(rule_index, text)] = _as_fraction(coeff)
        columns.append(column)
    return labels, _nullspace_from_columns(columns, len(labels))


def _inner_derivation(algebra, element):
    return {
        letter: algebra.reduce(comm(element, word(letter)))
        for letter in algebra.alphabet
    }


def _derivation_vector(algebra, labels, images):
    lookup = {label: index for index, label in enumerate(labels)}
    vector = [Fraction(0)] * len(labels)
    for letter in algebra.alphabet:
        reduced = algebra.reduce(images[letter])
        for text, coeff in reduced.terms.items():
            key = (letter, text)
            if key not in lookup:
                raise ValueError(
                    "derivation image is outside the truncated normal-word basis"
                )
            vector[lookup[key]] = _as_fraction(coeff)
    return vector


def is_inner(algebra, derivation, maxlen):
    """Decide whether a derivation is inner up to length ``maxlen``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    derivation : dict of str to NCPoly
        Images of the generators.
    maxlen : int
        Length bound on the inner element.

    Returns
    -------
    inner : bool
    element : NCPoly or None
        An element ``b`` with ``D(a) = [b, a]`` when the derivation is inner.
    """
    _require_rational_algebra(algebra, maxlen)
    words = algebra.normal_words(maxlen)
    target = {
        letter: algebra.reduce(derivation[letter]) for letter in algebra.alphabet
    }
    columns = []
    for text in words:
        images = _inner_derivation(algebra, word(text))
        column = {}
        for letter in algebra.alphabet:
            for out_word, coeff in images[letter].terms.items():
                column[(letter, out_word)] = _as_fraction(coeff)
        columns.append(column)
    rhs = {}
    for letter in algebra.alphabet:
        for out_word, coeff in target[letter].terms.items():
            rhs[(letter, out_word)] = _as_fraction(coeff)
    # Solve columns * x = rhs by nullspace of the augmented obstruction:
    # x is inner iff rhs lies in the column span.
    keys = sorted(set(rhs) | {key for column in columns for key in column})
    matrix_rows = []
    for key in keys:
        matrix_rows.append([column.get(key, Fraction(0)) for column in columns] + [rhs.get(key, Fraction(0))])
    # Gaussian elimination
    rows = [list(row) for row in matrix_rows]
    pivots = []
    row_index = 0
    width = len(words)
    for col in range(width):
        pivot = next((i for i in range(row_index, len(rows)) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[row_index], rows[pivot] = rows[pivot], rows[row_index]
        scale = rows[row_index][col]
        rows[row_index] = [value / scale for value in rows[row_index]]
        for i in range(len(rows)):
            if i != row_index and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[row_index])]
        pivots.append(col)
        row_index += 1
    for row in rows:
        if all(value == 0 for value in row[:width]) and row[width] != 0:
            return False, None
    solution = [Fraction(0)] * width
    for i, col in enumerate(pivots):
        solution[col] = rows[i][width]
    element = NCPoly()
    for text, coeff in zip(words, solution):
        if coeff:
            element = element + word(text, coeff)
    return True, element


def _rank(vectors):
    if not vectors:
        return 0
    return int(sp.Matrix(vectors).rank())


def _quotient_basis(space, subspace):
    """Basis of ``space`` modulo ``subspace``, both given by vectors."""
    if not space:
        return []
    if not subspace:
        return [list(vector) for vector in space]
    span = [list(vector) for vector in subspace]
    quotient = []
    for vector in space:
        trial = span + quotient + [list(vector)]
        if _rank(trial) > _rank(span + quotient):
            quotient.append(list(vector))
    return quotient


def hochschild_h1(algebra, maxlen):
    """Outer derivations up to length ``maxlen``.

    The result is the truncated derivation space modulo inner derivations
    coming from normal words of length at most ``maxlen``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient with rational coefficients.
    maxlen : int
        Length bound.

    Returns
    -------
    labels : list of tuple
        Derivation coordinates.
    vectors : list of list of Fraction
        Representatives of a basis of the truncated ``HH^1``.
    """
    labels, vectors = derivations(algebra, maxlen)
    inner_vectors = []
    # Inner elements of length up to maxlen+2 can still produce images of
    # length at most maxlen after reduction.
    for text in algebra.normal_words(maxlen + 2):
        images = _inner_derivation(algebra, word(text))
        if any(len(out) > maxlen for image in images.values() for out in image.terms):
            continue
        inner_vectors.append(_derivation_vector(algebra, labels, images))
    return labels, _quotient_basis(vectors, inner_vectors)


def _cochain_domain(algebra, maxlen):
    return [text for text in algebra.normal_words(maxlen) if text]


def _extend_cochain_value(cochain, poly, other, side, algebra, value_words):
    """Evaluate a cochain after reducing a product, linearly."""
    reduced = algebra.reduce(poly)
    total = NCPoly()
    for text, coeff in reduced.terms.items():
        if text == "":
            # Normalized cochain vanishes on the unit.
            continue
        if side == "left":
            value = cochain.get((text, other), NCPoly())
        else:
            value = cochain.get((other, text), NCPoly())
        total = total + value * coeff
    return algebra.reduce(total)


def hochschild_h2(algebra, maxlen):
    """Truncated Hochschild cohomology ``HH^2``.

    The computation uses the normalized Hochschild complex on normal words
    of length at most ``maxlen``. The coboundary is
    ``(d f)(a, b, c) = a f(b, c) - f(a b, c) + f(a, b c) - f(a, b) c``.
    Products are reduced in the quotient. The result is truncated at
    ``maxlen``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient with rational coefficients.
    maxlen : int
        Length bound.

    Returns
    -------
    labels : list of tuple
        Coordinates ``(left_word, right_word, value_word)``.
    vectors : list of list of Fraction
        Representatives of a basis of the truncated ``HH^2``.
    """
    _require_rational_algebra(algebra, maxlen)
    domain = _cochain_domain(algebra, maxlen)
    value_words = algebra.normal_words(maxlen)
    labels = [(left, right, value) for left in domain for right in domain for value in value_words]
    lookup = {label: index for index, label in enumerate(labels)}

    def cochain_from_vector(vector):
        cochain = {}
        for (left, right, value), coeff in zip(labels, vector):
            if not coeff:
                continue
            key = (left, right)
            cochain[key] = cochain.get(key, NCPoly()) + word(value, coeff)
        return cochain

    def cocycle_column(vector):
        cochain = cochain_from_vector(vector)
        column = {}
        triples = domain
        for a in triples:
            for b in triples:
                for c in triples:
                    fab = cochain.get((a, b), NCPoly())
                    fbc = cochain.get((b, c), NCPoly())
                    term1 = algebra.reduce(mul(word(a), fbc))
                    term2 = _extend_cochain_value(
                        cochain, mul(word(a), word(b)), c, "left", algebra, value_words
                    )
                    term3 = _extend_cochain_value(
                        cochain, mul(word(b), word(c)), a, "right", algebra, value_words
                    )
                    term4 = algebra.reduce(mul(fab, word(c)))
                    total = algebra.reduce(term1 - term2 + term3 - term4)
                    for text, coeff in total.terms.items():
                        column[(a, b, c, text)] = column.get((a, b, c, text), Fraction(0)) + _as_fraction(coeff)
        return {key: value for key, value in column.items() if value}

    columns = []
    for index in range(len(labels)):
        vector = [Fraction(0)] * len(labels)
        vector[index] = Fraction(1)
        columns.append(cocycle_column(vector))
    cocycles = _nullspace_from_columns(columns, len(labels))

    # Coboundaries of normalized 1-cochains.
    one_labels = [(source, value) for source in domain for value in value_words]
    coboundaries = []
    for source, value_word in one_labels:
        vector = [Fraction(0)] * len(labels)
        for left in domain:
            for right in domain:
                # df(left, right) = left * g(right) - g(left*right) + g(left) * right
                image = NCPoly()
                if right == source:
                    image = image + mul(word(left), word(value_word))
                if left == source:
                    image = image + mul(word(value_word), word(right))
                reduced_product = algebra.reduce(mul(word(left), word(right)))
                for text, coeff in reduced_product.terms.items():
                    if text == source:
                        image = image - word(value_word, coeff)
                image = algebra.reduce(image)
                for out_word, coeff in image.terms.items():
                    key = (left, right, out_word)
                    if key in lookup:
                        vector[lookup[key]] += _as_fraction(coeff)
        coboundaries.append(vector)
    return labels, _quotient_basis(cocycles, coboundaries)
