"""Truncated Hochschild homology in degrees 0, 1, and 2."""

from __future__ import annotations

from fractions import Fraction

from ncalg.hochschild import _as_fraction, _require_rational_algebra
from ncalg.poly import NCPoly, mul, word
from ncalg.rewrite import solve_nullspace


def _rank(rows, width):
    if width == 0:
        return 0
    if not rows:
        return 0
    null = solve_nullspace(rows, width)
    return width - len(null)


def _quotient_dimension(span_rows, relation_rows, width):
    """Dimension of span(span_rows) / span(relation_rows)."""
    base = _rank(relation_rows, width)
    total = _rank(relation_rows + span_rows, width)
    return total - base


def hochschild_homology_h0(algebra, maxlen):
    """Truncated ``HH_0 = A / [A, A]``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient with rational coefficients.
    maxlen : int
        Length bound. The result records this bound in the returned word list.

    Returns
    -------
    words : list of str
        Normal words of length at most ``maxlen``.
    vectors : list of list of Fraction
        Representatives of a basis of the truncated quotient.
    """
    words = _require_rational_algebra(algebra, maxlen)
    index = {text: i for i, text in enumerate(words)}
    commutators = []
    short = algebra.normal_words(maxlen)
    for left in short:
        for right in short:
            if len(left) + len(right) > maxlen:
                continue
            comm = algebra.reduce(mul(word(left), word(right)) - mul(word(right), word(left)))
            row = [Fraction(0)] * len(words)
            for text, coeff in comm.terms.items():
                if text in index:
                    row[index[text]] = _as_fraction(coeff)
            if any(row):
                commutators.append(row)
    # Basis of the quotient: standard words whose span increases the rank.
    basis = []
    current = list(commutators)
    for i, _text in enumerate(words):
        row = [Fraction(0)] * len(words)
        row[i] = Fraction(1)
        if _rank(current + [row], len(words)) > _rank(current, len(words)):
            current.append(row)
            basis.append(row)
    return words, basis


def _chain_labels(algebra, degree, maxlen):
    words = [text for text in algebra.normal_words(maxlen) if text]
    if degree == 0:
        return [("",)]
    labels = []
    for left in algebra.normal_words(maxlen):
        for args in _tuples(words, degree):
            labels.append((left, *args))
    return labels


def _tuples(words, degree):
    if degree == 0:
        return [()]
    out = [()]
    for _ in range(degree):
        out = [item + (word_text,) for item in out for word_text in words]
    return out


def hochschild_boundary(chain, degree, algebra):
    """Hochschild boundary of a normalized chain.

    Parameters
    ----------
    chain : dict
        Mapping from chain labels to coefficients. Degree 0 labels are words.
        Degree 1 labels are pairs ``(a0, a1)``. Degree 2 labels are triples.
    degree : int
        Homological degree, 0, 1, or 2.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    dict
        Boundary chain. Degree 0 returns the zero chain.
    """
    if degree == 0:
        return {}
    out = {}

    def add_term(label, coeff):
        out[label] = out.get(label, Fraction(0)) + coeff
        if out[label] == 0:
            out.pop(label)

    for label, coeff in chain.items():
        coeff = _as_fraction(coeff)
        if degree == 1:
            a0, a1 = label
            product_left = algebra.reduce(mul(word(a0), word(a1)))
            product_right = algebra.reduce(mul(word(a1), word(a0)))
            for text, value in product_left.terms.items():
                add_term(text, coeff * _as_fraction(value))
            for text, value in product_right.terms.items():
                add_term(text, -coeff * _as_fraction(value))
        elif degree == 2:
            a0, a1, a2 = label
            pieces = [
                (algebra.reduce(mul(word(a0), word(a1))), a2, 1),
                (algebra.reduce(mul(word(a1), word(a2))), None, -1),
                (algebra.reduce(mul(word(a2), word(a0))), a1, 1),
            ]
            # b(a0, a1, a2) = a0 a1 ⊗ a2 - a0 ⊗ a1 a2 + a2 a0 ⊗ a1
            left = algebra.reduce(mul(word(a0), word(a1)))
            for text, value in left.terms.items():
                add_term((text, a2), coeff * _as_fraction(value))
            middle = algebra.reduce(mul(word(a1), word(a2)))
            for text, value in middle.terms.items():
                add_term((a0, text), -coeff * _as_fraction(value))
            right = algebra.reduce(mul(word(a2), word(a0)))
            for text, value in right.terms.items():
                add_term((text, a1), coeff * _as_fraction(value))
        else:
            raise ValueError("degree must be 0, 1, or 2")
    return out


def _homology(algebra, degree, maxlen):
    words = _require_rational_algebra(algebra, maxlen)
    if degree == 0:
        return hochschild_homology_h0(algebra, maxlen)
    labels = _chain_labels(algebra, degree, maxlen)
    # cycles: kernel of boundary
    columns = []
    for label in labels:
        boundary = hochschild_boundary({label: 1}, degree, algebra)
        columns.append(boundary)
    keys = sorted({key for column in columns for key in column})
    rows = []
    for key in keys:
        rows.append([_as_fraction(column.get(key, 0)) for column in columns])
    if not rows:
        cycles = [[Fraction(1 if i == j else 0) for i in range(len(labels))] for j in range(len(labels))]
    else:
        cycles = solve_nullspace(rows, len(labels))
    # boundaries from degree+1, truncated
    higher = _chain_labels(algebra, degree + 1, maxlen) if degree < 2 else []
    boundary_rows = []
    index = {label: i for i, label in enumerate(labels)}
    for label in higher:
        boundary = hochschild_boundary({label: 1}, degree + 1, algebra)
        row = [Fraction(0)] * len(labels)
        for key, coeff in boundary.items():
            if key in index:
                row[index[key]] = _as_fraction(coeff)
        if any(row):
            boundary_rows.append(row)
    basis = []
    current = list(boundary_rows)
    for cycle in cycles:
        if _rank(current + [cycle], len(labels)) > _rank(current, len(labels)):
            current.append(cycle)
            basis.append(cycle)
    return labels, basis


def hochschild_homology_h1(algebra, maxlen):
    """Truncated Hochschild homology ``HH_1``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient with rational coefficients.
    maxlen : int
        Length bound.

    Returns
    -------
    labels : list
        Chain labels.
    vectors : list of list of Fraction
        Homology representatives.
    """
    return _homology(algebra, 1, maxlen)


def hochschild_homology_h2(algebra, maxlen):
    """Truncated Hochschild homology ``HH_2``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient with rational coefficients.
    maxlen : int
        Length bound.

    Returns
    -------
    labels : list
        Chain labels.
    vectors : list of list of Fraction
        Homology representatives.
    """
    return _homology(algebra, 2, maxlen)
