"""Rewriting in a free algebra and Bergman's diamond lemma.

A rule replaces one word by a polynomial. Overlaps and inclusions are the
ambiguities. When every ambiguity resolves, the irreducible words are a basis
of the quotient: PBW for the Heisenberg enveloping algebra, and normal order
for the Weyl algebra.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import sympy as sp

from ncalg.poly import (
    NCPoly,
    _add_coeff,
    _as_coeff,
    _is_zero,
    _mul_coeff,
    add,
    word,
)


def _as_rules(rules):
    out = {}
    for lhs, rhs in rules.items():
        terms = rhs.terms if isinstance(rhs, NCPoly) else rhs
        converted = {}
        for w, c in terms.items():
            coeff = _as_coeff(c)
            if not _is_zero(coeff):
                converted[w] = coeff
        out[lhs] = converted
    return out


def _dict_add(left, right, coeff=1):
    acc = dict(left)
    coeff = _as_coeff(coeff)
    for w, a in right.items():
        total = _add_coeff(acc.get(w, Fraction(0)), _mul_coeff(coeff, _as_coeff(a)))
        if _is_zero(total):
            acc.pop(w, None)
        else:
            acc[w] = total
    return acc


def _dict_mul(left, right):
    acc = {}
    for w1, a in left.items():
        for w2, b in right.items():
            w = w1 + w2
            product = _mul_coeff(_as_coeff(a), _as_coeff(b))
            total = _add_coeff(acc.get(w, Fraction(0)), product)
            if _is_zero(total):
                acc.pop(w, None)
            else:
                acc[w] = total
    return acc


def _as_matrix_entry(value):
    """Convert a nullspace matrix entry to ``Fraction``, or raise ``TypeError``."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, sp.Rational):
        return Fraction(int(value.p), int(value.q))
    if isinstance(value, sp.Basic):
        expanded = sp.expand(value)
        if expanded.is_Rational:
            return Fraction(int(expanded.p), int(expanded.q))
        raise TypeError(
            "solve_nullspace requires rational matrix entries; "
            f"got symbolic value {value!r}. Specialize symbolic coefficients first."
        )
    try:
        return Fraction(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "solve_nullspace requires rational matrix entries; "
            f"got {type(value).__name__}: {value!r}"
        ) from exc


class Rewriter:
    """Term rewriting system on noncommutative polynomials.

    Rules are applied at the first matching factor, and the result is reduced
    recursively. Fully reduced words are cached. Rule coefficients may be
    rational or symbolic; see :class:`~ncalg.poly.NCPoly`.

    Parameters
    ----------
    rules : dict of str to NCPoly or dict
        Each key is a word to be replaced. The value is the polynomial it
        rewrites to. Coefficients follow the same convention as
        :class:`~ncalg.poly.NCPoly`. Words on the right are expected to be
        smaller than the left-hand side in the monomial order of that
        algebra, so reduction terminates.

    Examples
    --------
    >>> from ncalg import Rewriter, word, format_poly
    >>> R = Rewriter({"dx": {"xd": 1, "": 1}})
    >>> format_poly(R.reduce(word("dx")))
    '1*1 + 1*xd'
    """

    def __init__(self, rules):
        self.rules = _as_rules(rules)
        self.cache = {}

    def reduce_word(self, text):
        """Fully reduce one word.

        Parameters
        ----------
        text : str
            Word, possibly empty.

        Returns
        -------
        dict of str to coefficient
            Reduced polynomial. Rational coefficients are ``Fraction``.
            Cached.
        """
        if text in self.cache:
            return self.cache[text]
        for i in range(len(text)):
            for lhs, rhs in self.rules.items():
                if text.startswith(lhs, i):
                    pre, suf = text[:i], text[i + len(lhs) :]
                    out = {}
                    for rw, c in rhs.items():
                        out = _dict_add(out, self.reduce_word(pre + rw + suf), c)
                    self.cache[text] = out
                    return out
        res = {text: Fraction(1)}
        self.cache[text] = res
        return res

    def reduce(self, poly):
        """Fully reduce a polynomial.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the free algebra.

        Returns
        -------
        NCPoly
            Its image in the quotient, written as an irreducible polynomial.
        """
        terms = poly.terms if isinstance(poly, NCPoly) else poly
        out = {}
        for w, c in terms.items():
            out = _dict_add(out, self.reduce_word(w), c)
        return NCPoly(out)

    def is_normal(self, text):
        """Return whether ``text`` contains no left-hand side as a factor.

        Parameters
        ----------
        text : str
            Word.

        Returns
        -------
        bool
        """
        return all(lhs not in text for lhs in self.rules)

    def ambiguities(self):
        """List overlap and inclusion ambiguities.

        An overlap is a word in which a suffix of one left-hand side is a
        prefix of another. An inclusion is a left-hand side that contains a
        different left-hand side as a contiguous factor. Self-overlaps are
        included.

        Returns
        -------
        list of tuple
            Each item is ``(kind, left_rule, right_rule, word, prefix, suffix)``.
            ``kind`` is ``"overlap"`` or ``"inclusion"``.
        """
        found = []
        keys = list(self.rules)
        for left in keys:
            for right in keys:
                for k in range(1, min(len(left), len(right))):
                    if left.endswith(right[:k]):
                        found.append(
                            (
                                "overlap",
                                left,
                                right,
                                left + right[k:],
                                left[: len(left) - k],
                                right[k:],
                            )
                        )
                if left != right and right in left:
                    found.append(("inclusion", left, right, left, "", ""))
        return found

    def check_confluence(self):
        """Test whether every ambiguity resolves.

        For each ambiguity the two one-step reductions are fully reduced and
        compared. Resolution of every ambiguity is the diamond-lemma
        hypothesis. Together with a compatible monomial order it gives unique
        normal forms.

        Returns
        -------
        ok : bool
            True when every ambiguity resolves.
        failures : list of tuple
            Unresolved ambiguities as
            ``(kind, left_rule, right_rule, word, left_normal_form, right_normal_form)``.
        count : int
            Number of ambiguities examined.
        """
        bad = []
        count = 0
        for kind, left, right, text, _pre, _suf in self.ambiguities():
            count += 1
            if kind == "overlap":
                suffix = text[len(left) :]
                prefix = text[: len(text) - len(right)]
                left_poly = _dict_mul(self.rules[left], {suffix: Fraction(1)})
                right_poly = _dict_mul({prefix: Fraction(1)}, self.rules[right])
            else:
                i = left.find(right)
                left_poly = self.rules[left]
                right_poly = _dict_mul(
                    _dict_mul({left[:i]: Fraction(1)}, self.rules[right]),
                    {left[i + len(right) :]: Fraction(1)},
                )
            left_n = self.reduce(left_poly)
            right_n = self.reduce(right_poly)
            if add(left_n, right_n, -1):
                bad.append((kind, left, right, text, left_n, right_n))
        return (not bad), bad, count

    def normal_words(self, alphabet, maxlen):
        """List irreducible words of length at most ``maxlen``.

        Parameters
        ----------
        alphabet : str
            Generators, one character each.
        maxlen : int
            Maximum length, inclusive. Length 0 (the unit) is included.

        Returns
        -------
        list of str
            Words in order of increasing length, then lexicographic order.
        """
        found = []
        for length in range(maxlen + 1):
            for letters in product(alphabet, repeat=length):
                text = "".join(letters)
                if self.is_normal(text):
                    found.append(text)
        return found


class QuotientAlgebra:
    """Free algebra modulo a rewriting system.

    Parameters
    ----------
    rewriter : Rewriter
        Rewriting system presenting the quotient.
    alphabet : str
        Generators, one character each.
    name : str, optional
        Short name. Default is the empty string.

    Examples
    --------
    >>> from ncalg import weyl_a1, word, format_poly
    >>> A = weyl_a1()
    >>> format_poly(A.reduce(word("dx")))
    '1*1 + 1*xd'
    """

    def __init__(self, rewriter, alphabet, name=""):
        self.rewriter = rewriter
        self.alphabet = alphabet
        self.name = name

    def reduce(self, poly):
        """Reduce ``poly`` to its normal form in this quotient.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the free algebra on :attr:`alphabet`.

        Returns
        -------
        NCPoly
        """
        return self.rewriter.reduce(poly)

    def normal_words(self, maxlen, alphabet=None):
        """Irreducible words of length at most ``maxlen``.

        Parameters
        ----------
        maxlen : int
            Maximum length.
        alphabet : str, optional
            Alphabet to enumerate. Default is this algebra's generators.

        Returns
        -------
        list of str
        """
        return self.rewriter.normal_words(alphabet or self.alphabet, maxlen)

    def ambiguities(self):
        """Return the rewriting ambiguities. See :meth:`Rewriter.ambiguities`.

        Returns
        -------
        list of tuple
        """
        return self.rewriter.ambiguities()

    def check_confluence(self):
        """Return the diamond-lemma report. See :meth:`Rewriter.check_confluence`.

        Returns
        -------
        ok : bool
        failures : list
        count : int
        """
        return self.rewriter.check_confluence()

    def commutator(self, left, right):
        """Reduced commutator.

        Parameters
        ----------
        left, right : NCPoly or dict
            Polynomials.

        Returns
        -------
        NCPoly
        """
        from ncalg.poly import comm

        return self.reduce(comm(left, right))


def solve_nullspace(rows, ncols):
    """Right nullspace of a rational matrix, by Gaussian elimination.

    Symbolic matrix entries are not supported. Pass rational values, or
    specialize parameters before calling this function.

    Parameters
    ----------
    rows : sequence of sequence of rational
        Matrix stored by rows. Each row must have length ``ncols``.
        Entries must convert to ``Fraction``. A symbolic entry raises
        ``TypeError``.
    ncols : int
        Number of columns.

    Returns
    -------
    list of list of Fraction
        One vector for each free variable. The free coordinate is 1 and each
        pivot coordinate is the solved value.

    Raises
    ------
    TypeError
        If any entry is symbolic or otherwise not rational.
    """
    matrix = [[_as_matrix_entry(v) for v in row] for row in rows]
    pivots = []
    row_index = 0
    for col in range(ncols):
        pivot = next((i for i in range(row_index, len(matrix)) if matrix[i][col] != 0), None)
        if pivot is None:
            continue
        matrix[row_index], matrix[pivot] = matrix[pivot], matrix[row_index]
        scale = matrix[row_index][col]
        matrix[row_index] = [v / scale for v in matrix[row_index]]
        for i in range(len(matrix)):
            if i != row_index and matrix[i][col] != 0:
                factor = matrix[i][col]
                matrix[i] = [a - factor * b for a, b in zip(matrix[i], matrix[row_index])]
        pivots.append(col)
        row_index += 1
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for free_col in free:
        vec = [Fraction(0)] * ncols
        vec[free_col] = Fraction(1)
        for i, col in enumerate(pivots):
            vec[col] = -matrix[i][free_col]
        basis.append(vec)
    return basis


def centralizer(algebra, maxlen, generators):
    """Basis of normal polynomials of length at most ``maxlen`` commuting with each generator.

    The linear algebra is rational. If a reduced commutator has a symbolic
    coefficient, ``TypeError`` is raised. Specialize parameters first.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient in which commutators are reduced.
    maxlen : int
        Maximum word length of the unknown polynomial.
    generators : sequence of str
        Letters the unknown must commute with.

    Returns
    -------
    words : list of str
        Normal words of length at most ``maxlen``, in column order.
    vectors : list of list of Fraction
        Nullspace basis. A vector ``(c_w)`` is the element ``sum c_w w``.

    Raises
    ------
    TypeError
        If a reduced commutator has a symbolic coefficient.
    """
    basis = algebra.normal_words(maxlen)
    columns = []
    for text in basis:
        columns.append([algebra.commutator(word(gen), word(text)) for gen in generators])
    output_words = sorted({key for col in columns for poly in col for key in poly})
    rows = []
    for key in output_words:
        for gen_index in range(len(generators)):
            rows.append([col[gen_index].get(key, 0) for col in columns])
    if not rows:
        rows = [[0] * len(basis)]
    try:
        return basis, solve_nullspace(rows, len(basis))
    except TypeError as exc:
        raise TypeError(
            "centralizer requires rational coefficients in the reduced "
            "commutators; specialize symbolic parameters first"
        ) from exc


def count_normal_by_length(algebra, maxlen):
    """Number of irreducible words of each length from 0 through ``maxlen``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient whose normal words are counted.
    maxlen : int
        Maximum length.

    Returns
    -------
    list of int
        ``counts[L]`` is the number of normal words of length ``L``.
        For the Weyl algebra on four generators this is ``binom(L + 3, 3)``.
    """
    words = algebra.normal_words(maxlen)
    return [sum(1 for w in words if len(w) == length) for length in range(maxlen + 1)]
