"""Hopf operations on the free algebra and on enveloping algebras.

Letters are primitive by default: ``Delta(x) = x tensor 1 + 1 tensor x``.
Letters listed in ``grouplike`` satisfy ``Delta(g) = g tensor g``. The
tensor square is stored as pairs of words, so a separate tensor-product
algebra is not required.
"""

from __future__ import annotations

from fractions import Fraction

from ncalg.poly import NCPoly, _as_coeff, _is_zero, _mul_coeff, reverse, word


def _grouplike_map(grouplike):
    if grouplike is None:
        return {}
    if isinstance(grouplike, dict):
        return dict(grouplike)
    return {letter: None for letter in grouplike}


class TensorWord:
    """Element of ``A tensor A``.

    Terms are pairs of words ``(left, right)`` with a coefficient. The empty
    word is the unit of each factor.

    Parameters
    ----------
    terms : dict of tuple of str to coefficient, optional
        Mapping ``(left, right) -> coefficient``.
    """

    def __init__(self, terms=None):
        self.terms = {}
        if terms:
            data = terms.terms if isinstance(terms, TensorWord) else terms
            for key, coeff in data.items():
                self._add_term(key, coeff)

    def _add_term(self, key, coeff):
        coeff = _as_coeff(coeff)
        total = self.terms.get(key, Fraction(0))
        if isinstance(total, Fraction) and isinstance(coeff, Fraction):
            total = total + coeff
        else:
            total = _as_coeff(total) + _as_coeff(coeff)
            total = _as_coeff(total)
        if _is_zero(total):
            self.terms.pop(key, None)
        else:
            self.terms[key] = total

    def __eq__(self, other):
        if isinstance(other, TensorWord):
            return self.terms == other.terms
        return NotImplemented

    def __bool__(self):
        return bool(self.terms)

    def __add__(self, other):
        out = TensorWord(self.terms)
        for key, coeff in other.terms.items():
            out._add_term(key, coeff)
        return out

    def __mul__(self, other):
        if isinstance(other, TensorWord):
            out = TensorWord()
            for (left1, right1), coeff1 in self.terms.items():
                for (left2, right2), coeff2 in other.terms.items():
                    out._add_term(
                        (left1 + left2, right1 + right2),
                        _mul_coeff(coeff1, coeff2),
                    )
            return out
        out = TensorWord()
        for key, coeff in self.terms.items():
            out._add_term(key, _mul_coeff(coeff, _as_coeff(other)))
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __repr__(self):
        if not self.terms:
            return "0"
        parts = []
        for left, right in sorted(self.terms):
            parts.append(f"{self.terms[(left, right)]}*({left or '1'}⊗{right or '1'})")
        return " + ".join(parts)


def _letter_coproduct(letter, grouplike):
    if letter in grouplike:
        return TensorWord({(letter, letter): 1})
    return TensorWord({(letter, ""): 1, ("", letter): 1})


def coproduct(poly, grouplike=()) -> TensorWord:
    """Coproduct of a polynomial.

    The coproduct is the algebra map determined by the values on letters.
    For primitive ``x`` and ``y``,
    ``Delta(x y) = xy tensor 1 + x tensor y + y tensor x + 1 tensor xy``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    grouplike : sequence or dict, optional
        Grouplike letters. A dict may map a letter to its inverse letter.

    Returns
    -------
    TensorWord
    """
    grouplike = _grouplike_map(grouplike)
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = TensorWord()
    for text, coeff in terms.items():
        image = TensorWord({("", ""): 1})
        for letter in text:
            image = image * _letter_coproduct(letter, grouplike)
        out = out + image * coeff
    return out


def counit(poly, grouplike=()):
    """Counit of a polynomial.

    Primitive letters map to 0, grouplike letters map to 1, and the unit
    maps to 1.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    grouplike : sequence or dict, optional
        Grouplike letters.

    Returns
    -------
    coefficient
    """
    grouplike = _grouplike_map(grouplike)
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    total = Fraction(0)
    for text, coeff in terms.items():
        value = _as_coeff(coeff)
        for letter in text:
            value = _mul_coeff(value, 1 if letter in grouplike else 0)
            if _is_zero(value):
                break
        if isinstance(total, Fraction) and isinstance(value, Fraction):
            total = total + value
        else:
            total = _as_coeff(total) + _as_coeff(value)
    return _as_coeff(total)


def antipode(poly, grouplike=()) -> NCPoly:
    """Antipode of a polynomial.

    The antipode is an anti-automorphism. Primitive letters change sign and
    words are reversed. A grouplike letter is sent to its inverse letter
    when that inverse is declared.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    grouplike : sequence or dict, optional
        Grouplike letters, optionally mapped to inverse letters.

    Returns
    -------
    NCPoly
    """
    grouplike = _grouplike_map(grouplike)
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCPoly()
    for text, coeff in terms.items():
        image = word("")
        for letter in text:
            if letter in grouplike:
                inverse = grouplike[letter]
                if not inverse:
                    raise ValueError(
                        f"antipode of grouplike letter {letter!r} needs an inverse letter"
                    )
                image = word(inverse) * image
            else:
                image = (-word(letter)) * image
        out = out + image * coeff
    return out


def _coproduct_on_tensor_left(tensor, grouplike):
    """Apply ``Delta tensor id``."""
    out = {}
    for (left, right), coeff in tensor.terms.items():
        image = coproduct(word(left), grouplike)
        for (first, second), value in image.terms.items():
            key = (first, second, right)
            out[key] = out.get(key, 0) + coeff * value
    return {key: coeff for key, coeff in out.items() if not _is_zero(_as_coeff(coeff))}


def _coproduct_on_tensor_right(tensor, grouplike):
    """Apply ``id tensor Delta``."""
    out = {}
    for (left, right), coeff in tensor.terms.items():
        image = coproduct(word(right), grouplike)
        for (first, second), value in image.terms.items():
            key = (left, first, second)
            out[key] = out.get(key, 0) + coeff * value
    return {key: coeff for key, coeff in out.items() if not _is_zero(_as_coeff(coeff))}


def check_coassociativity(poly, grouplike=()) -> bool:
    """Return whether ``(Delta tensor id) Delta = (id tensor Delta) Delta``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    grouplike : sequence or dict, optional
        Grouplike letters.

    Returns
    -------
    bool
    """
    delta = coproduct(poly, grouplike)
    return _coproduct_on_tensor_left(delta, grouplike) == _coproduct_on_tensor_right(
        delta, grouplike
    )


def _multiply_tensor_by_poly(tensor, poly, side):
    out = TensorWord()
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    for (left, right), coeff in tensor.terms.items():
        for text, value in terms.items():
            if side == "left":
                out._add_term((text + left, right), _mul_coeff(coeff, value))
            else:
                out._add_term((left, right + text), _mul_coeff(coeff, value))
    return out


def check_antipode_axiom(poly, grouplike=()) -> bool:
    """Return whether ``m (S tensor id) Delta = eta eps = m (id tensor S) Delta``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    grouplike : sequence or dict, optional
        Grouplike letters.

    Returns
    -------
    bool
    """
    delta = coproduct(poly, grouplike)
    left = NCPoly()
    right = NCPoly()
    for (first, second), coeff in delta.terms.items():
        left = left + antipode(word(first), grouplike) * word(second) * coeff
        right = right + word(first) * antipode(word(second), grouplike) * coeff
    expected = word("", counit(poly, grouplike))
    return left == expected and right == expected


def _reduce_tensor(tensor, algebra):
    out = TensorWord()
    for (left, right), coeff in tensor.terms.items():
        left_nf = algebra.reduce(word(left))
        right_nf = algebra.reduce(word(right))
        for left_word, left_coeff in left_nf.terms.items():
            for right_word, right_coeff in right_nf.terms.items():
                out._add_term(
                    (left_word, right_word),
                    _mul_coeff(_mul_coeff(coeff, left_coeff), right_coeff),
                )
    return out


def check_hopf_descends(algebra, grouplike=()):
    """Check that the coproduct of each relation vanishes in the tensor square.

    Each factor is reduced with the rewriting rules of ``algebra``. The
    primitive Hopf structure descends to enveloping algebras such as
    :func:`~ncalg.algebras.heisenberg`, and does not descend to
    :func:`~ncalg.algebras.toeplitz`.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient whose relations are tested.
    grouplike : sequence or dict, optional
        Grouplike letters.

    Returns
    -------
    ok : bool
    failures : list of tuple
        Each item is ``(lhs, rhs, reduced_coproduct)``.
    """
    failures = []
    for lhs, rhs in algebra.rewriter.rules.items():
        relation = word(lhs) - NCPoly(rhs)
        image = _reduce_tensor(coproduct(relation, grouplike), algebra)
        if image:
            failures.append((lhs, NCPoly(rhs), image))
    return (not failures), failures
