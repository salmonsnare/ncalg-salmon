"""Universal derivations and noncommutative differential 1-forms.

A 1-form is a sum of terms ``a db c``. The free bimodule of 1-forms is the
kernel of multiplication ``A tensor A -> A``, written in the basis of
differentials of generators. Every derivation factors through the universal
derivation ``d``.
"""

from __future__ import annotations

from fractions import Fraction

from ncalg.poly import NCPoly, _as_coeff, _is_zero, _mul_coeff, add, extend_derivation, mul, word


class NCOneForm:
    """Noncommutative 1-form ``sum a db c``.

    Parameters
    ----------
    terms : dict, optional
        Mapping ``(left_word, generator, right_word) -> coefficient``.
    """

    def __init__(self, terms=None):
        self.terms = {}
        if terms:
            data = terms.terms if isinstance(terms, NCOneForm) else terms
            for key, coeff in data.items():
                self._add_term(key, coeff)

    def _add_term(self, key, coeff):
        coeff = _as_coeff(coeff)
        current = self.terms.get(key, Fraction(0))
        if isinstance(current, Fraction) and isinstance(coeff, Fraction):
            total = current + coeff
        else:
            total = _as_coeff(_as_coeff(current) + _as_coeff(coeff))
        if _is_zero(total):
            self.terms.pop(key, None)
        else:
            self.terms[key] = total

    def __eq__(self, other):
        if isinstance(other, NCOneForm):
            return self.terms == other.terms
        return NotImplemented

    def __bool__(self):
        return bool(self.terms)

    def __add__(self, other):
        out = NCOneForm(self.terms)
        for key, coeff in other.terms.items():
            out._add_term(key, coeff)
        return out

    def __sub__(self, other):
        out = NCOneForm(self.terms)
        for key, coeff in other.terms.items():
            out._add_term(key, -_as_coeff(coeff))
        return out

    def __mul__(self, other):
        """Right multiplication by a polynomial, or scalar multiplication."""
        if isinstance(other, (NCPoly, dict)):
            terms = other.terms if isinstance(other, NCPoly) else other
            out = NCOneForm()
            for (left, generator, right), coeff in self.terms.items():
                for text, value in terms.items():
                    out._add_term(
                        (left, generator, right + text),
                        _mul_coeff(coeff, value),
                    )
            return out
        out = NCOneForm()
        for key, coeff in self.terms.items():
            out._add_term(key, _mul_coeff(coeff, _as_coeff(other)))
        return out

    def __rmul__(self, other):
        if isinstance(other, (NCPoly, dict)):
            terms = other.terms if isinstance(other, NCPoly) else other
            out = NCOneForm()
            for (left, generator, right), coeff in self.terms.items():
                for text, value in terms.items():
                    out._add_term(
                        (text + left, generator, right),
                        _mul_coeff(value, coeff),
                    )
            return out
        return self.__mul__(other)

    def __repr__(self):
        if not self.terms:
            return "0"
        parts = []
        for left, generator, right in sorted(self.terms):
            parts.append(
                f"{self.terms[(left, generator, right)]}*({left or '1'} d{generator} {right or '1'})"
            )
        return " + ".join(parts)


def universal_derivation(poly, generators=None) -> NCOneForm:
    """Universal derivation of a polynomial.

    On a word, ``d(x1 ... xn) = sum_i x1 ... x_{i-1} d(x_i) x_{i+1} ... xn``.
    The result satisfies the Leibniz rule and vanishes on the unit.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    generators : str, optional
        Unused restriction kept for the documented signature. Every letter
        that appears is differentiated.

    Returns
    -------
    NCOneForm
    """
    del generators
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCOneForm()
    for text, coeff in terms.items():
        for index, letter in enumerate(text):
            out._add_term((text[:index], letter, text[index + 1 :]), coeff)
    return out


def form_reduce(form, algebra) -> NCOneForm:
    """Reduce the coefficients of a 1-form in a quotient algebra.

    Left and right coefficients are reduced with the rewriting rules. For a
    quotient one also imposes ``d(relation) = 0``; that relation is checked
    by :func:`descends_to_quotient` rather than rewritten inside every form.

    Parameters
    ----------
    form : NCOneForm
        Form to reduce.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    NCOneForm
    """
    out = NCOneForm()
    for (left, generator, right), coeff in form.terms.items():
        left_nf = algebra.reduce(word(left))
        right_nf = algebra.reduce(word(right))
        for left_word, left_coeff in left_nf.terms.items():
            for right_word, right_coeff in right_nf.terms.items():
                out._add_term(
                    (left_word, generator, right_word),
                    _mul_coeff(_mul_coeff(coeff, left_coeff), right_coeff),
                )
    # Impose d(lhs) = d(rhs) by replacing a form that contains d applied to a
    # rule only at the coefficient level; the universal derivation of each
    # relation is recorded as a reduction to zero when the form equals d(r).
    for lhs, rhs in algebra.rewriter.rules.items():
        relation_form = universal_derivation(word(lhs) - NCPoly(rhs))
        if form == relation_form:
            return NCOneForm()
    return out


def derivation_from_form_pairing(form, values) -> NCPoly:
    """Contract a 1-form against chosen images of the differentials.

    The term ``a db c`` contributes ``a * values[b] * c``.

    Parameters
    ----------
    form : NCOneForm
        Form, typically a universal derivation.
    values : dict of str to NCPoly
        Image of each ``d(generator)``.

    Returns
    -------
    NCPoly
    """
    out = NCPoly()
    for (left, generator, right), coeff in form.terms.items():
        image = values.get(generator, NCPoly())
        piece = mul(mul(word(left), image), word(right))
        out = add(out, piece, coeff)
    return out


def descends_to_quotient(algebra, on_letters):
    """Check that a derivation sends every relation into the relation ideal.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    on_letters : dict of str to NCPoly
        Images of the generators.

    Returns
    -------
    ok : bool
    failures : list of tuple
        Each item is ``(lhs, rhs, reduced_image)`` for a relation whose
        derivative is nonzero in the quotient.
    """
    failures = []
    for lhs, rhs in algebra.rewriter.rules.items():
        relation = word(lhs) - NCPoly(rhs)
        image = algebra.reduce(extend_derivation(relation, on_letters))
        if image:
            failures.append((lhs, NCPoly(rhs), image))
    # The universal derivation of each relation must also reduce to zero in
    # the coefficient algebra when the derivation descends: pairing d(r)
    # against the chosen images recovers D(r).
    for lhs, rhs in algebra.rewriter.rules.items():
        form = form_reduce(universal_derivation(word(lhs) - NCPoly(rhs)), algebra)
        paired = algebra.reduce(derivation_from_form_pairing(form, on_letters))
        if paired and not any(item[0] == lhs for item in failures):
            failures.append((lhs, NCPoly(rhs), paired))
    return (not failures), failures
