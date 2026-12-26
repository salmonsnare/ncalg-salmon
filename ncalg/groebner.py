"""Gröbner basis results with an explicit completeness status.

Only status ``complete`` means that the returned set is a Gröbner basis.
A degree limit, a rule limit, or an unfinished search returns ``partial``.
"""

from __future__ import annotations

from ncalg.ideals import left_groebner_basis, reduce_left, right_groebner_basis
from ncalg.poly import NCPoly, word
from ncalg.rewrite import Rewriter, complete, deglex


class GroebnerResult:
    """Result of a Gröbner basis computation.

    Parameters
    ----------
    status : str
        ``complete``, ``partial``, or ``failed``.
    basis : list of NCPoly
        Current basis.
    reason : str
        Why the search stopped.
    """

    def __init__(self, status, basis, reason):
        self.status = status
        self.basis = list(basis)
        self.reason = reason

    def __repr__(self):
        return f"GroebnerResult(status={self.status!r}, size={len(self.basis)})"


def require_complete_basis(result):
    """Return the basis only when the status is ``complete``.

    Parameters
    ----------
    result : GroebnerResult
        Computation result.

    Returns
    -------
    list of NCPoly
    """
    if not isinstance(result, GroebnerResult) or result.status != "complete":
        raise ValueError("a complete Groebner basis is required")
    return list(result.basis)


def left_groebner_basis_result(algebra, generators, order="degrevlex", max_degree=None):
    """Left Gröbner basis with a completeness status.

    A finite search with no degree cutoff is reported as ``complete``.
    Passing ``max_degree`` discards some S-polynomials, so the status is
    ``partial``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    generators : sequence of NCPoly
        Ideal generators.
    order : str, optional
        Monomial order.
    max_degree : int, optional
        Degree cutoff.

    Returns
    -------
    GroebnerResult
    """
    basis = left_groebner_basis(algebra, generators, order=order, max_degree=max_degree)
    if max_degree is not None:
        return GroebnerResult("partial", basis, f"degree cutoff {max_degree}")
    return GroebnerResult("complete", basis, "critical pairs exhausted")


def right_groebner_basis_result(algebra, generators, order="degrevlex", max_degree=None):
    """Right Gröbner basis with a completeness status.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    generators : sequence of NCPoly
        Ideal generators.
    order : str, optional
        Monomial order.
    max_degree : int, optional
        Degree cutoff.

    Returns
    -------
    GroebnerResult
    """
    basis = right_groebner_basis(algebra, generators, order=order, max_degree=max_degree)
    if max_degree is not None:
        return GroebnerResult("partial", basis, f"degree cutoff {max_degree}")
    return GroebnerResult("complete", basis, "critical pairs exhausted")


def _monic(poly, order):
    if not poly.terms:
        return poly
    lead = max(poly.terms, key=order.key)
    coeff = poly.terms[lead]
    return poly * (1 / coeff)


def free_groebner_basis(generators, alphabet, order=None, max_degree=None, max_rules=40):
    """Two-sided Gröbner basis of an ideal in the free algebra.

    Generators are oriented and completed. The status is ``complete`` only
    when completion reports a confluent system and no degree cutoff was
    applied. Only status ``complete`` means the returned set is a Gröbner
    basis.

    Parameters
    ----------
    generators : sequence of NCPoly
        Ideal generators.
    alphabet : str
        Free-algebra generators.
    order : MonomialOrder, optional
        Monomial order. Default is degree-lexicographic order.
    max_degree : int, optional
        If given, the search is truncated and the status is ``partial``.
    max_rules : int, optional
        Completion rule limit.

    Returns
    -------
    GroebnerResult
    """
    if order is None:
        order = deglex(alphabet)
    rules = {}
    for generator in generators:
        poly = generator if isinstance(generator, NCPoly) else NCPoly(generator)
        if not poly.terms:
            continue
        if max_degree is not None and max(len(text) for text in poly.terms) > max_degree:
            return GroebnerResult("partial", [poly], f"degree cutoff {max_degree}")
        lead = max(poly.terms, key=order.key)
        coeff = poly.terms[lead]
        rhs = {
            text: -value / coeff
            for text, value in poly.terms.items()
            if text != lead
        }
        rules[lead] = rhs
    result = complete(rules, alphabet, order=order, max_rules=max_rules, max_iterations=40)
    basis = []
    for lhs, rhs in result.rewriter.rules.items():
        basis.append(_monic(word(lhs) - NCPoly(rhs), order))
    if max_degree is not None:
        return GroebnerResult("partial", basis, f"degree cutoff {max_degree}")
    if result.status == "confluent" and len(result.rewriter.rules) <= max_rules:
        return GroebnerResult("complete", basis, "completion confluent")
    return GroebnerResult("partial", basis, "completion limit")


def reduces_to_zero(poly, result, algebra, order="degrevlex"):
    """Return whether ``poly`` reduces to zero against a left basis.

    Parameters
    ----------
    poly : NCPoly
        Polynomial.
    result : GroebnerResult
        Basis result.
    algebra : QuotientAlgebra
        Quotient.
    order : str, optional
        Monomial order.

    Returns
    -------
    bool
    """
    return not reduce_left(poly, result.basis, algebra, order)
