"""Confluence and termination diagnostics for rewriting systems.

Each question is classified as ``verified``, ``failed``, or ``unknown``.
A bounded check that cannot prove the property is reported as ``unknown``.
"""

from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly
from ncalg.rewrite import Rewriter, deglex


def _symbolic_rules(rewriter):
    for rhs in rewriter.rules.values():
        for coeff in rhs.values():
            if isinstance(coeff, sp.Basic) and not coeff.is_Rational:
                return True
            if not isinstance(coeff, (int, Fraction)) and not (
                isinstance(coeff, sp.Basic) and coeff.is_Rational
            ):
                return True
    return False


def _known_well_order(order):
    if order is None:
        return False
    if order.kind not in {"deglex", "weighted"}:
        return False
    return all(weight > 0 for weight in order.weights.values())


def diagnose_rewriting(system, order=None, alphabet=None):
    """Classify confluence and termination of a rewriting system.

    Confluence is ``verified`` when every current ambiguity resolves,
    ``failed`` when an overlap has two normal forms, and ``unknown`` when
    the coefficients are symbolic. Termination is ``verified`` only for a
    degree-lexicographic order with positive weights in which every
    right-hand side word is strictly smaller than its left-hand side.
    A bounded admissibility check alone yields ``unknown``.

    Parameters
    ----------
    system : Rewriter or QuotientAlgebra
        Rewriting system.
    order : MonomialOrder, optional
        Order used for the termination question. Default is degree
        lexicographic order on ``alphabet``.
    alphabet : str, optional
        Generators. Taken from the system when omitted.

    Returns
    -------
    dict
        Records ``confluence`` and ``termination``, plus the examined overlaps.
    """
    rewriter = system.rewriter if hasattr(system, "rewriter") else system
    if alphabet is None:
        alphabet = getattr(system, "alphabet", None) or "".join(
            sorted({ch for lhs in rewriter.rules for ch in lhs})
        )
    if order is None:
        order = deglex(alphabet)
    overlaps = [item[3] for item in rewriter.ambiguities()]
    if _symbolic_rules(rewriter):
        confluence = {
            "status": "unknown",
            "reason": "symbolic coefficients are outside the rational confluence check",
        }
    else:
        ok, failures, count = rewriter.check_confluence()
        if ok:
            confluence = {"status": "verified", "ambiguities": count}
        else:
            kind, left, right, word, left_nf, right_nf = failures[0]
            confluence = {
                "status": "failed",
                "overlap": word,
                "left_rule": left,
                "right_rule": right,
                "left_normal_form": NCPoly(left_nf) if not isinstance(left_nf, NCPoly) else left_nf,
                "right_normal_form": NCPoly(right_nf) if not isinstance(right_nf, NCPoly) else right_nf,
            }
    termination = _termination(rewriter, order)
    return {
        "confluence": confluence,
        "termination": termination,
        "overlaps": overlaps,
    }


def _termination(rewriter, order):
    offending = None
    for lhs, rhs in rewriter.rules.items():
        for text in rhs:
            if order.compare(text, lhs) >= 0:
                offending = (lhs, text)
                break
        if offending:
            break
    if offending:
        return {
            "status": "failed",
            "rule": offending[0],
            "rhs_word": offending[1],
            "reason": "a right-hand side word is not smaller than the left-hand side",
        }
    if _known_well_order(order):
        return {
            "status": "verified",
            "reason": "positive degree-lexicographic order and strictly decreasing rules",
        }
    bounded = order.is_admissible(maxlen=4)
    return {
        "status": "unknown",
        "reason": (
            "only a bounded admissibility check is available"
            if bounded
            else "the order is not a proved well-order"
        ),
        "bounded_admissible": bounded,
    }
