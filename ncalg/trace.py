"""Reduction traces and equality certificates for rewriting systems."""

from __future__ import annotations

from ncalg.poly import NCPoly, add, mul, word


class RewriteStep:
    """One replacement of a left-hand side inside a polynomial.

    Parameters
    ----------
    position : int
        Start index of the replaced factor in the rewritten word.
    lhs : str
        Left-hand side of the rule.
    rhs : NCPoly
        Right-hand side of the rule.
    before : NCPoly
        Polynomial before the replacement.
    after : NCPoly
        Polynomial after the replacement and collection of like terms.
    """

    def __init__(self, position, lhs, rhs, before, after):
        self.position = position
        self.lhs = lhs
        self.rhs = rhs if isinstance(rhs, NCPoly) else NCPoly(rhs)
        self.before = before if isinstance(before, NCPoly) else NCPoly(before)
        self.after = after if isinstance(after, NCPoly) else NCPoly(after)


class ReductionTrace:
    """Sequence of rewrite steps from an input to a normal form.

    Parameters
    ----------
    input : NCPoly
        Polynomial before reduction.
    steps : list of RewriteStep
        Recorded replacements.
    normal_form : NCPoly
        Claimed normal form.
    """

    def __init__(self, input, steps, normal_form):
        self.input = input if isinstance(input, NCPoly) else NCPoly(input)
        self.steps = list(steps)
        self.normal_form = (
            normal_form if isinstance(normal_form, NCPoly) else NCPoly(normal_form)
        )

    def verify(self, rewriter) -> bool:
        """Return whether the recorded steps replay to the claimed normal form."""
        current = NCPoly(self.input.terms)
        for step in self.steps:
            if step.before.terms != current.terms:
                return False
            replayed = _apply_step(current, step, rewriter)
            if replayed is None or replayed.terms != step.after.terms:
                return False
            current = replayed
        if current.terms != self.normal_form.terms:
            return False
        return all(rewriter.is_normal(text) for text in current.terms)


def _apply_step(poly, step, rewriter):
    if step.lhs not in rewriter.rules:
        return None
    if NCPoly(rewriter.rules[step.lhs]).terms != step.rhs.terms:
        return None
    target = None
    for text in poly.terms:
        if step.position + len(step.lhs) <= len(text) and text.startswith(
            step.lhs, step.position
        ):
            target = text
            break
    if target is None:
        return None
    coeff = poly.terms[target]
    rest = NCPoly({w: c for w, c in poly.terms.items() if w != target})
    pre, suf = target[: step.position], target[step.position + len(step.lhs) :]
    replacement = mul(mul(word(pre), step.rhs), word(suf))
    return add(rest, replacement * coeff)


def reduce_with_trace(poly, rewriter):
    """Reduce ``poly`` and record every rewrite step.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    rewriter : Rewriter or QuotientAlgebra
        Rewriting system. A quotient algebra uses its rewriter.

    Returns
    -------
    normal_form : NCPoly
        Reduced polynomial.
    trace : ReductionTrace
        Steps from the input to the normal form.
    """
    if hasattr(rewriter, "rewriter"):
        rewriter = rewriter.rewriter
    current = poly if isinstance(poly, NCPoly) else NCPoly(poly)
    steps = []
    # Reduce one word occurrence at a time, leftmost word first.
    guard = 0
    while True:
        guard += 1
        if guard > 10000:
            raise RuntimeError("reduction trace exceeded the step limit")
        chosen = None
        for text in sorted(current.terms, key=lambda item: (len(item), item)):
            matched = rewriter._first_match(text)
            if matched is not None:
                chosen = (text, matched)
                break
        if chosen is None:
            break
        text, (position, lhs) = chosen
        rhs = NCPoly(rewriter.rules[lhs])
        before = NCPoly(current.terms)
        coeff = current.terms[text]
        rest_terms = {w: c for w, c in current.terms.items() if w != text}
        pre, suf = text[:position], text[position + len(lhs) :]
        replacement = mul(mul(word(pre), rhs), word(suf))
        current = add(NCPoly(rest_terms), replacement * coeff)
        steps.append(RewriteStep(position, lhs, rhs, before, NCPoly(current.terms)))
    return current, ReductionTrace(poly if isinstance(poly, NCPoly) else NCPoly(poly), steps, current)


def equal_in_quotient(left, right, algebra):
    """Reduce both sides and return equality with the two traces.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials.
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    equal : bool
        True when the normal forms agree.
    left_trace, right_trace : ReductionTrace
        Traces of the two reductions.
    """
    left_nf, left_trace = reduce_with_trace(left, algebra)
    right_nf, right_trace = reduce_with_trace(right, algebra)
    return left_nf.terms == right_nf.terms, left_trace, right_trace
