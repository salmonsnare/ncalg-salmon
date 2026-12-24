"""Lie, Jordan, and Leibniz diagnostics for bilinear brackets.

The commutator of an associative algebra is a Lie bracket. The
anticommutator is a Jordan product. A Leibniz (Loday) bracket satisfies the
Jacobi identity written without skew-symmetry. Each check reduces values
when a reducer is supplied, and reports a witness when an identity fails.
"""

from __future__ import annotations

import sympy as sp

from ncalg.poly import NCPoly, add, comm, mul, power


def _as_value(value):
    if isinstance(value, dict):
        return NCPoly(value)
    return value


def _reduce_value(value, algebra):
    value = _as_value(value)
    if algebra is None:
        return value
    if hasattr(algebra, "reduce") and isinstance(value, (NCPoly, dict)):
        return algebra.reduce(value)
    return value


def _is_zero_value(value, algebra=None):
    value = _reduce_value(value, algebra)
    if isinstance(value, NCPoly):
        return not value
    if isinstance(value, dict):
        return not NCPoly(value)
    if value == 0:
        return True
    try:
        return sp.expand(value) == 0
    except (TypeError, ValueError, AttributeError):
        return False


def _square(element, reducer=None):
    if isinstance(element, (NCPoly, dict)):
        return power(element, 2, reducer)
    return element * element


def _add_values(left, right, coeff=1):
    left = _as_value(left)
    right = _as_value(right)
    if isinstance(left, NCPoly) or isinstance(right, NCPoly):
        return add(left, right, coeff)
    if coeff == 1:
        return left + right
    if coeff == -1:
        return left - right
    return left + coeff * right


def jacobiator(bracket, a, b, c):
    """Jacobiator ``[a, [b, c]] - [[a, b], c] - [b, [a, c]]``.

    For a skew-symmetric bracket this is equivalent to the cyclic sum
    ``[a, [b, c]] + [b, [c, a]] + [c, [a, b]]``.

    Parameters
    ----------
    bracket : callable
        Bilinear bracket ``(x, y) -> [x, y]``.
    a, b, c :
        Elements.

    Returns
    -------
    residual
        Zero when the Jacobi identity holds on these inputs.
    """
    return _add_values(
        _add_values(bracket(a, bracket(b, c)), bracket(bracket(a, b), c), -1),
        bracket(b, bracket(a, c)),
        -1,
    )


def jordan_identity_residual(product, a, b):
    """Jordan residual ``(a*b)*a^2 - a*(b*a^2)``.

    Parameters
    ----------
    product : callable
        Bilinear product.
    a, b :
        Elements.

    Returns
    -------
    residual
        Zero when the Jordan identity holds on these inputs.
    """
    a2 = _square(a)
    left = product(product(a, b), a2)
    right = product(a, product(b, a2))
    return _add_values(left, right, -1)


def leibniz_residual(bracket, a, b, c):
    """Leibniz residual ``[a, [b, c]] - [[a, b], c] - [b, [a, c]]``.

    Skew-symmetry is not assumed. A left Leibniz algebra satisfies this
    identity.

    Parameters
    ----------
    bracket : callable
        Bilinear bracket.
    a, b, c :
        Elements.

    Returns
    -------
    residual
    """
    return jacobiator(bracket, a, b, c)


def commutator_bracket(reducer=None):
    """Return the commutator bracket ``(a, b) -> a b - b a``.

    Parameters
    ----------
    reducer : object, optional
        Object with a ``reduce`` method. When given, the commutator is
        reduced.

    Returns
    -------
    callable
    """

    def bracket(left, right):
        value = comm(left, right)
        if reducer is not None:
            value = reducer.reduce(value)
        return value

    return bracket


def anticommutator(a, b) -> NCPoly:
    """Anticommutator ``a b + b a``.

    Parameters
    ----------
    a, b : NCPoly or dict
        Polynomials.

    Returns
    -------
    NCPoly
    """
    return add(mul(a, b), mul(b, a))


def _sample_list(samples):
    if isinstance(samples, (NCPoly, dict, sp.Basic)):
        return [samples]
    return list(samples)


def check_bracket_type(bracket, samples, algebra=None, kind="lie"):
    """Check whether ``bracket`` is Lie, Jordan, or Leibniz on ``samples``.

    Identities are evaluated on normal forms when ``algebra`` is given.
    Failures are returned with the inputs that witness them. The Lie check
    tests skew-symmetry first, then the Jacobi identity. The Jordan check
    tests commutativity of the product, then the Jordan identity. The
    Leibniz check tests the Jacobi identity without skew-symmetry.

    Parameters
    ----------
    bracket : callable
        Bilinear operation.
    samples : sequence
        Elements to test. Random polynomials from
        :func:`~ncalg.poly.rand_poly` or a user list are both accepted.
    algebra : object, optional
        Reducer with a ``reduce`` method, such as a quotient algebra.
    kind : str, optional
        One of ``"lie"``, ``"jordan"``, ``"leibniz"``. Default ``"lie"``.

    Returns
    -------
    ok : bool
        True when every checked identity holds on the samples.
    failures : list of tuple
        Each item is ``(identity, inputs, residual)``.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three names.
    """
    if kind not in {"lie", "jordan", "leibniz"}:
        raise ValueError(f"kind must be 'lie', 'jordan', or 'leibniz'; got {kind!r}")
    elements = _sample_list(samples)
    failures = []

    def record(identity, inputs, residual):
        reduced = _reduce_value(residual, algebra)
        if not _is_zero_value(reduced, algebra=None):
            failures.append((identity, inputs, reduced))

    if kind == "lie":
        for a in elements:
            record("alternating", (a, a), bracket(a, a))
        for i, a in enumerate(elements):
            for b in elements[i:]:
                skew = _add_values(bracket(a, b), bracket(b, a))
                record("skew", (a, b), skew)
        for a in elements:
            for b in elements:
                for c in elements:
                    record("jacobi", (a, b, c), jacobiator(bracket, a, b, c))
    elif kind == "jordan":
        for a in elements:
            for b in elements:
                comm_residual = _add_values(bracket(a, b), bracket(b, a), -1)
                record("commutative", (a, b), comm_residual)
                record("jordan", (a, b), jordan_identity_residual(bracket, a, b))
    else:
        for a in elements:
            for b in elements:
                for c in elements:
                    record("leibniz", (a, b, c), leibniz_residual(bracket, a, b, c))
    return (not failures), failures
