"""Cross-validation of symbolic identities against operator representations."""

from __future__ import annotations

import sympy as sp

from ncalg.poly import NCPoly, word
from ncalg.representations import act_differential, apply_shift, fock_matrix


def cross_validate(poly, algebra, representation="differential", degree_bound=4, dimension=6):
    """Compare a symbolic normal form with an operator representation.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial, usually a proposed identity.
    algebra : QuotientAlgebra
        Quotient used for the symbolic normal form.
    representation : str
        ``differential``, ``fock``, ``heisenberg``, or ``shift``.
    degree_bound : int, optional
        Polynomial degree bound for the differential check.
    dimension : int, optional
        Fock or shift truncation size.

    Returns
    -------
    dict
        Keys ``holds``, ``status`` (``exact`` or ``truncated``),
        ``representation``, and optional ``counterexample`` and ``cutoff``.
    """
    normal = algebra.reduce(poly)
    if representation == "differential":
        return _differential(poly, normal, degree_bound)
    if representation == "fock":
        return _fock(poly, dimension)
    if representation == "shift":
        return _shift(poly, dimension)
    if representation == "heisenberg":
        return _differential(poly, normal, degree_bound, representation="heisenberg")
    raise ValueError("unknown representation")


def _differential(poly, normal, degree_bound, representation="differential"):
    variable = sp.symbols("t")
    mismatches = []
    for degree in range(degree_bound):
        probe = variable**degree
        left = sp.expand(act_differential(poly, probe, variable))
        right = sp.expand(act_differential(normal, probe, variable))
        if sp.simplify(left - right) != 0:
            mismatches.append({"probe": str(probe), "symbolic": str(right), "operator": str(left)})
    holds = not mismatches and not normal
    # The identity holds when the operator annihilates the probes and the
    # symbolic normal form is zero. A nonzero normal form is a counterexample
    # even if the operator check is compared with that normal form.
    if normal:
        probe = 1
        image = sp.expand(act_differential(poly, probe, variable))
        return {
            "holds": False,
            "status": "exact",
            "representation": representation,
            "degree_bound": degree_bound,
            "counterexample": {"probe": "1", "operator": str(image), "symbolic": str(normal)},
        }
    return {
        "holds": holds,
        "status": "exact",
        "representation": representation,
        "degree_bound": degree_bound,
        "counterexample": mismatches[0] if mismatches else None,
    }


def _fock(poly, dimension):
    matrix = fock_matrix(poly, dimension, exact=True)
    cutoff = dimension - 1
    block = matrix[:cutoff, :cutoff]
    holds = all(entry == 0 for entry in block)
    return {
        "holds": holds,
        "status": "truncated",
        "representation": "fock",
        "cutoff": cutoff,
        "counterexample": None if holds else {"matrix": matrix},
    }


def _shift(poly, dimension):
    # Apply the polynomial to basis states inside the corner. States that
    # would leave the corner are the cutoff.
    holds = True
    witness = None
    for state in range(dimension - 1):
        image = apply_shift(poly, {state: 1}, "y")
        if image:
            holds = False
            witness = {"state": state, "image": image}
            break
    # xy - 1 should annihilate interior states. The last state is the cutoff.
    return {
        "holds": holds,
        "status": "truncated",
        "representation": "shift",
        "cutoff": dimension - 1,
        "counterexample": witness,
    }
