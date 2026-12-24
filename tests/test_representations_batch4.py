"""Multi-variable actions, Fock matrices, evaluations, and sl(2) representations."""

import random

import numpy as np
import sympy as sp

from ncalg import (
    act_differential,
    act_differential_nd,
    casimir_matrix,
    clebsch_gordan_decomposition,
    evaluate_matrices,
    evaluate_operators,
    fock_matrix,
    pauli_matrices,
    rand_poly,
    sl2_irrep,
    so3_generators,
    symplectic_weyl,
    tensor_product_matrices,
    weyl_a1,
    word,
)
from ncalg.representations import oscillator_ladders


def test_act_differential_nd_matches_one_variable_action():
    variable = sp.symbols("x")
    poly = word("dx") + word("x", 2) + word("dd")
    expr = variable**3 + variable
    assert act_differential_nd(poly, expr, [variable], {"x": 0}, {"d": 0}) == act_differential(
        poly, expr, variable
    )


def test_a2_reduced_and_unreduced_actions_agree():
    algebra = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
    variables = sp.symbols("x0 x1")
    multiply = {"a": 0, "b": 1}
    differentiate = {"c": 0, "e": 1}
    rng = random.Random(10)
    expr = variables[0] ** 2 + variables[1] ** 2 + variables[0] * variables[1]
    for _ in range(8):
        poly = rand_poly("abce", 3, 3, rng)
        reduced = algebra.reduce(poly)
        assert act_differential_nd(poly, expr, variables, multiply, differentiate) == act_differential_nd(
            reduced, expr, variables, multiply, differentiate
        )


def test_fock_number_operator_and_commutator():
    number = fock_matrix(word("xd"), 6)
    assert [number[i, i] for i in range(5)] == [0, 1, 2, 3, 4]
    commutator = fock_matrix(word("dx") - word("xd"), 6)
    for i in range(5):
        assert commutator[i, i] == 1
    annihilator, creator = oscillator_ladders(5, weighted=True)
    weighted = fock_matrix(word("xd"), 5, weighted=True, exact=False)
    assert np.allclose(weighted, creator @ annihilator)


def test_evaluate_matrices_and_operators():
    variable = sp.symbols("x")
    poly = word("dx") + word("d")
    images = {
        "x": lambda expr: variable * expr,
        "d": lambda expr: sp.diff(expr, variable),
    }
    assert sp.expand(
        evaluate_operators(poly, images, variable**3) - act_differential(poly, variable**3, variable)
    ) == 0
    sx, sy, sz = so3_generators()
    so3 = {"x": sx, "y": sy, "z": sz}
    commutator = evaluate_matrices(word("xy") - word("yx"), so3) - evaluate_matrices(word("z"), so3)
    assert np.allclose(np.array(commutator, dtype=complex), 0)
    s1, s2 = pauli_matrices()
    pauli = {"a": np.array(s1.tolist(), dtype=complex), "b": np.array(s2.tolist(), dtype=complex)}
    assert np.allclose(evaluate_matrices(word("aa"), pauli), np.eye(2))
    assert np.allclose(evaluate_matrices(word("bb"), pauli), np.eye(2))
    assert np.allclose(
        evaluate_matrices(word("ab"), pauli),
        -evaluate_matrices(word("ba"), pauli),
    )
    rng = random.Random(4)
    exact = {
        "x": sp.Matrix([[0, 1], [1, 0]]),
        "d": sp.Matrix([[1, 0], [0, -1]]),
    }
    for _ in range(10):
        left = rand_poly("xd", 2, 3, rng)
        right = rand_poly("xd", 2, 3, rng)
        assert evaluate_matrices(left * right, exact, backend="sympy") == (
            evaluate_matrices(left, exact, backend="sympy")
            * evaluate_matrices(right, exact, backend="sympy")
        )


def test_sl2_irreps_casimir_and_tensor_decomposition():
    for dimension in (2, 3, 4):
        raising, lowering, cartan = sl2_irrep(dimension)
        zero = sp.zeros(dimension)
        assert sp.simplify(cartan * raising - raising * cartan - 2 * raising) == zero
        assert sp.simplify(cartan * lowering - lowering * cartan + 2 * lowering) == zero
        assert sp.simplify(raising * lowering - lowering * raising - cartan) == zero
        casimir = casimir_matrix(raising, lowering, cartan)
        assert sp.simplify(casimir - (dimension**2 - 1) * sp.eye(dimension)) == zero
    assert clebsch_gordan_decomposition(2, 3) == [2, 4]
    e2, f2, h2 = sl2_irrep(2)
    e3, f3, h3 = sl2_irrep(3)
    raising = tensor_product_matrices(e2, sp.eye(3)) + tensor_product_matrices(sp.eye(2), e3)
    lowering = tensor_product_matrices(f2, sp.eye(3)) + tensor_product_matrices(sp.eye(2), f3)
    cartan = tensor_product_matrices(h2, sp.eye(3)) + tensor_product_matrices(sp.eye(2), h3)
    casimir = casimir_matrix(raising, lowering, cartan)
    eigenvalues = sorted(casimir.eigenvals().keys())
    assert eigenvalues == [3, 15]
    # Dimension 3 matches the complexified so(3) convention documented in sl2_irrep:
    # the Casimir eigenvalue of the 3-dimensional irrep is 8.
    raising, lowering, cartan = sl2_irrep(3)
    assert casimir_matrix(raising, lowering, cartan) == 8 * sp.eye(3)
