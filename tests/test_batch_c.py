"""Acceptance tests for issues #53 through #62."""

import subprocess
import sys
from pathlib import Path

import pytest
import sympy as sp

from ncalg import (
    character,
    check_identity,
    clebsch_gordan,
    clebsch_gordan_decomposition,
    clebsch_gordan_intertwiner,
    clifford,
    clifford_gamma,
    clifford_spin_dimension,
    clifford_spin_matrix,
    decompose_tensor_product,
    pauli_matrices,
    q_integer,
    quantum_casimir_matrix,
    quantum_sl2_irrep,
    sl2_finite_quotient_weight,
    sl2_irrep,
    sl2_verma,
    sl2_verma_action,
    standard_representations,
    tensor_product_matrices,
    weight_multiplicities,
    weyl_a1,
    word,
)
from ncalg.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_clebsch_gordan_spin_half():
    half = sp.Rational(1, 2)
    assert clebsch_gordan(half, half, 1, half, half, 1) == 1
    assert clebsch_gordan(half, half, 1, half, -half, 0) == sp.sqrt(2) / 2
    assert clebsch_gordan(half, half, 0, half, -half, 0) == sp.sqrt(2) / 2
    assert clebsch_gordan(half, half, 0, -half, half, 0) == -sp.sqrt(2) / 2
    assert clebsch_gordan(half, half, 1, half, half, 0) == 0
    with pytest.raises(ValueError):
        clebsch_gordan(half, half, 2, half, half, 1)
    raising, lowering, cartan = sl2_irrep(2)
    identity = sp.eye(2)
    tensor = {
        "E": tensor_product_matrices(raising, identity) + tensor_product_matrices(identity, raising),
        "F": tensor_product_matrices(lowering, identity) + tensor_product_matrices(identity, lowering),
        "H": tensor_product_matrices(cartan, identity) + tensor_product_matrices(identity, cartan),
    }
    columns = []
    for dimension in (3, 1):
        intertwiner = clebsch_gordan_intertwiner(2, 2, dimension)
        target = dict(zip(("E", "F", "H"), sl2_irrep(dimension)))
        for key in tensor:
            assert tensor[key] * intertwiner == intertwiner * target[key]
        columns.append(intertwiner)
    stacked = columns[0].row_join(columns[1])
    assert stacked.rank() == 4
    assert stacked.T * stacked == sp.eye(4)
    assert clebsch_gordan_decomposition(2, 2) == [1, 3]
    assert len(decompose_tensor_product(2, 2)) == 2


def test_verma_module():
    raising, lowering, cartan = sl2_verma(3, 4)
    for index in range(3):
        vector = sp.zeros(4, 1)
        vector[index] = 1
        assert (cartan * raising - raising * cartan - 2 * raising) * vector == sp.zeros(4, 1)
        assert (cartan * lowering - lowering * cartan + 2 * lowering) * vector == sp.zeros(4, 1)
        assert (raising * lowering - lowering * raising - cartan) * vector == sp.zeros(4, 1)
    verma = sl2_verma(1, 2)
    irrep = sl2_irrep(2)
    assert verma == irrep
    assert sl2_finite_quotient_weight(2) == 1
    highest = sp.zeros(4, 1)
    highest[0] = 1
    casimir = cartan * cartan + 2 * cartan + 4 * lowering * raising
    assert casimir * highest == 3 * 5 * highest
    residual = sl2_verma_action(word("ef") - word("fe") - word("h"), 3, 4)
    assert residual[:3, :3] == sp.zeros(3)


def test_clifford_spin():
    for n in range(1, 5):
        gammas = clifford_gamma(n)
        dimension = clifford_spin_dimension(n)
        assert gammas[0].shape == (dimension, dimension)
        for i, left in enumerate(gammas):
            for j, right in enumerate(gammas):
                expected = (2 if i == j else 0) * sp.eye(dimension)
                assert left * right + right * left == expected
    first, second = pauli_matrices()
    assert clifford_gamma(2) == [first, second]
    algebra = clifford("ab")
    raw = word("ba")
    reduced = algebra.reduce(raw)
    assert clifford_spin_matrix(raw, letters="ab") == clifford_spin_matrix(reduced, letters="ab")


def test_quantum_irrep():
    q = sp.Rational(2)
    assert q_integer(2, q) == q + 1 / q
    for dimension in (2, 3, 4):
        raising, lowering, cartan, inverse = quantum_sl2_irrep(dimension, q)
        assert cartan * inverse == sp.eye(dimension)
        assert cartan * raising == q**2 * raising * cartan
        assert cartan * lowering == q ** (-2) * lowering * cartan
        assert raising * lowering - lowering * raising == (cartan - inverse) / (q - 1 / q)
        casimir = quantum_casimir_matrix(raising, lowering, cartan, inverse, q)
        assert casimir == casimir[0, 0] * sp.eye(dimension)
    numeric = quantum_sl2_irrep(2, 1.0001, exact=False)
    classical = sl2_irrep(2, exact=False)
    assert abs(numeric[0][0, 1] - classical[0][0, 1]) < 1e-3
    assert abs(numeric[1][1, 0] - classical[1][1, 0]) < 1e-3


def test_weight_spaces():
    _raising, _lowering, cartan = sl2_irrep(3)
    multiplicities = weight_multiplicities(cartan)
    assert multiplicities == {2: 1, 0: 1, -2: 1}
    assert sum(multiplicities.values()) == 3
    assert character(cartan) == sp.symbols("z") ** 2 + 1 + sp.symbols("z") ** (-2)
    raising, _lowering, cartan = sl2_irrep(2)
    identity = sp.eye(2)
    tensor_cartan = tensor_product_matrices(cartan, identity) + tensor_product_matrices(
        identity, cartan
    )
    assert weight_multiplicities(tensor_cartan) == {2: 1, 0: 2, -2: 1}
    jordan = sp.Matrix([[1, 1], [0, 1]])
    with pytest.raises(ValueError):
        weight_multiplicities(jordan)


def test_matrix_identities():
    algebra = weyl_a1()
    representations = standard_representations(algebra)
    identity = word("dx") - word("xd") - word("")
    ok, witnesses = check_identity(identity, representations)
    assert ok and witnesses == []
    ok, witnesses = check_identity(word("x"), representations)
    assert not ok and witnesses
    cliff = clifford("ab")
    models = standard_representations(cliff)
    assert check_identity(word("aa") - word(""), models)[0]
    assert check_identity(word("ab") + word("ba"), models)[0]


def test_cli_commands(capsys):
    assert main(["reduce", "--algebra", "weyl", "--expr", "d*x"]) == 0
    assert "1*1 + 1*xd" in capsys.readouterr().out
    assert main(["confluence", "--algebra", "heisenberg"]) == 0
    assert main(["latex", "--expr", "1/3"]) == 0
    assert "\\frac{1}{3}" in capsys.readouterr().out
    assert main(["latex", "--expr", "***"]) == 2
    assert capsys.readouterr().err


def test_typing_marker_and_sample():
    assert (ROOT / "ncalg" / "py.typed").is_file()
    sample = ROOT / "tests" / "typed_sample.py"
    sample.write_text(
        "from ncalg import evaluate_matrices, parse_poly, weyl_a1, word\n"
        "poly = word('dx')\n"
        "algebra = weyl_a1()\n"
        "parsed = parse_poly('d*x')\n",
        encoding="utf-8",
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "mypy", "--ignore-missing-imports", str(sample)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        sample.unlink(missing_ok=True)
    if completed.returncode == 127 or "No module named mypy" in completed.stderr:
        pytest.skip("mypy is not installed")
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_benchmarks_and_inventory():
    sys.path.insert(0, str(ROOT))
    from benchmarks.run import run_benchmarks

    records = run_benchmarks(repeat=1)
    assert len(records) == 5
    assert all(record["result_ok"] for record in records)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "docs" / "check_api_inventory.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    sys.path.insert(0, str(ROOT / "docs"))
    import check_api_inventory

    assert "MissingExport" in check_api_inventory.missing_names(["MissingExport"])
