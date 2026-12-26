"""Acceptance tests for issues #67 through #76."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from ncalg import (
    GroebnerResult,
    check_channel,
    check_density_matrix,
    coefficient_domain,
    complete,
    cross_validate,
    depolarizing_channel,
    diagnose_rewriting,
    diamond_failure,
    enumerate_basis,
    evolve_gksl,
    free_groebner_basis,
    heisenberg,
    hilbert_series,
    left_groebner_basis_result,
    lex,
    parameterised_relation,
    require_complete_basis,
    require_nonzero,
    sl2,
    star_associativity_residual,
    star_expansion,
    toeplitz,
    weyl_a1,
    word,
)
from ncalg.moyal import hbar, moyal_fixed_order, u, v
from ncalg.rewrite import Rewriter
from ncalg.statmech import KrausChannel

ROOT = Path(__file__).resolve().parents[1]


def test_groebner_status():
    algebra = weyl_a1()
    result = left_groebner_basis_result(algebra, [word("d")])
    assert result.status == "complete"
    assert require_complete_basis(result)
    partial = left_groebner_basis_result(algebra, [word("d"), word("x")], max_degree=1)
    assert partial.status == "partial"
    with pytest.raises(ValueError):
        require_complete_basis(partial)
    free = free_groebner_basis([word("xx") - word("")], "x")
    assert free.status == "complete"
    assert free.basis
    limited = free_groebner_basis([word("xx") - word("")], "x", max_rules=0)
    assert limited.status == "partial"
    assert limited.basis


def test_rewriting_diagnostics():
    report = diagnose_rewriting(weyl_a1())
    assert report["confluence"]["status"] == "verified"
    assert report["termination"]["status"] == "verified"
    failed = diagnose_rewriting(diamond_failure())
    assert failed["confluence"]["status"] == "failed"
    assert failed["confluence"]["overlap"] == "xyz"
    unknown = diagnose_rewriting(weyl_a1(), order=lex("xd"))
    assert unknown["termination"]["status"] == "unknown"
    increasing = diagnose_rewriting(Rewriter({"x": {"xx": 1}}), alphabet="x")
    assert increasing["termination"]["status"] == "failed"
    assert increasing["termination"]["rule"] == "x"


def test_basis_enumeration():
    weyl = enumerate_basis(weyl_a1(), 4)
    assert weyl["dimensions"] == [1, 2, 3, 4, 5]
    assert weyl["complete"] is False
    heis = enumerate_basis(heisenberg(), 2)
    assert heis["words_by_degree"][2] == ["XX", "XY", "XZ", "YY", "YZ", "ZZ"]
    enveloping = enumerate_basis(sl2(), 2)
    assert enveloping["words_by_degree"][1] == ["e", "f", "h"]
    series = hilbert_series(weyl_a1(), 4)
    symbol = sp.symbols("t")
    assert weyl["dimensions"] == [int(series.coeff(symbol, degree)) for degree in range(5)]


def test_star_expansion():
    for order in (0, 1, 2, 4):
        expansion = star_expansion(u**2, v**2, order)
        assert sp.expand(expansion["product"] - moyal_fixed_order(u**2, v**2, order)) == 0
    expansion = star_expansion(u, v, 1)
    assert expansion["coefficients"][0] == u * v
    normal = star_expansion(u, v, 1, "normal")["product"]
    antinormal = star_expansion(u, v, 1, "antinormal")["product"]
    assert sp.expand(normal - antinormal) != 0
    assert star_associativity_residual(u, v, u * v, 3) == 0
    with pytest.raises(ValueError):
        star_expansion(u, v, -1)


def test_coefficient_domains():
    q = sp.symbols("q")
    assert coefficient_domain(word("xx")) == "rational"
    assert coefficient_domain(word("x", q)) == "symbolic"
    symbolic = parameterised_relation(q)
    assert symbolic.reduce(word("YX")) == word("") + word("XY", q)
    specialised = parameterised_relation(1)
    assert specialised.reduce(word("YX")) == word("") + word("XY")
    with pytest.raises(ValueError, match="q - 1"):
        require_nonzero(q - 1, {q: 1})
    with pytest.raises(TypeError):
        complete(symbolic.rewriter.rules, symbolic.alphabet)


def test_cross_validation():
    algebra = weyl_a1()
    identity = word("dx") - word("xd") - word("")
    exact = cross_validate(identity, algebra, "differential")
    assert exact["holds"] and exact["status"] == "exact"
    truncated = cross_validate(identity, algebra, "fock")
    assert truncated["status"] == "truncated"
    assert truncated["cutoff"] == 5
    counter = cross_validate(word("x"), algebra, "differential")
    assert not counter["holds"] and counter["counterexample"]
    shift = cross_validate(word("xy") - word(""), toeplitz(), "shift")
    assert shift["holds"] and shift["status"] == "truncated"


def test_benchmark_report(tmp_path):
    sys.path.insert(0, str(ROOT))
    from benchmarks.run import run_benchmarks, write_benchmark_report

    assert len(run_benchmarks(repeat=1)) == 5
    path = tmp_path / "results.json"
    report = write_benchmark_report(path, repeat=1)
    assert path.is_file()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["environment"]["ncalg"]
    assert any("degree" in record and "peak_memory" in record for record in loaded["benchmarks"])
    assert all(record["result_ok"] for record in report["benchmarks"])


def test_physical_validity():
    projector = np.array([[1, 0], [0, 0]], dtype=complex)
    assert check_density_matrix(projector)["ok"]
    nonhermitian = np.array([[1, 1], [0, 0]], dtype=complex)
    report = check_density_matrix(nonhermitian)
    assert not report["ok"] and report["failed"] == "hermiticity"
    negative = np.array([[1.2, 0], [0, -0.2]], dtype=complex)
    report = check_density_matrix(negative)
    assert not report["ok"] and report["smallest_eigenvalue"] < 0
    assert check_channel(depolarizing_channel(0.2))["ok"]
    bad = KrausChannel([np.eye(2)])
    # A single identity is complete. Use a scaled operator that is not.
    incomplete = KrausChannel([0.5 * np.eye(2)])
    assert check_channel(incomplete)["failed"] == "completeness"
    _state, evolved = evolve_gksl(
        projector,
        np.array([[0, 1], [1, 0]], dtype=complex),
        [np.array([[0, 1], [0, 0]], dtype=complex)],
        [0.1],
        0.05,
    )
    assert evolved["ok"]
    with pytest.raises(ValueError):
        evolve_gksl(negative, np.eye(2), [], [], 0.01)
    del bad


def test_citation_metadata():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "0.5.0" in text
    assert "doi:" not in text.lower() or "placeholder" in text.lower()
    import ncalg

    assert ncalg.__version__ == "0.5.0"
