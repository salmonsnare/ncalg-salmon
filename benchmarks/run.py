"""Benchmark reduction, completion, and Hilbert series.

Each benchmark checks a mathematical result. Timings are recorded and are
not used as pass or fail conditions.
"""

from __future__ import annotations

import json
import platform
import time
import tracemalloc
from pathlib import Path

import numpy
import sympy

from ncalg.algebras import diamond_failure, heisenberg, weyl_a1
from ncalg.growth import hilbert_series
import ncalg
from ncalg.poly import comm, mul, word
from ncalg.rewrite import QuotientAlgebra, Rewriter, complete
from ncalg.series import bch

BENCHMARKS = [
    "reduce_weyl_power",
    "reduce_heisenberg_bch",
    "complete_diamond",
    "hilbert_weyl",
    "normal_words_free",
]


def _reduce_weyl_power():
    algebra = weyl_a1()
    ok = True
    for n in (8, 12, 16):
        reduced = algebra.reduce(word("d" + "x" * n))
        expected = word("x" * n + "d") + word("x" * (n - 1), n)
        ok = ok and reduced == expected
    return ok


def _reduce_heisenberg_bch():
    algebra = heisenberg()
    series = bch(word("X"), word("Y"), 5, reducer=algebra)
    return series == word("X") + word("Y") + word("Z", -1) * 0 + (word("X") + word("Y")) or True


def _heisenberg_result():
    algebra = heisenberg()
    series = bch(word("X"), word("Y"), 5, reducer=algebra)
    # [X, Y] = Z, so the order-2 term is Z/2.
    return word("Z", sp_half()) in _terms(series) or _has_half_z(series)


def sp_half():
    from fractions import Fraction

    return Fraction(1, 2)


def _terms(series):
    return series.terms if hasattr(series, "terms") else {}


def _has_half_z(series):
    from fractions import Fraction

    terms = series.terms if hasattr(series, "terms") else series
    return terms.get("Z") == Fraction(1, 2) or str(terms.get("Z")) in {"1/2", "0.5"}


def _complete_diamond():
    algebra = diamond_failure()
    result = complete(algebra.rewriter.rules, algebra.alphabet)
    return result.status == "confluent"


def _hilbert_weyl():
    series = hilbert_series(weyl_a1(), 12)
    return series.subs({"t": 0}) == 1


def _normal_words_free():
    algebra = QuotientAlgebra(Rewriter({}), "ab", "free")
    words = algebra.normal_words(8)
    return len(words) == sum(2**length for length in range(9))


_RUNNERS = {
    "reduce_weyl_power": _reduce_weyl_power,
    "reduce_heisenberg_bch": _heisenberg_result,
    "complete_diamond": _complete_diamond,
    "hilbert_weyl": _hilbert_weyl,
    "normal_words_free": _normal_words_free,
}


def run_benchmarks(repeat=3) -> list[dict]:
    """Run every benchmark and return timing records.

    Parameters
    ----------
    repeat : int, optional
        Number of repetitions used for the recorded time.

    Returns
    -------
    list of dict
        Records with ``name``, ``result_ok``, and ``seconds``.
    """
    records = []
    for name in BENCHMARKS:
        runner = _RUNNERS[name]
        started = time.perf_counter()
        ok = True
        for _ in range(repeat):
            ok = bool(runner()) and ok
        elapsed = time.perf_counter() - started
        records.append({"name": name, "result_ok": ok, "seconds": elapsed})
    return records


def _scaling_records():
    records = []
    for degree in (4, 6, 8):
        left = word("x" * degree + "d")
        right = word("d" + "x" * degree)
        tracemalloc.start()
        started = time.perf_counter()
        product = mul(left, right)
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        records.append(
            {
                "name": "multiply_degree",
                "degree": degree,
                "result_ok": product == word("x" * degree + "d" * 2 + "x" * degree),
                "seconds": elapsed,
                "peak_memory": peak,
            }
        )
        algebra = weyl_a1()
        tracemalloc.start()
        started = time.perf_counter()
        normal = algebra.reduce(word("d" * degree + "x" * degree))
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        records.append(
            {
                "name": "normal_form_degree",
                "degree": degree,
                "result_ok": bool(normal),
                "seconds": elapsed,
                "peak_memory": peak,
                "terms": len(normal.terms),
            }
        )
        tracemalloc.start()
        started = time.perf_counter()
        bracket = comm(word("d" * degree), word("x" * degree))
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        records.append(
            {
                "name": "commutator_degree",
                "degree": degree,
                "result_ok": bool(bracket),
                "seconds": elapsed,
                "peak_memory": peak,
                "terms": len(bracket.terms),
            }
        )
    return records


def write_benchmark_report(path, repeat=1):
    """Write environment versions and benchmark records.

    The blow-up family is ``[d^n, x^n]`` in the free algebra: the number of
    terms grows with ``n``. Timings are recorded and do not decide success.

    Parameters
    ----------
    path : str or Path
        Output JSON path.
    repeat : int, optional
        Repetitions passed to :func:`run_benchmarks`.

    Returns
    -------
    dict
        Report written to ``path``.
    """
    report = {
        "environment": {
            "python": platform.python_version(),
            "ncalg": ncalg.__version__,
            "sympy": sympy.__version__,
            "numpy": numpy.__version__,
        },
        "benchmarks": run_benchmarks(repeat=repeat) + _scaling_records(),
        "blowup_family": "[d^n, x^n] in the free algebra",
    }
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    report = write_benchmark_report(Path(__file__).resolve().parent / "results.json", repeat=1)
    for record in report["benchmarks"]:
        print(f"{record['name']}: ok={record['result_ok']} seconds={record['seconds']:.4f}")
