# ncalg-salmon

Python package for noncommutative polynomials and the quotients defined by
rewriting rules: the Weyl algebra, the Heisenberg enveloping algebra, the
Toeplitz algebra, and a contact extension with a central generator. Star
products (normal order, anti-normal order, Moyal) and a few matrix models
from statistical mechanics are included.

Requires Python 3.10 or newer. Runtime dependencies are SymPy and NumPy.

## Install

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[test]"
pip install -e ".[docs]"
```

## A short example

```python
from ncalg import weyl_a1, word, comm, format_poly

A = weyl_a1()
print(format_poly(A.reduce(word("dx"))))
print(format_poly(A.reduce(comm(word("d"), word("xx")))))
```

```text
1*1 + 1*xd
2*x
```

`[d, x] = 1`, and the normal form puts `x` to the left of `d`.
`format_poly` prints the unit as `1`.

A parameter can appear as a coefficient. Specializing it recovers the
rational Weyl algebra:

```python
import sympy as sp
from ncalg import Rewriter, word, format_poly

hbar = sp.symbols("hbar")
R = Rewriter({"dx": {"xd": 1, "": hbar}})
normal = R.reduce(word("dxx"))
print(format_poly(normal))
print(format_poly(normal.subs({hbar: 1})))
```

```text
2*hbar*x + 1*xxd
2*x + 1*xxd
```

The Heisenberg algebra is the same idea with `[X, Y] = Z` and `Z` central:

```python
from ncalg import heisenberg, word, comm, format_poly

H = heisenberg()
print(format_poly(H.reduce(comm(word("X"), word("Y")))))
```

```text
1*Z
```

The Moyal product on commutative polynomials satisfies `[u, v] = -I*hbar`:

```python
import sympy as sp
from ncalg import moyal, u, v, hbar

print(sp.factor(moyal(u, v) - moyal(v, u)))
```

## Layout

| Path | Contents |
| --- | --- |
| `ncalg/poly.py` | Free algebra: words, product, commutator, symbolic coefficients |
| `ncalg/rewrite.py` | Rewriting, overlaps, diamond lemma, rational nullspace |
| `ncalg/algebras.py` | Weyl, Heisenberg, Toeplitz, contact, Laurent |
| `ncalg/representations.py` | Differential operators, shifts, truncated matrices |
| `ncalg/moyal.py` | Bidifferential products, vacuum symbol, one-sided inverses |
| `ncalg/category.py` | Calculus operators, Pauli matrices, Casimir, derivations |
| `ncalg/statmech.py` | Catalan moments, entropy, KMS, GKSL, Wigner functions |

Generators are single characters. The empty word is the unit. Coefficients
may be rational or SymPy expressions; `NCPoly.subs` specializes parameters.

## Examples

Run from the repository root. A topic index is in `docs/topics.md`.

```bash
python examples/weyl_algebra.py
python examples/heisenberg_algebra.py
python examples/toeplitz_algebra.py
python examples/product_formulas.py
python examples/associativity.py
python examples/statistical_mechanics.py
```

| File | What it checks |
| --- | --- |
| `examples/weyl_algebra.py` | Normal order, Leibniz rule, simplicity, centre, `A_2` |
| `examples/weyl_operators.py` | The same relations acting on a generic function |
| `examples/worked_weyl.py` | `(x d)^n` and an `sl(2)` triple |
| `examples/heisenberg_algebra.py` | PBW and the homomorphism onto the Weyl algebra |
| `examples/heisenberg_identities.py` | `X^m Y^n` and the centre |
| `examples/worked_heisenberg.py` | Low-degree normal forms |
| `examples/toeplitz_algebra.py` | Basis `y^i x^j`, idempotent, matrix units |
| `examples/toeplitz_shifts.py` | Unilateral shifts |
| `examples/toeplitz_structure.py` | One-sided inverses, graded algebra, zero divisors |
| `examples/worked_toeplitz.py` | Matrix units and 5 by 5 shift corners |
| `examples/contact_weyl.py` | Central extension and the Euler derivation |
| `examples/diamond_lemma.py` | An overlap that does not resolve; Laurent polynomials |
| `examples/product_formulas.py` | Normal, anti-normal, and Moyal products |
| `examples/bidifferential.py` | Composition of bidifferential operators and translations |
| `examples/associativity.py` | Vacuum symbol and a divergent constant term |
| `examples/moyal_translation.py` | Phase factor in a translation |
| `examples/calculus_clifford.py` | Derivative, integral, Pauli matrices, Casimir |
| `examples/statistical_mechanics.py` | Entropy, birth-death, KMS, amplitude damping |
| `examples/matrix_models.py` | The same models as explicit matrices |
| `examples/wigner_dynamics.py` | Wigner functions and a free Gaussian packet |
| `examples/wigner_symbols.py` | Closed forms of the first two oscillator symbols |

Each example prints a pass or fail line for every identity it checks, plus
a few explicit normal forms, matrices, or numeric values. `wigner_symbols.py`
prints the closed forms of the oscillator Wigner functions and the truncated
thermal trace.

## License

MIT. Copyright 2026 Tadachika Oki. See [LICENSE](LICENSE).

## Tests and API docs

```bash
pytest
mkdocs build
```

API pages are generated from the NumPy-style docstrings.
