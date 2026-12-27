# ncalg-salmon

ncalg-salmon is a Python library for noncommutative polynomials and the
quotients defined by rewriting rules. It covers the Weyl algebra, enveloping
algebras, q-deformed algebras, star products, and the matrix models used for
entropy, quantum channels, and Gaussian states.

The library focuses on exact and truncated computations for those algebras
and matrix models.

Requires Python 3.10 or newer. Runtime dependencies are SymPy and NumPy.

## Documentation

- [HTML documentation](https://salmonsnare.github.io/ncalg-salmon/)
- [Changelog](CHANGELOG.md)
- [Citation metadata](CITATION.cff)

The sources are in [`docs/`](docs/index.rst). Build them with `bash docs/build.sh`.

## Installation

```bash
pip install -e .
pip install -e ".[test]"
pip install -e ".[docs]"
```

## Quickstart

The first Weyl algebra is the quotient of the free algebra on `x` and `d` by
`[d, x] = 1`. Normal order puts `x` to the left of `d`.

```python
from ncalg import comm, format_poly, weyl_a1, word

A = weyl_a1()
assert format_poly(A.reduce(word("dx"))) == "1*1 + 1*xd"
assert format_poly(A.reduce(comm(word("d"), word("xx")))) == "2*x"
```

`format_poly` prints the unit as `1`. A parameter can appear as a coefficient:

```python
import sympy as sp
from ncalg import Rewriter, format_poly, word

hbar = sp.symbols("hbar")
rules = Rewriter({"dx": {"xd": 1, "": hbar}})
normal = rules.reduce(word("dxx"))
assert format_poly(normal) == "2*hbar*x + 1*xxd"
assert format_poly(normal.subs({hbar: 1})) == "2*x + 1*xxd"
```

The Heisenberg algebra uses the same pattern, with `[X, Y] = Z` and `Z` central:

```python
from ncalg import comm, format_poly, heisenberg, word

H = heisenberg()
assert format_poly(H.reduce(comm(word("X"), word("Y")))) == "1*Z"
```

## Polynomials and I/O

Words are strings of one-character generators. Coefficients may be rational or
symbolic. `parse_poly` reads an expression, and `latex_poly`, `to_sympy`, and
`to_json` write it back out.

```python
from fractions import Fraction
from ncalg import from_json, from_sympy, latex_poly, parse_poly, to_json, to_sympy, word

poly = parse_poly("2*x^2*d + 1/3")
assert poly == 2 * word("xxd") + word("", Fraction(1, 3))
assert latex_poly(poly) == r"\frac{1}{3} + 2 x^{2} d"
assert from_sympy(to_sympy(word("dx"))) == word("dx")
assert from_json(to_json(poly)) == poly
```

`substitute` replaces generators by polynomials. `reverse` reverses every word
and is an anti-automorphism of the free algebra.

```python
from ncalg import reverse, substitute, weyl_a1, word

image = substitute(word("dx"), {"d": word("d") + word("x"), "x": word("x")})
assert image == word("dx") + word("xx")
assert reverse(word("dxd")) == word("dxd")
assert weyl_a1().reduce(word("dx") - word("xd")) == word("")
```

## Rewriting and constructions

When every overlap of a rewriting system resolves, the irreducible words are a
basis of the quotient. Knuth–Bendix completion repairs a system that is not
confluent. The built-in failure example forces `x` to zero.

```python
from ncalg import complete, diamond_failure, word

result = complete(diamond_failure().rewriter.rules, diamond_failure().alphabet)
assert result.status == "confluent"
assert not result.rewriter.reduce(word("x"))
```

A homomorphism is specified on generators and is well defined when the source
relations map to zero. Tensor products let generators from different factors
commute. The Weyl algebra is also an Ore extension of `k[x]`.

```python
from ncalg import AlgebraHom, heisenberg, tensor_product, weyl_a1, weyl_ore, word

phi = AlgebraHom(heisenberg(), weyl_a1(), {"X": word("d"), "Y": word("x"), "Z": word("")})
assert phi.is_well_defined()[0]
assert tensor_product(weyl_a1("a", "c"), weyl_a1("b", "e")).check_confluence()[0]
assert weyl_ore().reduce(word("dx") - word("xd")) == word("")
```

## Algebras

Enveloping algebras are built from structure constants. The quantum plane
satisfies `y x = q x y`. Clifford and Grassmann algebras use anticommutators,
and the commutator of an associative product is a Lie bracket.

```python
import sympy as sp
from ncalg import check_bracket_type, clifford, commutator_bracket, grassmann, q_weyl, quantum_plane, sl2, weyl_a1, word

q = sp.symbols("q")
assert sl2().reduce(word("ef") - word("fe")) == word("h")
assert quantum_plane(q).reduce(word("yx")) == word("xy", q)
assert q_weyl(1).reduce(word("dx")) == weyl_a1().reduce(word("dx"))
assert grassmann("ab").reduce(word("aa")) == word("") * 0
assert clifford("ab").reduce(word("ba")) == -word("ab")
ok, failures = check_bracket_type(
    commutator_bracket(weyl_a1()),
    [word("x"), word("d"), word("xd")],
    algebra=weyl_a1(),
    kind="lie",
)
assert ok and failures == []
```

The quantum torus, down-up algebras, path algebras, Temperley–Lieb algebras,
Hecke algebras, and the Sklyanin algebra use the same rewriting interface.
Hochschild homology and quadratic duals are available for rational quotients.

```python
from ncalg import hecke_a, quantum_torus, sklyanin, temperley_lieb, word

assert quantum_torus(2).reduce(word("yx")) == word("xy", 2)
assert len(temperley_lieb(3, 1).normal_words(6)) == 5
assert len(hecke_a(3, 2).normal_words(6)) == 6
assert sklyanin(1, 1, -1).check_confluence()[0]
```

## Series, Hopf algebras, and growth

Truncated series support exponentials and the Baker–Campbell–Hausdorff
formula. On the free algebra every generator is primitive. The first Weyl
algebra has Gelfand–Kirillov dimension 2, and its truncated centre is the
scalars.

```python
from fractions import Fraction
from ncalg import bch, counit, exp_series, gk_dimension, heisenberg, hochschild_h0, weyl_a1, word

assert (exp_series(word("x"), 5) * exp_series(-word("x"), 5)).polynomial() == word("")
assert bch(word("X"), word("Y"), 3, heisenberg()) == word("X") + word("Y") + word("Z", Fraction(1, 2))
assert counit(word("")) == 1
assert gk_dimension(weyl_a1(), 6) == 2
assert len(hochschild_h0(weyl_a1(), 3)[1]) == 1
```

## Phase space

The Moyal product is the star product of Weyl ordering. Symbol maps identify a
normal-ordered Weyl polynomial with a commutative polynomial, and ordering
changes convert among normal, anti-normal, Weyl, and Born–Jordan symbols.

```python
import sympy as sp
from ncalg import change_ordering, from_normal_symbol, moyal, normal_symbol, star_exponential, u, v, weyl_a1, word

reduced = weyl_a1().reduce(word("dx"))
assert from_normal_symbol(normal_symbol(reduced, deformation=1), deformation=1) == reduced
assert sp.factor(moyal(u, v, deformation=1) - moyal(v, u, deformation=1)) == -sp.I
weyl_symbol = change_ordering(u * v, "normal", "weyl", deformation=1)
assert sp.expand(change_ordering(weyl_symbol, "weyl", "normal", deformation=1) - u * v) == 0
assert star_exponential(0, 3, deformation=1) == 1
```

One-sided ideals in the Weyl algebra are detected by left Gröbner bases. The
left ideal generated by `d` contains `x d` and does not contain `1`.

```python
from ncalg import in_left_ideal, left_groebner_basis, weyl_a1, word

algebra = weyl_a1()
basis = left_groebner_basis(algebra, [word("d")])
assert in_left_ideal(word("xd"), basis, algebra)
assert not in_left_ideal(word(""), basis, algebra)
```

## Representations and open systems

Finite-dimensional `sl(2)` representations tensor as `1/2 ⊗ 1/2 = 0 ⊕ 1`.
Kraus channels are checked by trace preservation and by the Choi matrix. A
Bell state is entangled by the PPT criterion. A vacuum covariance has
symplectic eigenvalue `1/2`.

```python
import numpy as np
from ncalg import (
    amplitude_damping_channel,
    clebsch_gordan_decomposition,
    is_physical_covariance,
    partial_trace,
    ppt_check,
    quantum_mutual_information,
    solve_lyapunov,
    symplectic_eigenvalues,
)

assert clebsch_gordan_decomposition(2, 2) == [1, 3]
channel = amplitude_damping_channel(0.8, 0.5)
assert channel.is_trace_preserving() and channel.is_completely_positive()

vector = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
bell = np.outer(vector, vector.conj())
assert np.allclose(partial_trace(bell, (2, 2), [0]), 0.5 * np.eye(2))
assert abs(quantum_mutual_information(bell, (2, 2)) - 2 * np.log(2)) < 1e-12
assert not ppt_check(bell, (2, 2))[0]

drift = np.array([[-1.0, 0.2], [0.0, -0.5]])
solution = solve_lyapunov(drift, np.eye(2))
assert np.linalg.norm(drift @ solution + solution @ drift.T + np.eye(2)) < 1e-10
assert np.allclose(symplectic_eigenvalues(0.5 * np.eye(2)), [0.5])
assert is_physical_covariance(0.5 * np.eye(2))
```

## Command line

```bash
python -m ncalg reduce --algebra weyl --expr "d*x"
```

## Module overview

| Module | Contents |
| --- | --- |
| `ncalg.alphabet` | One-character and multi-character generator names |
| `ncalg.poly` | Free algebra, substitution, reversal, supercommutators |
| `ncalg.io` | Parser, LaTeX, SymPy, and JSON |
| `ncalg.rewrite` | Rewriting, diamond lemma, Knuth–Bendix completion |
| `ncalg.diagnostics` | Confluence and termination diagnostics |
| `ncalg.groebner` | Gröbner bases with a completeness status |
| `ncalg.domains` | Coefficient domains and parameter checks |
| `ncalg.basis` | PBW and normal-word enumeration |
| `ncalg.crosscheck` | Symbolic and operator cross-validation |
| `ncalg.validity` | Density-matrix, channel, and GKSL checks |
| `ncalg.algebras` | Weyl, Heisenberg, Toeplitz, enveloping, q-deformed, Clifford |
| `ncalg.families` | Quantum torus, down-up, paths, Temperley–Lieb, Hecke, Sklyanin, Taft |
| `ncalg.morphisms` | Homomorphisms of quotient algebras |
| `ncalg.growth` | Hilbert series and GK dimension |
| `ncalg.hopf` | Coproduct, counit, antipode, and quantum Hopf maps |
| `ncalg.hochschild` | Hochschild cohomology in degrees 0, 1, and 2 |
| `ncalg.homology` | Hochschild homology in degrees 0, 1, and 2 |
| `ncalg.koszul` | Quadratic duals and truncated Koszul certificates |
| `ncalg.series` | Truncated series, BCH, and adjoint exponentials |
| `ncalg.forms` | Universal derivations and 1-forms |
| `ncalg.ideals` | One-sided Gröbner bases, division, gcds, and syzygies in the Weyl algebra |
| `ncalg.characteristic` | Characteristic symbols and Bernstein dimension of Weyl left ideals |
| `ncalg.trace` | Reduction traces and equality certificates |
| `ncalg.ufnarovski` | Ufnarovski graph, normal words, and growth type |
| `ncalg.brackets` | Lie, Jordan, and Leibniz checks |
| `ncalg.moyal` | Star products, symbols, and ordering changes |
| `ncalg.representations` | Differential actions, Fock matrices, `sl(2)`, spin and quantum modules |
| `ncalg.models` | Matrix identity checks |
| `ncalg.cli` | Command-line reduction, completion, and formatting |
| `ncalg.category` | Calculus operators and Pauli matrices |
| `ncalg.statmech` | Entropy, channels, partial traces, Wigner functions |
| `ncalg.gaussian` | Lyapunov and Riccati solvers for Gaussian covariances |

One-character generators remain the default. `Alphabet` also accepts multi-character names such as `x1` and `d1`. The empty word is the unit.

Rewriting can record a trace with ``reduce_with_trace``, match rules with an Aho–Corasick automaton, and enumerate normal words with the Ufnarovski graph. Left ideals of the Weyl algebra support division, gcds, syzygies, and characteristic symbols.

## Examples

The scripts in `examples/` print a pass or fail line for each identity they
check. Documentation examples are executed by `python docs/check_examples.py`.

## Citation and reproduction

Citation metadata are in [`CITATION.cff`](CITATION.cff). Reproduce the
documented Weyl and Moyal checks with:

```bash
python docs/examples/reproduction.py
```

## Development

```bash
pytest -W error
python docs/check_examples.py
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Contributing, community, security, and support

- [Contributing](CONTRIBUTING.md): project scope, development setup, tests,
  documentation checks, and pull request guidelines
- [Code of Conduct](CODE_OF_CONDUCT.md): community standards and how to
  report a violation
- [Security](SECURITY.md): supported versions and private vulnerability
  reporting
- [Support](SUPPORT.md): documentation, questions, bug reports, and feature
  requests

## License

MIT. Copyright 2026 Tadachika Oki. See [LICENSE](LICENSE).
