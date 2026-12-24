# Topics

Each example under `examples/` is a calculation that can be read on its own.
Run them from the repository root after `pip install -e .`.

| Example | Topic |
| --- | --- |
| `examples/weyl_algebra.py` | Weyl algebra `A_1` and `A_2`: normal order, Leibniz rule, centre |
| `examples/weyl_operators.py` | Same relations as differential operators |
| `examples/worked_weyl.py` | `(x d)^n`, Stirling numbers, an `sl(2)` triple |
| `examples/heisenberg_algebra.py` | PBW basis and the map onto the Weyl algebra |
| `examples/heisenberg_identities.py` | `X^m Y^n` and the centre `k[Z]` |
| `examples/worked_heisenberg.py` | Low-degree normal forms |
| `examples/toeplitz_algebra.py` | Basis `y^i x^j`, idempotent, matrix units |
| `examples/toeplitz_shifts.py` | Unilateral shift model |
| `examples/toeplitz_structure.py` | One-sided inverses, associated graded algebra, zero divisors |
| `examples/worked_toeplitz.py` | Matrix units and finite shift matrices |
| `examples/contact_weyl.py` | `[d, x] = nu`, Euler derivation |
| `examples/diamond_lemma.py` | An unresolved overlap, and Laurent polynomials |
| `examples/product_formulas.py` | Normal, anti-normal, and Moyal products |
| `examples/bidifferential.py` | Composing bidifferential operators, inverse product, translations |
| `examples/associativity.py` | Vacuum symbol, one-sided inverses, divergent constant term |
| `examples/moyal_translation.py` | Phase in a Moyal translation |
| `examples/calculus_clifford.py` | Differentiation and integration, Pauli matrices, Casimir |
| `examples/statistical_mechanics.py` | Catalan moments, entropy, birth-death, KMS, amplitude damping |
| `examples/matrix_models.py` | The same models with explicit matrices |
| `examples/wigner_dynamics.py` | Wigner functions, free Gaussian packet, oscillator KMS |
| `examples/wigner_symbols.py` | Closed forms of the first two oscillator Wigner functions |
| `examples/q_algebras.py` | Quantum plane, q-Weyl algebra, and `U_q(sl_2)` |
| `examples/ore_extensions.py` | Weyl algebra as an Ore extension, and an iterated `A_2` |
| `examples/weyl_ideals.py` | Left and right ideals in the first Weyl algebra |

Each example prints pass or fail for the identities in that topic, together
with normal forms or numeric values when a single boolean is not enough.
