# Changelog

## 0.5.0

- Gröbner basis results now carry a completeness status, and free-algebra ideals can be completed with the same status.
- Rewriting diagnostics classify confluence and termination as verified, failed, or unknown.
- Hypothesis tests check algebraic identities with a fixed seed.
- PBW and normal-word bases can be listed by degree up to a bound.
- Star products can be expanded to a chosen order, with a formal associativity check.
- Coefficient domains and a parameterised relation `y x - q x y = 1` reject vanishing denominators.
- Symbolic identities can be cross-checked against differential, Fock, and shift representations.
- Benchmarks record the environment, memory, and degree scaling.
- Density matrices, channels, and short GKSL trajectories have validity reports.
- Citation metadata, a pinned environment, and a conventions page support reproduction.

## 0.4.0

- Batch A adds multi-character alphabets, faster rule matching, reduction traces, monomial orders, the Ufnarovski graph, JSON serialization, richer polynomial display, Weyl ideal tools, and characteristic ideals.
- Batch B adds the quantum torus, down-up algebras, path algebras, Temperley–Lieb and Hecke algebras, the Sklyanin algebra, Hochschild homology, quadratic duals, and Hopf maps for quantum `sl_2`, Sweedler algebras, and Taft algebras.
- Batch C adds Clebsch–Gordan coefficients, Verma modules, Clifford spin matrices, quantum `sl_2` representations, weight characters, matrix identity checks, a command-line interface, type information, benchmarks, and a documentation inventory check.
