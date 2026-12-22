# ncalg

`ncalg` computes in free algebras and in the quotients obtained by imposing
commutation relations. Coefficients may be rational or symbolic (SymPy
expressions). Exact rationals are stored as `fractions.Fraction`. A
coefficient is treated as zero when `sympy.expand(c) == 0`. Words are
strings of one-character generators.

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

The same pattern covers the Heisenberg enveloping algebra, the Toeplitz
algebra `k<x, y | xy = 1>`, a contact extension with a central `nu`, the
Moyal product, and matrix models used for entropy and open systems.
