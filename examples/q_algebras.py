"""Quantum plane, q-Weyl algebra, and U_q(sl_2)."""

import sympy as sp

from ncalg import q_weyl, quantum_plane, quantum_sl2, weyl_a1, word
from ncalg.poly import format_poly

q = sp.symbols("q")


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" : " + detail) if detail else ""))


plane = quantum_plane(q)
ok, _bad, count = plane.check_confluence()
check("quantum plane is confluent for generic q", ok, f"ambiguities={count}")
check(
    "y^3 x^2 reduces to q^6 x^2 y^3",
    plane.reduce(word("yyyxx")) == word("xxyyy", q**6),
    format_poly(plane.reduce(word("yyyxx"))),
)

algebra = q_weyl(q)
ok, _bad, count = algebra.check_confluence()
check("q-Weyl is confluent for generic q", ok, f"ambiguities={count}")
n = 4
got = algebra.reduce(word("d" + "x" * n))
geom = sum(q**k for k in range(n))
expect = word("x" * n + "d", q**n) + word("x" * (n - 1), geom)
check("d x^4 = q^4 x^4 d + (1+q+q^2+q^3) x^3", not algebra.reduce(got - expect), format_poly(got))

classical = q_weyl(1)
weyl = weyl_a1()
check(
    "q_weyl(1) matches weyl_a1 on d x^2",
    classical.reduce(word("dxx")) == weyl.reduce(word("dxx")),
)

uq = quantum_sl2(q)
ok, _bad, count = uq.check_confluence()
check("U_q(sl_2) is confluent for generic q", ok, f"ambiguities={count}")
relation = word("ef") - word("fe") - (word("K") - word("k")) * (1 / (q - q ** (-1)))
check("e f - f e = (K - K^{-1})/(q - q^{-1})", not uq.reduce(relation))
