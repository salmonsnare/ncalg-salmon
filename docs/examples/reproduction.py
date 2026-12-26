"""Reproduce the Weyl normal form and the Moyal commutator."""

import sympy as sp

from ncalg import format_poly, star_expansion, weyl_a1, word
from ncalg.moyal import u, v

algebra = weyl_a1()
assert format_poly(algebra.reduce(word("dx"))) == "1*1 + 1*xd"
expansion = star_expansion(u, v, 1)
assert sp.expand(expansion["coefficients"][0] - u * v) == 0
print("pass reproduction")
