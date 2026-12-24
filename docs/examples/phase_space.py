"""Symbol maps, ordering changes, star exponentials, and quasiprobabilities."""

import sympy as sp

from ncalg import (
    change_ordering,
    from_normal_symbol,
    in_left_ideal,
    left_groebner_basis,
    moyal,
    normal_symbol,
    p_function_gaussian,
    star_exponential,
    u,
    v,
    weyl_a1,
    word,
)

# docs:example symbols
algebra = weyl_a1()
reduced = algebra.reduce(word("dx"))
symbol = normal_symbol(reduced, deformation=1)
assert from_normal_symbol(symbol, deformation=1) == reduced
assert sp.factor(moyal(u, v, deformation=1) - moyal(v, u, deformation=1)) == -sp.I
# docs:end symbols

# docs:example ordering
weyl = change_ordering(u * v, "normal", "weyl", deformation=1)
assert sp.expand(change_ordering(weyl, "weyl", "normal", deformation=1) - u * v) == 0
assert star_exponential(0, 3, deformation=1) == 1
# docs:end ordering

# docs:example ideals-p
basis = left_groebner_basis(algebra, [word("d")])
assert in_left_ideal(word("xd"), basis, algebra)
assert not in_left_ideal(word(""), basis, algebra)
p_function = p_function_gaussian((0, 0), [[2, 0], [0, 2]], 1)
assert p_function.subs({sp.symbols("q"): 0, sp.symbols("p"): 0}) > 0
# docs:end ideals-p
