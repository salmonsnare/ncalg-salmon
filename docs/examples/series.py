"""Series, Hopf, Hochschild, forms, and growth examples."""

from ncalg import (
    bch,
    coproduct,
    counit,
    exp_series,
    gk_dimension,
    heisenberg,
    hilbert_series,
    hochschild_h0,
    universal_derivation,
    weyl_a1,
    word,
)

# docs:example series
assert (exp_series(word("x"), 5) * exp_series(-word("x"), 5)).polynomial() == word("")
series = bch(word("X"), word("Y"), 3, heisenberg())
assert series == word("X") + word("Y") + word("Z", __import__("fractions").Fraction(1, 2))
# docs:end series

# docs:example hopf-growth
assert counit(word("")) == 1
assert coproduct(word("x")).terms[("x", "")] == 1
assert gk_dimension(weyl_a1(), 6) == 2
assert hilbert_series(weyl_a1(), 2).subs(__import__("sympy").symbols("t"), 1) == 6
_words, centre = hochschild_h0(weyl_a1(), 3)
assert len(centre) == 1
assert not universal_derivation(word(""))
# docs:end hopf-growth
