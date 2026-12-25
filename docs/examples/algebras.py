"""Built-in algebra and bracket examples."""

import sympy as sp

from ncalg import (
    check_bracket_type,
    clifford,
    commutator_bracket,
    format_poly,
    grassmann,
    q_weyl,
    quantum_plane,
    sl2,
    weyl_a1,
    word,
)

q = sp.symbols("q")

# docs:example sl2-q
algebra = sl2()
assert format_poly(algebra.reduce(word("ef") - word("fe"))) == "1*h"
plane = quantum_plane(q)
assert plane.reduce(word("yx")) == word("xy", q)
assert q_weyl(1).reduce(word("dx")) == weyl_a1().reduce(word("dx"))
# docs:end sl2-q

# docs:example clifford
exterior = grassmann("ab")
cliff = clifford("ab")
assert not exterior.reduce(word("aa"))
assert cliff.reduce(word("aa")) == word("")
assert cliff.reduce(word("ba")) == -word("ab")
# docs:end clifford

# docs:example brackets
samples = [word("x"), word("d"), word("xd")]
ok, failures = check_bracket_type(commutator_bracket(weyl_a1()), samples, algebra=weyl_a1(), kind="lie")
assert ok and failures == []
# docs:end brackets

# docs:example families
from ncalg import hecke_a, quantum_torus, sklyanin, temperley_lieb

torus = quantum_torus(q)
assert torus.reduce(word("yx")) == word("xy", q)
assert len(temperley_lieb(3, 1).normal_words(6)) == 5
assert len(hecke_a(3, 2).normal_words(6)) == 6
assert sklyanin(1, 1, -1).check_confluence()[0]
# docs:end families
