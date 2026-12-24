"""Ore extensions: the Weyl algebra and an iterated second Weyl algebra."""

import sympy as sp

from ncalg import (
    QuotientAlgebra,
    Rewriter,
    count_normal_by_length,
    ore_extension,
    symplectic_weyl,
    tensor_product,
    weyl_a1,
    weyl_ore,
    word,
)
from ncalg.poly import NCPoly, format_poly, rand_poly
import random


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" : " + detail) if detail else ""))


ore = weyl_ore()
weyl = weyl_a1()
ok, _bad, count = ore.check_confluence()
check("k[x][d; d/dx] is confluent", ok, f"ambiguities={count}")
rng = random.Random(3)
same = all(ore.reduce(p) == weyl.reduce(p) for p in (rand_poly("xd", 4, 4, rng) for _ in range(40)))
check("Ore Weyl normal forms match weyl_a1", same)
check("d x reduces to x d + 1", ore.reduce(word("dx")) == word("xd") + word(""), format_poly(ore.reduce(word("dx"))))

q = sp.symbols("q")
base = QuotientAlgebra(Rewriter({}), "x", "k[x]")
q_ore = ore_extension(base, "d", sigma={"x": word("x", q)}, delta={"x": word("")})
check("sigma(x)=q x and delta(x)=1 give d x -> q x d + 1", q_ore.reduce(word("dx")) == word("xd", q) + word(""))

first = weyl_ore("a", "c")
plane = tensor_product(first, QuotientAlgebra(Rewriter({}), "b", "k[b]"))
second = ore_extension(plane, "e", delta={"b": word(""), "a": NCPoly(), "c": NCPoly()})
ok, _bad, count = second.check_confluence()
check("iterated Ore construction of A_2 is confluent", ok, f"ambiguities={count}")
a2 = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
check(
    "normal-word counts match symplectic_weyl A_2",
    count_normal_by_length(second, 5) == count_normal_by_length(a2, 5),
    str(count_normal_by_length(second, 5)),
)
