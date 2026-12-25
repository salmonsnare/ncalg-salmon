"""Rewriting, completion, homomorphisms, tensors, and Ore extensions."""

from ncalg import (
    AlgebraHom,
    complete,
    diamond_failure,
    format_poly,
    heisenberg,
    identity,
    reduce_with_trace,
    tensor_product,
    weyl_a1,
    weyl_ore,
    word,
)

# docs:example completion
broken = diamond_failure()
result = complete(broken.rewriter.rules, broken.alphabet)
assert result.status == "confluent"
assert result.rewriter.check_confluence()[0]
assert not result.rewriter.reduce(word("x"))
# docs:end completion

# docs:example homomorphism
phi = AlgebraHom(heisenberg(), weyl_a1(), {"X": word("d"), "Y": word("x"), "Z": word("")})
assert phi.is_well_defined()[0]
assert identity(weyl_a1()).compose(phi)(word("XY")) == phi(word("XY"))
# docs:end homomorphism

# docs:example tensor-ore
product = tensor_product(weyl_a1("a", "c"), weyl_a1("b", "e"))
assert product.check_confluence()[0]
ore = weyl_ore()
assert ore.check_confluence()[0]
assert ore.reduce(word("dx") - word("xd")) == word("")
# docs:end tensor-ore

# docs:example trace
normal, trace = reduce_with_trace(word("dx"), weyl_a1())
assert format_poly(normal) == "1*1 + 1*xd"
assert trace.steps[0].lhs == "dx"
assert trace.verify(weyl_a1().rewriter)
# docs:end trace
