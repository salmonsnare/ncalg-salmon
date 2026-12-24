"""Symbol maps and ordering conversions."""

import random

import sympy as sp

from ncalg import (
    antinormal_product,
    antinormal_symbol,
    change_ordering,
    from_normal_symbol,
    from_weyl_symbol,
    moyal,
    normal_product,
    normal_symbol,
    order_change,
    power,
    rand_poly,
    u,
    v,
    weyl_a1,
    weyl_symbol,
    word,
)


def test_normal_symbol_roundtrip_up_to_degree_six():
    algebra = weyl_a1()
    for i in range(0, 7):
        for j in range(0, 7 - i):
            poly = word("x" * i + "d" * j)
            symbol = normal_symbol(poly, deformation=1)
            assert from_normal_symbol(symbol, deformation=1) == poly
            assert from_weyl_symbol(weyl_symbol(poly, deformation=1), deformation=1) == algebra.reduce(poly)


def test_symbol_products_match_star_products():
    algebra = weyl_a1()
    rng = random.Random(7)
    for _ in range(8):
        left = algebra.reduce(rand_poly("xd", 2, 3, rng))
        right = algebra.reduce(rand_poly("xd", 2, 3, rng))
        product = algebra.reduce(left * right)
        assert sp.expand(
            normal_symbol(product, deformation=1)
            - normal_product(
                normal_symbol(left, deformation=1),
                normal_symbol(right, deformation=1),
                deformation=1,
                max_order=6,
            )
        ) == 0
        assert sp.expand(
            weyl_symbol(product, deformation=1, max_order=6)
            - moyal(
                weyl_symbol(left, deformation=1, max_order=6),
                weyl_symbol(right, deformation=1, max_order=6),
                deformation=1,
                max_order=6,
            )
        ) == 0
        assert sp.expand(
            antinormal_symbol(product, deformation=1, max_order=6)
            - antinormal_product(
                antinormal_symbol(left, deformation=1, max_order=6),
                antinormal_symbol(right, deformation=1, max_order=6),
                deformation=1,
                max_order=6,
            )
        ) == 0


def test_weyl_symbol_agrees_with_order_change():
    algebra = weyl_a1()
    for poly in (word("xd"), power(word("xd"), 2, algebra)):
        reduced = algebra.reduce(poly)
        expected = order_change(normal_symbol(reduced, deformation=1), -sp.I / 2, 4)
        assert sp.expand(weyl_symbol(reduced, deformation=1) - expected) == 0


def test_ordering_identity_composition_and_quadratic_symbols():
    expr = u * v
    for ordering in ("normal", "antinormal", "weyl", "born-jordan"):
        assert sp.expand(change_ordering(expr, ordering, ordering, deformation=1) - expr) == 0
    composed = change_ordering(
        change_ordering(u**2 * v, "normal", "weyl", deformation=1),
        "weyl",
        "antinormal",
        deformation=1,
    )
    direct = change_ordering(u**2 * v, "normal", "antinormal", deformation=1)
    assert sp.expand(composed - direct) == 0
    normal = expr
    weyl = change_ordering(expr, "normal", "weyl", deformation=1)
    anti = change_ordering(expr, "normal", "antinormal", deformation=1)
    born = change_ordering(expr, "normal", "born-jordan", deformation=1)
    assert sp.expand(normal - weyl) == sp.I / 2
    assert sp.expand(normal - anti) == sp.I
    assert sp.expand(born - weyl) == 0
    assert sp.expand(
        change_ordering(u**2 + v**2 + u * v, "weyl", "born-jordan", deformation=1)
        - (u**2 + v**2 + u * v)
    ) == 0
