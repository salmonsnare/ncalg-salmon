"""Weyl algebra as differential operators on a generic function."""

import random, itertools
from fractions import Fraction
import sympy as sp
from ncalg.poly import (
    word as W,
    add as padd,
    mul as pmul,
    comm,
    format_poly as fmt,
    rand_poly,
)
from ncalg.rewrite import Rewriter

out = []
def log(s):
    out.append(s)
    print(s)
def check(name, cond, detail=""):
    log(("PASS " if cond else "FAIL ") + name + ((" : " + detail) if detail else ""))
# ---------------- (a) sympy differential operators
xs = sp.symbols("x"); f = sp.Function("f")(xs)
def act_word(w, g):
    for ch in reversed(w):         # rightmost acts first
        g = xs*g if ch == "x" else sp.diff(g, xs)
    return g
def act_poly(p, g):
    return sp.expand(sum(sp.Rational(c.numerator, c.denominator)*act_word(w, g) for w, c in p.items()))
Wy = Rewriter({"dx": {"xd": 1, "": 1}})
rng = random.Random(5); ok = True; N = 0
for t in range(150):
    P = rand_poly("xd", 6, 5, rng)
    red = Wy.reduce(P)
    ok &= sp.simplify(act_poly(P, f) - act_poly(red, f)) == 0; N += 1
check("S1  Weyl rewriting vs differential operators on generic f(x): 150 random elements (word length<=6)", ok)
ok = True
for n in range(0, 9):
    ok &= sp.expand(sp.diff(xs**n*f, xs) - (xs**n*sp.diff(f, xs) + n*xs**(n-1)*f if n else sp.diff(f, xs))) == 0
check("S2  ∂(x^n f) = x^n ∂f + n x^{n-1} f (sympy, n<=8)", ok)
Dop = lambda g: xs*sp.diff(g, xs) + g
check("S3  D = x∂+1: [∂,D] = ∂ on generic f", sp.expand(sp.diff(Dop(f), xs) - Dop(sp.diff(f, xs)) - sp.diff(f, xs)) == 0)
check("S4  ∂D = x∂²+2∂, D∂ = x∂²+∂ on generic f", sp.expand(sp.diff(Dop(f), xs) - (xs*sp.diff(f, xs, 2) + 2*sp.diff(f, xs))) == 0 and sp.expand(Dop(sp.diff(f, xs)) - (xs*sp.diff(f, xs, 2) + sp.diff(f, xs))) == 0)
# faithfulness: operators x^i ∂^j (i,j<=5) are linearly independent: act on monomials x^m (m<=12) -> matrix, rank
mons = [xs**m for m in range(0, 13)]
rows = []
labels = [(i, j) for i in range(0, 6) for j in range(0, 6)]
for (i, j) in labels:
    vec = []
    for m in range(0, 13):
        g = sp.diff(xs**m, xs, j) if j else xs**m
        g = sp.expand(xs**i*g)
        vec += [g.coeff(xs, k) for k in range(0, 20)]
    rows.append(vec)
rk = sp.Matrix(rows).rank()
check("S5  {x^i ∂^j : i,j<=5} act linearly independently on k[x] (rank = %d of %d)" % (rk, len(labels)), rk == len(labels))
# Heisenberg: Z -> identity, X -> ∂, Y -> x: relation check on f
check("S6  [∂,x] f = f (Z ↦ 1)", sp.expand(sp.diff(xs*f, xs) - xs*sp.diff(f, xs) - f) == 0)
# 2-variable A_2 check
x1, x2 = sp.symbols("x1 x2"); g = sp.Function("g")(x1, x2)
check("S7  A_2: [∂1,x1]=1, [∂1,x2]=0, [∂2,x1]=0 on generic g(x1,x2)", sp.expand(sp.diff(x1*g, x1) - x1*sp.diff(g, x1) - g) == 0 and sp.expand(sp.diff(x2*g, x1) - x2*sp.diff(g, x1)) == 0 and sp.expand(sp.diff(x1*g, x2) - x1*sp.diff(g, x2)) == 0)

