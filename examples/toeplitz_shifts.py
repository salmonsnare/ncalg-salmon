"""Toeplitz algebra as unilateral shifts, including matrix units."""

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
# ---------------- (b) shift model for Toeplitz algebra  k<x,y | xy = 1>
T = Rewriter({"xy": {"": 1}})
NV = 30
def apply_word(w, vec):   # vec: dict n -> coeff ; rightmost letter acts first
    for ch in reversed(w):
        new = {}
        for n, c in vec.items():
            if ch == "y": new[n+1] = new.get(n+1, 0) + c
            else:
                if n > 0: new[n-1] = new.get(n-1, 0) + c
        vec = new
    return vec
def apply_poly(p, vec):
    res = {}
    for w, c in p.items():
        for n, v in apply_word(w, vec).items():
            res[n] = res.get(n, 0) + c*v
    return {n: v for n, v in res.items() if v}
rng = random.Random(9); ok = True
for t in range(300):
    P = rand_poly("xy", 8, 5, rng); red = T.reduce(P)
    for k in range(0, 12):
        ok &= apply_poly(P, {k: Fraction(1)}) == apply_poly(red, {k: Fraction(1)})
check("B1  Toeplitz rewriting vs shift operators on e_0..e_11: 300 random elements (length<=8)", ok)
check("B2  x y e_n = e_n (all n<30) and y x e_0 = 0, y x e_n = e_n (n>0)", all(apply_word("xy", {n: 1}) == {n: 1} for n in range(NV)) and apply_word("yx", {0: 1}) == {} and all(apply_word("yx", {n: 1}) == {n: 1} for n in range(1, NV)))
e = {"": Fraction(1), "yx": Fraction(-1)}
check("B3  e = 1 - yx is the projection onto k e_0", apply_poly(e, {0: Fraction(1)}) == {0: 1} and all(apply_poly(e, {n: Fraction(1)}) == {} for n in range(1, NV)))
def E(i, j): return pmul(pmul(W("y"*i), e), W("x"*j))
check("B4  E_ij e_k = δ_jk e_i (i,j,k<6)", all(apply_poly(E(i, j), {k: Fraction(1)}) == ({i: 1} if j == k else {}) for i in range(6) for j in range(6) for k in range(6)))
# faithfulness: y^i x^j (i+j<=6) independent as operators
labs = [(i, j) for i in range(7) for j in range(7) if i + j <= 6]
vecs = []
for (i, j) in labs:
    row = []
    for k in range(0, 10):
        r = apply_word("y"*i + "x"*j, {k: Fraction(1)})
        row += [r.get(n, 0) for n in range(0, 20)]
    vecs.append(row)
rk = sp.Matrix(vecs).rank()
check("B5  {y^i x^j : i+j<=6} linearly independent as shift operators (rank %d of %d): the model is faithful on this part" % (rk, len(labs)), rk == len(labs))
# any nonzero element has a nonzero finite-rank-supported sandwich: via E_ij
rng = random.Random(21); ok = True
for t in range(100):
    P = T.reduce(rand_poly("xy", 5, 5, rng))
    if not P: continue
    found = False
    for k in range(0, 8):
        r = apply_poly(P, {k: Fraction(1)})
        if r:
            m = next(iter(r)); found = True
            # E_{0 m} P E_{k 0} = (coefficient) E_{00}
            Q = T.reduce(pmul(pmul(E(0, m), P), E(k, 0)))
            ok &= (Q == {w: v*r[m] for w, v in T.reduce(E(0, 0)).items()})
            break
    ok &= found
check("B6  minimal ideal: for nonzero P, E_{0m} P E_{k0} = α E_00 with α≠0 (100 random P) => every nonzero ideal contains all E_ij", ok)

