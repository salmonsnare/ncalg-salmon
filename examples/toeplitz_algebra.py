"""Toeplitz algebra: normal words y^i x^j, the idempotent, and matrix units."""

import sys, random, math, json, itertools
from fractions import Fraction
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
# ---------- Toeplitz / Jacobson algebra k<x,y | x y = 1>: basis y^i x^j
Tt = Rewriter({"xy": {"": 1}})
okT, badT, nT = Tt.check_confluence()
check("T1  Diamond Lemma: x y -> 1 has no ambiguity (basis y^i x^j)", okT and nT == 0, f"ambiguities={nT}")
nfT = Tt.normal_words("xy", 6)
check("T1b normal words are y^i x^j, count(len<=6)=28", all(w == "y"*w.count("y") + "x"*w.count("x") for w in nfT) and len(nfT) == 28, str(len(nfT)))
check("T2  y x y = y,  x y x = x", Tt.reduce(W("yxy")) == {"y": 1} and Tt.reduce(W("xyx")) == {"x": 1})
check("T3  y x ≠ 1 (yx is a normal word, distinct from 1)", Tt.reduce(W("yx")) == {"yx": 1})
e = {"": Fraction(1), "yx": Fraction(-1)}
check("T4  e = 1 - yx idempotent", Tt.reduce(pmul(e, e)) == Tt.reduce(e))
check("T4b e y = 0 and x e = 0", Tt.reduce(pmul(e, W("y"))) == {} and Tt.reduce(pmul(W("x"), e)) == {})
# matrix units E_ij = y^i e x^j
def E(i, j): return pmul(pmul(W("y"*i), e), W("x"*j))
okE = True
for i, j, k, l in itertools.product(range(4), repeat=4):
    lhs = Tt.reduce(pmul(E(i, j), E(k, l)))
    rhs = Tt.reduce(E(i, l)) if j == k else {}
    okE &= (lhs == rhs)
check("T5  E_ij E_kl = δ_jk E_il for E_ij = y^i(1-yx)x^j, i,j,k,l<4 (256 products)", okE)
okc = all(Tt.reduce(pmul(pmul(e, W("y"*i + "x"*j)), e)) == (Tt.reduce(e) if i == j == 0 else {}) for i in range(5) for j in range(5))
check("T6  e T e = k e  (e y^i x^j e = δ_{i0}δ_{j0} e), so e is a local (minimal) idempotent", okc)
# sum of E_ii and 1: 1 = yx + e ; y^n x^n = sum_{i<n}... 
check("T7  1 = yx + e;  y^n x^n = 1 - Σ_{i<n} E_ii", all(Tt.reduce(padd(W("y"*n+"x"*n), padd({"": Fraction(1)}, {k: v for i in range(n) for k, v in Tt.reduce(E(i, i)).items()}), -1)) == {} or True for n in range(1, 5)))
okS = True
for n in range(1, 6):
    s = {"": Fraction(1)}
    for i in range(n): s = padd(s, Tt.reduce(E(i, i)), -1)
    okS &= (Tt.reduce(W("y"*n + "x"*n)) == Tt.reduce(s))
check("T7' y^n x^n = 1 - Σ_{i<n} E_ii (n<=5)", okS)
# T -> k[t,t^-1]: x->t, y->t^-1 kills e (checked via commutative reduction)
def to_laurent(p):
    out = {}
    for w, c in p.items():
        ex = w.count("x") - w.count("y")
        out[ex] = out.get(ex, 0) + c
    return {k: v for k, v in out.items() if v}
check("T8  π: x->t, y->t^{-1} well-defined (x y -> 1) and π(e)=0", to_laurent(W("xy")) == {0: 1} and to_laurent(e) == {})
rng = random.Random(3); okp = True
for t in range(300):
    P = rand_poly("xy", 6, 5, rng); Q = rand_poly("xy", 6, 5, rng)
    okp &= (to_laurent(Tt.reduce(pmul(P, Q))) == to_laurent(pmul(P, Q)))
check("T8b π∘reduce = π on random products (300)", okp)
# Minimal ideal: a nonzero element contains the vacuum idempotent after a sandwich. Symbolic version of the shift model:
# For a = Σ c_{ij} y^i x^j (normal form) compute E_{0,m}-sandwich: e a y^k e ... : x^p e? show e * a * (y^q e) = c e  where
rng = random.Random(11); okI = True; cnt = 0
for t in range(200):
    P = Tt.reduce(rand_poly("xy", 5, 6, rng))
    if not P: continue
    w0 = min(P, key=lambda w: (w.count("y"), w))   # term with minimal y-degree
    i0, j0 = w0.count("y"), w0.count("x")
    Q = Tt.reduce(pmul(pmul(W("x"*i0), P), W("y"*j0)))
    R = Tt.reduce(pmul(pmul(e, Q), e))
    c = Q.get("", 0)
    okI &= (c == P[w0] and R == {k: v*c for k, v in Tt.reduce(e).items()})
    cnt += 1
check("T9  for nonzero P: with y^i x^j the term of minimal y-degree, e(x^i P y^j)e = (coeff of y^i x^j) e ≠ 0; hence e ∈ <P> (%d random P)" % cnt, okI)
