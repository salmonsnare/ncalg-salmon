"""Contact Weyl algebra: central extension, the Euler derivation, and the specialisation nu = 1."""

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
# ---------------- (c) contact Weyl algebra (n=1), homogenised: letters n(=ν) < x < d
C = Rewriter({"xn": {"nx": 1}, "dn": {"nd": 1}, "dx": {"xd": 1, "n": 1}})
okC, badC, nC = C.check_confluence()
check("C0  homogenised Weyl algebra [d,x]=ν, ν central: Diamond Lemma ok (ambiguities=%d)" % nC, okC)
dgen = {"n": {"nn": Fraction(2)}, "x": {"nx": Fraction(1)}, "d": {"nd": Fraction(1)}}
def Dw(w):
    res = {}
    for i, ch in enumerate(w):
        res = padd(res, pmul(pmul(W(w[:i]), dgen[ch]), W(w[i+1:])))
    return res
def Dp(p):
    res = {}
    for w, c in p.items(): res = padd(res, Dw(w), c)
    return res
rels = [padd(pmul(W("x"), W("n")), pmul(W("n"), W("x")), -1), padd(pmul(W("d"), W("n")), pmul(W("n"), W("d")), -1),
        padd(padd(pmul(W("d"), W("x")), pmul(W("x"), W("d")), -1), W("n"), -1)]
check("C1  D (D(ν)=2ν², D(x)=νx, D(∂)=ν∂) kills all defining relations => well defined derivation of W", all(C.reduce(Dp(r)) == {} for r in rels))
rng = random.Random(13); ok = True
for t in range(200):
    P = rand_poly("nxd", 4, 4, rng); Q = rand_poly("nxd", 4, 4, rng)
    lhs = C.reduce(Dp(comm(P, Q)))
    rhs = C.reduce(padd(comm(Dp(P), Q), comm(P, Dp(Q))))
    ok &= (lhs == rhs)
check("C2  D([a,b]) = [Da,b] + [a,Db] (=> Jacobi for (τ,a,b) in C = Cτ ⊕ W), 200 random pairs", ok)
ok = True
for w in C.normal_words("nxd", 5):
    deg = 2*w.count("n") + w.count("x") + w.count("d")
    ok &= (C.reduce(Dw(w)) == {k.replace("", ""): v for k, v in C.reduce({"n"+w: Fraction(deg)}).items()})
check("C3  [τ, P] = ν·deg(P)·P on every normal monomial n^a x^i d^j (deg ν=2, deg x=deg ∂=1), len<=5", ok)
# A_1 (ν=1): no derivation D with D(x)=x, D(d)=d
A = Rewriter({"dx": {"xd": 1, "": 1}})
dg1 = {"x": {"x": Fraction(1)}, "d": {"d": Fraction(1)}}
def D1w(w):
    res = {}
    for i, ch in enumerate(w): res = padd(res, pmul(pmul(W(w[:i]), dg1[ch]), W(w[i+1:])))
    return res
rel1 = padd(padd(pmul(W("d"), W("x")), pmul(W("x"), W("d")), -1), W(""), -1)
img = {}
for w, c in rel1.items(): img = padd(img, D1w(w), c)
img = A.reduce(img)
check("C4  on A_1 (ν=1) the assignment D(x)=x, D(∂)=∂ is NOT a derivation: D([∂,x]-1) = 2∂x-2x∂ = 2 ≠ 0", img == {"": 2}, fmt(img))
# (inner derivations ad(x∂): [x∂,x]=x, [x∂,∂]=-∂ shows only the *difference* weight is realised)
xd = W("xd")
check("C5  ad(x∂) on A_1: [x∂,x]=x, [x∂,∂]=-∂ (weights +1,-1, consistent with relation)", A.reduce(comm(xd, W("x"))) == {"x": 1} and A.reduce(comm(xd, W("d"))) == {"d": -1})
# representation of homogenised W: x -> x, d -> ħ ∂, ν -> ħ ; check on f
hb = sp.symbols("hbar")
xs = sp.symbols("x")
f = sp.Function("f")(xs)
check("C6  rep d ↦ ħ∂_x, x ↦ x, ν ↦ ħ satisfies [d,x] = ν", sp.expand(hb*sp.diff(xs*f, xs) - xs*hb*sp.diff(f, xs) - hb*f) == 0)

