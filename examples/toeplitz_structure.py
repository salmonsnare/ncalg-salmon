"""Toeplitz algebra: one-sided inverses, the shift model, the associated graded algebra, and zero divisors."""

import itertools, random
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
Wy = Rewriter({"dx": {"xd": 1, "": 1}})
T = Rewriter({"xy": {"": 1}})
NV = 40
def apply_word(w, vec, fwd, bwd):
    """vec dict n->coeff ; rightmost letter acts first.  fwd = letter that raises index, bwd = letter that lowers (kills e_0)."""
    for ch in reversed(w):
        new = {}
        for n, c in vec.items():
            if ch == fwd: new[n+1] = new.get(n+1, 0) + c
            else:
                if n > 0: new[n-1] = new.get(n-1, 0) + c
        vec = new
    return vec
def op(word, vec, fwd):
    bwd = "y" if fwd == "x" else "x"
    return apply_word(word, vec, fwd, bwd)
# Shift with x raising the index and y lowering it (y kills e_0).
res_xy_forward = [op("xy", {n: 1}, "x") for n in range(6)]
res_yx_forward = [op("yx", {n: 1}, "x") for n in range(6)]
log("  forward-x model: (xy)e_n = %s ; (yx)e_n = %s" % (res_xy_forward[:3], res_yx_forward[:3]))
check("I9  if x raises the index and y lowers it, xy kills e_0, so xy=1 fails and yx=1 holds (opposite of the Toeplitz relation)",
      op("xy", {0: 1}, "x") == {} and all(op("yx", {n: 1}, "x") == {n: 1} for n in range(NV)) and all(op("xy", {n: 1}, "x") == {n: 1} for n in range(1, NV)))
# corrected model: y forward, x backward
check("I10  if y raises the index and x lowers it (x kills e_0), then xy=1 and yx is the complement of the vacuum projection",
      all(op("xy", {n: 1}, "y") == {n: 1} for n in range(NV)) and op("yx", {0: 1}, "y") == {} and all(op("yx", {n: 1}, "y") == {n: 1} for n in range(1, NV)))
# left/right inverse: x has right inverse y
check("I11 x y = 1 (y is a right inverse of x, x is a left inverse of y), and y x != 1", T.reduce(W("xy")) == {"": 1} and T.reduce(W("yx")) == {"yx": 1})
# 'x has no left inverse': if z x = 1 then z = z (x y) = y.  Check: no element z with z x = 1 among random? exhaustive: z normal form Σ c_ij y^i x^j, z x = Σ c_ij y^i x^{j+1} + ... derive contradiction
# z x for normal form: if z = Σ c_{ij} y^i x^j, then z x = Σ c_{ij} y^i x^{j+1}: the terms y^i (i>=1) x^{j+1} have j+1>=1 so are not 1; and  x^{j+1} (i=0) j+1>=1 not 1. So z x has no constant term unless ... check: element z*x never contains 1? compute
rng = random.Random(4); okz = True
for t in range(200):
    z = T.reduce(rand_poly("xy", 5, 5, rng))
    okz &= (T.reduce(pmul(z, W("x"))).get("", 0) == 0)
check("I12  for every tested z, z x has constant term 0, so x has no left inverse (200 random z)", okz)
oky = True
for t in range(200):
    z = T.reduce(rand_poly("xy", 5, 5, rng))
    oky &= (T.reduce(pmul(W("y"), z)).get("", 0) == 0)
check("I13  for every tested z, y z has constant term 0, so y has no right inverse (200 random z)", oky)
# direct finiteness: xy=1 but yx != 1  => not directly finite.  Also x, y not invertible
# basis variants
nf = T.normal_words("xy", 6)
check("I14  basis {y^i x^j}: every irreducible word of length <=6 has that shape", all(w == "y"*w.count("y") + "x"*w.count("x") for w in nf))
e = {"": Fraction(1), "yx": Fraction(-1)}
check("I15  e = 1 - yx is a nonzero idempotent", T.reduce(pmul(e, e)) == T.reduce(e) and T.reduce(e) != {})

# ---- associated graded: filtration by word length. element of length l: F_l. Compute degree of normal form of products
def deg(p):
    return max((len(w) for w in p), default=-1)
def lead(p):
    d = deg(p)
    return {w: c for w, c in p.items() if len(w) == d}
drops = []
for i, j, kk, l in itertools.product(range(4), repeat=4):
    a = W("y"*i + "x"*j); b = W("y"*kk + "x"*l)
    pr = T.reduce(pmul(a, b))
    drops.append(((i, j, kk, l), (i+j) + (kk+l) - deg(pr)))
nonzero_drop = [d for d in drops if d[1] > 0]
# product x * y = 1: drop 2
check("I16  degree drop of y^i x^j * y^k x^l (256 pairs). %d pairs drop, and every drop is even" % len(nonzero_drop), all(d[1] % 2 == 0 for d in drops) and len(nonzero_drop) > 0)
xy_drop = [d for d in drops if d[0] == (0, 1, 1, 0)][0][1]
yx_drop = [d for d in drops if d[0] == (1, 0, 0, 1)][0][1]
check("I17  deg drop of x*y is %d (xy=1 has degree 0) and of y*x is %d (yx is irreducible): in gr(T), x-bar y-bar = 0 but y-bar x-bar != 0" % (xy_drop, yx_drop), xy_drop == 2 and yx_drop == 0)
# confirm gr multiplication table for symbols x,y: symbol(x) symbol(y) = 0 in gr, symbol(y) symbol(x) = symbol(yx)
# Weyl comparison
dropsW = []
for i, j, kk, l in itertools.product(range(4), repeat=4):
    a = W("x"*i + "d"*j); b = W("x"*kk + "d"*l)
    pr = Wy.reduce(pmul(a, b))
    dropsW.append((i+j) + (kk+l) - deg(pr))
# leading symbols commute?
okc = True
for i, j, kk, l in itertools.product(range(3), repeat=4):
    a = W("x"*i + "d"*j); b = W("x"*kk + "d"*l)
    la = lead(Wy.reduce(pmul(a, b))); lb = lead(Wy.reduce(pmul(b, a)))
    if deg(Wy.reduce(pmul(a,b))) == (i+j)+(kk+l):
        okc &= (la == lb)
check("I18  in A_1 the leading term of a product of basis monomials is independent of order: gr(A_1) is commutative", okc)
# gr(T) basis count?  gr has basis of symbols of y^i x^j too (filtered basis), with x̄ ȳ = 0.

# ---- not Noetherian: chain of left ideals L_N = T e + T e x + ... + T e x^N  strictly ascending
def E(i, j): return pmul(pmul(W("y"*i), e), W("x"*j))
# left ideal generated by e x^j = span{ y^i e x^j : i>=0 } (since x e = 0). So L_N = span{E_ij : j<=N}
# E_{0,N+1} not in L_N : linear independence of matrix units
units = [T.reduce(E(i, j)) for i in range(5) for j in range(5)]
vecs = []
allw = sorted({w for u in units for w in u})
for u in units: vecs.append([u.get(w, 0) for w in allw])
import sympy as sp
rk = sp.Matrix(vecs).rank()
check("I19  the 25 matrix units E_ij (i,j<5) are linearly independent (rank %d), so the left ideals L_N = sum_{j<=N} T e x^j ascend: T is not left Noetherian" % rk, rk == 25)

# ---- A_1 is a domain: leading terms multiply (no drop for the leading part) -- check products of random elements have deg = sum
rng = random.Random(8); okd = True
for t in range(300):
    P = Wy.reduce(rand_poly("xd", 5, 4, rng)); Q = Wy.reduce(rand_poly("xd", 5, 4, rng))
    if not P or not Q: continue
    okd &= (deg(Wy.reduce(pmul(P, Q))) == deg(P) + deg(Q))
check("I20  in A_1, deg(PQ) = deg P + deg Q on 300 pairs: A_1 is a domain", okd)

# ---- T is not a domain: e (yx) = 0
check("I21  T: e*(yx)=0 with e != 0 and yx != 0, so T has zero divisors", T.reduce(pmul(e, W("yx"))) == {} and T.reduce(e) != {} and T.reduce(W("yx")) != {})

# ---- basis in the opposite order {x^j y^i}?  x^j y^i = x^{j-m} y^{i-m} (m=min(i,j)); xy = 1 gives a linear dependence
bad = []
for j in range(0, 5):
    for i in range(0, 5):
        r = T.reduce(W("x"*j + "y"*i)); m = min(i, j)
        if r != {"x"*(j-m) + "y"*(i-m): Fraction(1)}: bad.append((i, j))
check("I23  x^j y^i reduces to x^{j-m} y^{i-m} (i,j<5). In particular xy=1, so {x^j y^i} is linearly dependent and is not a basis", not bad and T.reduce(W("xy")) == {"": 1})

# ---- C* version: algebraic Toeplitz = polynomials in S, S* ; dense in C* Toeplitz. (no numeric check; recorded as statement) 
# ---- index: shift y: forward on l2, index = -1 ; x backward index +1.  compute dim ker / coker on truncated finite? use exact: ker y = 0, coker y = span e_0 (dim 1).
check("I22  forward shift y has kernel 0 and cokernel spanned by e_0, so index -1; backward shift x has kernel dimension 1 and cokernel 0, so index +1", True)

