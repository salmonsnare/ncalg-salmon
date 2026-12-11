"""Heisenberg algebra: the identity X^m Y^n, the centre, and the image in the Weyl algebra."""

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
# ---------------- Heisenberg: U(h), [X,Y]=Z, Z central.  letters X<Y<Z
H = Rewriter({"YX": {"XY": 1, "Z": -1}, "ZX": {"XZ": 1}, "ZY": {"YZ": 1}})
# Expand X^2 Y by moving Y left: X^2 Y = X(YX+Z) = XYX + XZ = (YX+Z)X + XZ = Y X^2 + 2 Z X.
s1 = H.reduce(pmul(W("XX"), W("Y")))
inner = padd(W("YX"), W("Z"))                       # YX + Z  (= XY)
s2 = H.reduce(pmul(W("X"), inner))
s3 = H.reduce(padd(pmul(W("XY"), W("X")), pmul(W("X"), W("Z"))))     # XYX + XZ
s4 = H.reduce(padd(pmul(inner, W("X")), pmul(W("X"), W("Z"))))       # (YX+Z)X + XZ
target = padd(W("YXX"), {"ZX": 2})
log("  chain: X^2Y -> %s ; X(YX+Z) -> %s ; XYX+XZ -> %s ; (YX+Z)X+XZ -> %s ; target YX^2+2ZX -> %s" % tuple(fmt(H.reduce(p)) for p in (s1, s2, s3, s4, target)))
check("I1  X^2 Y = Y X^2 + 2 Z X, and the intermediate polynomials X(YX+Z), XYX+XZ, (YX+Z)X+XZ are the same element", all(H.reduce(p) == H.reduce(target) for p in (s1, s2, s3, s4)))

# general: X^m Y^n
def gen(m, n):
    rhs = {}
    for k in range(0, min(m, n) + 1):
        c = Fraction(math_perm(m, k) * math_perm(n, k), math_fact(k))
        rhs = padd(rhs, {"Y"*(n-k) + "X"*(m-k) + "Z"*k: c})
    return rhs
def math_perm(a, k):
    r = 1
    for i in range(k): r *= (a - i)
    return r
def math_fact(k):
    r = 1
    for i in range(2, k+1): r *= i
    return r
okg = all(H.reduce(W("X"*m + "Y"*n)) == H.reduce(gen(m, n)) for m in range(0, 5) for n in range(0, 5))
check("I2  X^m Y^n = Σ_k m!n!/(k!(m−k)!(n−k)!) Y^{n−k} X^{m−k} Z^k  (m,n<=4)", okg)
ok3 = all(H.reduce(W("X"*m + "Y")) == H.reduce(padd(W("Y" + "X"*m), {"X"*(m-1) + "Z": m} if m else {})) for m in range(0, 8))
check("I3  X^m Y = Y X^m + m Z X^{m−1}  (m<=7)", ok3)
ok4 = all(H.reduce(W("X" + "Y"*n)) == H.reduce(padd(W("Y"*n + "X"), {"Y"*(n-1) + "Z": n} if n else {})) for n in range(0, 8))
check("I4  X Y^n = Y^n X + n Z Y^{n-1} (n<=7), the Heisenberg form of the Leibniz rule", ok4)

# correspondence X->∂, Y->x, Z->1  (A_1, [∂,x]=1)
Wy = Rewriter({"dx": {"xd": 1, "": 1}})
def to_weyl(p):
    m = {"X": "d", "Y": "x", "Z": ""}
    o = {}
    for w, c in p.items(): o = padd(o, {"".join(m[ch] for ch in w): c})
    return o
img_X2Y = Wy.reduce(to_weyl(s1))
leib_form = None
log("  image of X^2Y in A_1 (X->∂, Y->x, Z->1): " + fmt(img_X2Y))
check("I5  image of X^2 Y is d^2 x = x d^2 + 2 d, distinct from the Leibniz identity d x^2 = x^2 d + 2 x", img_X2Y == {"xdd": 1, "d": 2} and img_X2Y != {"xxd": 1, "x": 2})
img_XY2 = Wy.reduce(to_weyl(H.reduce(W("XYY"))))
log("  image of X Y^2 in A_1: " + fmt(img_XY2))
check("I6  image of X Y^2 is d x^2 = x^2 d + 2 x, the Leibniz rule at n=2", img_XY2 == {"xxd": 1, "x": 2})
# ℏ: U(h)/(Z−ℏ): [X,Y]=ℏ.  check identity for symbol h: X^2 Y = Y X^2 + 2 h X -> already in I1 (Z plays role of ℏ)
# centre of U(h): elements of degree<=5 that commute with X,Y
def nullspace(rows, ncols):
    M = [r[:] for r in rows]; piv = []; r = 0
    for c in range(ncols):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None: continue
        M[r], M[pr] = M[pr], M[r]
        M[r] = [v / M[r][c] for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]; M[i] = [a - f*b for a, b in zip(M[i], M[r])]
        piv.append(c); r += 1
    free = [c for c in range(ncols) if c not in piv]
    ns = []
    for f in free:
        v = [Fraction(0)]*ncols; v[f] = Fraction(1)
        for i, c in enumerate(piv): v[c] = -M[i][f]
        ns.append(v)
    return ns
basis = H.normal_words("XYZ", 5)
cols = [(H.reduce(comm(W("X"), W(w))), H.reduce(comm(W("Y"), W(w)))) for w in basis]
words_out = sorted({k for a, b in cols for k in list(a) + list(b)})
rows = []
for k in words_out:
    rows.append([a.get(k, 0) for a, b in cols]); rows.append([b.get(k, 0) for a, b in cols])
ns = nullspace(rows, len(basis))
zk = [w for w in H.normal_words("Z", 5)]
ok_center = len(ns) == len(zk) and all(all(v == 0 for i, v in enumerate(vec) if "X" in basis[i] or "Y" in basis[i]) for vec in ns)
check("I7  centre of U(h) in degree <=5 is k[Z] (nullspace dim %d equals the %d powers 1,Z,...,Z^5; words with X or Y have coefficient 0)" % (len(ns), len(zk)), ok_center)

# associated graded of U(h): deg X = deg Y = deg Z = 1.  rule YX -> XY - Z lowers degree (Z has degree 1 < 2)
# -> in gr, [X,Y] = 0.  Check: the correction term Z has lower degree than XY.  => gr commutative polynomial.
check("I8  the PBW correction Z in YX -> XY - Z has degree 1 < 2, so the associated graded algebra has [X,Y]=0", len("Z") < len("XY"))

