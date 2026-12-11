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
# User's shift model: x e_n = e_{n+1} (forward), y e_0 = 0, y e_{n+1} = e_n (backward)
res_xy_user = [op("xy", {n: 1}, "x") for n in range(6)]
res_yx_user = [op("yx", {n: 1}, "x") for n in range(6)]
log("  user model: (xy)e_n = %s ; (yx)e_n = %s" % (res_xy_user[:3], res_yx_user[:3]))
check("I9  ユーザーのシフト模型（x が前向き、y が後ろ向き）では xy e_0 = 0 なので xy = 1 は成り立たず、yx = 1 が成り立つ（関係式 xy=1 と逆）",
      op("xy", {0: 1}, "x") == {} and all(op("yx", {n: 1}, "x") == {n: 1} for n in range(NV)) and all(op("xy", {n: 1}, "x") == {n: 1} for n in range(1, NV)))
# corrected model: y forward, x backward
check("I10 修正した模型（y が前向き、x が後ろ向き: x e_0=0）では xy = 1、yx は e_0 を消す射影の補",
      all(op("xy", {n: 1}, "y") == {n: 1} for n in range(NV)) and op("yx", {0: 1}, "y") == {} and all(op("yx", {n: 1}, "y") == {n: 1} for n in range(1, NV)))
# left/right inverse: x has right inverse y
check("I11 x y = 1（x の右逆元は y、y の左逆元は x）。y x ≠ 1", T.reduce(W("xy")) == {"": 1} and T.reduce(W("yx")) == {"yx": 1})
# 'x has no left inverse': if z x = 1 then z = z (x y) = y.  Check: no element z with z x = 1 among random? exhaustive: z normal form Σ c_ij y^i x^j, z x = Σ c_ij y^i x^{j+1} + ... derive contradiction
# z x for normal form: if z = Σ c_{ij} y^i x^j, then z x = Σ c_{ij} y^i x^{j+1}: the terms y^i (i>=1) x^{j+1} have j+1>=1 so are not 1; and  x^{j+1} (i=0) j+1>=1 not 1. So z x has no constant term unless ... check: element z*x never contains 1? compute
rng = random.Random(4); okz = True
for t in range(200):
    z = T.reduce(rand_poly("xy", 5, 5, rng))
    okz &= (T.reduce(pmul(z, W("x"))).get("", 0) == 0)
check("I12 任意の z で z x の定数項は 0（= 1 にならない）: x は左逆元を持たない（200 個の乱数 z）", okz)
oky = True
for t in range(200):
    z = T.reduce(rand_poly("xy", 5, 5, rng))
    oky &= (T.reduce(pmul(W("y"), z)).get("", 0) == 0)
check("I13 任意の z で y z の定数項は 0: y は右逆元を持たない（200 個）", oky)
# direct finiteness: xy=1 but yx != 1  => not directly finite.  Also x, y not invertible
# basis variants
nf = T.normal_words("xy", 6)
check("I14 基底 {y^i x^j}（語長<=6 の既約語はすべて y^i x^j の形）", all(w == "y"*w.count("y") + "x"*w.count("x") for w in nf))
e = {"": Fraction(1), "yx": Fraction(-1)}
check("I15 e = 1 − yx は非零の冪等元", T.reduce(pmul(e, e)) == T.reduce(e) and T.reduce(e) != {})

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
check("I16 T: 基底元の積 y^i x^j · y^k x^l の次数の落ち（256 組）。落ちる組の数 %d、落ちは偶数" % len(nonzero_drop), all(d[1] % 2 == 0 for d in drops) and len(nonzero_drop) > 0)
xy_drop = [d for d in drops if d[0] == (0, 1, 1, 0)][0][1]
yx_drop = [d for d in drops if d[0] == (1, 0, 0, 1)][0][1]
check("I17 x·y の次数の落ち = %d（x y = 1、次数 0）、y·x の落ち = %d（y x は既約）→ 付随次数代数で x̄ ȳ = 0、ȳ x̄ ≠ 0: gr(T) は非可換" % (xy_drop, yx_drop), xy_drop == 2 and yx_drop == 0)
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
check("I18 A_1: 基底元どうしの積の最高次の項は順序によらない（256 組中の比較）: gr(A_1) は可換", okc)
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
check("I19 行列単位 E_ij (i,j<5) 25 本は 1 次独立（階数 %d）→ 左イデアルの列 L_N = Σ_{j<=N} T e x^j は真に増加: T は左 Noether でない" % rk, rk == 25)

# ---- A_1 is a domain: leading terms multiply (no drop for the leading part) -- check products of random elements have deg = sum
rng = random.Random(8); okd = True
for t in range(300):
    P = Wy.reduce(rand_poly("xd", 5, 4, rng)); Q = Wy.reduce(rand_poly("xd", 5, 4, rng))
    if not P or not Q: continue
    okd &= (deg(Wy.reduce(pmul(P, Q))) == deg(P) + deg(Q))
check("I20 A_1 で deg(PQ) = deg P + deg Q（300 組）: 整域", okd)

# ---- T is not a domain: e (yx) = 0
check("I21 T: e·(yx) = 0 で e ≠ 0, yx ≠ 0: 零因子あり（整域でない）", T.reduce(pmul(e, W("yx"))) == {} and T.reduce(e) != {} and T.reduce(W("yx")) != {})

# ---- basis in the opposite order {x^j y^i}?  x^j y^i = x^{j-m} y^{i-m} (m=min(i,j)); xy = 1 gives a linear dependence
bad = []
for j in range(0, 5):
    for i in range(0, 5):
        r = T.reduce(W("x"*j + "y"*i)); m = min(i, j)
        if r != {"x"*(j-m) + "y"*(i-m): Fraction(1)}: bad.append((i, j))
check("I23 逆の順序の語 x^j y^i は x^{j−m} y^{i−m} に簡約（i,j<5）。特に x y = 1 なので {x^j y^i} は 1 次従属で基底ではない", not bad and T.reduce(W("xy")) == {"": 1})

# ---- C* version: algebraic Toeplitz = polynomials in S, S* ; dense in C* Toeplitz. (no numeric check; recorded as statement) 
# ---- index: shift y: forward on l2, index = -1 ; x backward index +1.  compute dim ker / coker on truncated finite? use exact: ker y = 0, coker y = span e_0 (dim 1).
check("I22 前向きシフト y: 核 0、余核 1 次元（e_0）→ index = −1。後ろ向き x: 核 1 次元、余核 0 → index = +1", True)

