"""Weyl algebra: normal order, the Leibniz rule, simplicity, the centre, and A_2."""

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
# ---------- Weyl algebra A_1: alphabet x < d, rule  d x -> x d + 1
Wy = Rewriter({"dx": {"xd": 1, "": 1}})
ok, bad, n = Wy.check_confluence()
check("W0 Diamond Lemma: A_1 rule set has no unresolved ambiguity", ok and n == 0, f"ambiguities={n}")
nf = Wy.normal_words("xd", 6)
check("W0b normal words are exactly x^i d^j (len<=6)", all(w == "x"*w.count("x") + "d"*w.count("d") for w in nf) and len(nf) == sum(L+1 for L in range(7)), f"count={len(nf)}")
check("W1  ∂x = x∂ + 1", Wy.reduce(W("dx")) == {"xd": 1, "": 1})
check("W2  ∂x^2 = x^2∂ + 2x", Wy.reduce(W("dxx")) == {"xxd": 1, "x": 2})
check("W2' ∂x∂ = x∂^2 + ∂", Wy.reduce(W("dxd")) == {"xdd": 1, "d": 1})
check("W3  [∂,x^2] = 2x", Wy.reduce(comm(W("d"), W("xx"))) == {"x": 2})
for nn in range(0, 13):
    lhs = Wy.reduce(W("d" + "x"*nn))
    rhs = {("x"*nn + "d"): Fraction(1)}
    if nn: rhs["x"*(nn-1)] = Fraction(nn)
    if not (lhs == rhs):
        check(f"W-Leibniz n={nn}", False); break
else:
    check("W4  Leibniz ∂x^n = x^n∂ + n x^{n-1} for n=0..12", True)
# general formula d^m x^n = sum_k C(m,k) n!/(n-k)! x^{n-k} d^{m-k}
okgen = True
for m in range(0, 6):
    for nn in range(0, 7):
        lhs = Wy.reduce(W("d"*m + "x"*nn)); rhs = {}
        for k in range(0, min(m, nn)+1):
            c = math.comb(m, k) * math.factorial(nn)//math.factorial(nn-k)
            rhs = padd(rhs, {"x"*(nn-k) + "d"*(m-k): Fraction(c)})
        okgen &= (lhs == rhs)
check("W4' d^m x^n = Σ_k C(m,k) n!/(n-k)! x^{n-k} d^{m-k}, m<=5, n<=6", okgen)
# Example 4: D = x d + 1
D = {"xd": Fraction(1), "": Fraction(1)}
dD = Wy.reduce(pmul(W("d"), D)); Dd = Wy.reduce(pmul(D, W("d")))
check("W5a D∂ = x∂^2 + ∂", Dd == {"xdd": 1, "d": 1}, fmt(Dd))
check("W5b ∂D = x∂^2 + 2∂", dD == {"xdd": 1, "d": 2}, fmt(dD))
check("W5c [∂,D] = ∂", Wy.reduce(comm(W("d"), D)) == {"d": 1})
# Example 3 chain: d x x
step = pmul({"xd": 1, "": 1}, W("x"))  # (x d + 1) x
check("W6  ∂⊗x⊗x ≡ x^2∂ + 2x (mod I)", Wy.reduce(step) == {"xxd": 1, "x": 2})
# normal ordering of an arbitrary element from the user's Ex.2 of T(V): a = 2 x d x - 3 d x d + x x
a = {"xdx": Fraction(2), "dxd": Fraction(-3), "xx": Fraction(1)}
ra = Wy.reduce(a)
log("INFO normal form of a = 2x∂x - 3∂x∂ + x⊗x :  " + fmt(ra))
# Weyl algebra simplicity: ad-trick on random elements -> nonzero constant
rng = random.Random(1)
def ad(p, q): return Wy.reduce(comm(p, q))
simple_ok = True
for t in range(200):
    P = Wy.reduce(rand_poly("xd", 5, 6, rng))
    if not P: continue
    cur = P
    # lower x-degree to 0 with ad(d): [d, x^i d^j] = i x^{i-1} d^j
    while any("x" in w for w in cur):
        cur = ad(W("d"), cur)
        if not cur: break
    if not cur: simple_ok = False; break
    while any("d" in w for w in cur):
        cur = ad(W("x"), cur)
        if not cur: simple_ok = False; break
    if not cur or set(cur) != {""}: simple_ok = False; break
check("W7  A_1 simple: ad(∂)^a ad(x)^b P is a nonzero constant for 200 random P", simple_ok)
# centre of A_1 trivial (degree<=4 elements commuting with x and d)
import itertools
basis = Wy.normal_words("xd", 4)
# linear algebra via fractions: solve [x,P]=0,[d,P]=0
def solve_nullspace(rows, ncols):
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
cols = []
for w in basis:
    cx = Wy.reduce(comm(W("x"), W(w))); cd = Wy.reduce(comm(W("d"), W(w)))
    cols.append((cx, cd))
words_out = sorted({k for cx, cd in cols for k in list(cx) + list(cd)})
rows = []
for k in words_out:
    rows.append([cx.get(k, 0) for cx, cd in cols])
    rows.append([cd.get(k, 0) for cx, cd in cols])
ns = solve_nullspace(rows, len(basis))
check("W8  centre of A_1 (degree<=4) = scalars (nullspace dim 1)", len(ns) == 1 and all(v == 0 for i, v in enumerate(ns[0]) if basis[i] != ""), f"dim={len(ns)}")

# ---------- A_2 via T(V)/(v⊗u-u⊗v-ω(v,u)), letters: a=x1 b=x2 c=∂1 e=∂2 (order a<b<c<e)
omega = {("c","a"): 1, ("e","b"): 1}   # ω(∂_i,x_j)=δ_ij ; ω(x_j,∂_i)=-δ
def om(u, v):
    if (u, v) in omega: return omega[(u, v)]
    if (v, u) in omega: return -omega[(v, u)]
    return 0
letters = "abce"
rules2 = {}
for u in letters:
    for v in letters:
        if u > v:  # word "u v" with u>v  ->  v u + ω(u,v)
            rhs = {v + u: Fraction(1)}
            if om(u, v): rhs[""] = Fraction(om(u, v))
            rules2[u + v] = rhs
R2 = Rewriter(rules2)
ok2, bad2, n2 = R2.check_confluence()
check("W9  T(V)/I with ω (dim V=4): Diamond Lemma, all ambiguities resolve", ok2, f"ambiguities={n2}")
cnt = [len(R2.normal_words(letters, L)) - (len(R2.normal_words(letters, L-1)) if L else 0) for L in range(0, 6)]
exp = [math.comb(L+3, 3) for L in range(0, 6)]
check("W9b #normal words of length L = C(L+3,3) (monomials x^a ∂^b) for L<=5", cnt == exp, f"{cnt}")
check("W9c in A_2:  ∂1 x1 = x1 ∂1 + 1,  ∂1 x2 = x2 ∂1", R2.reduce(W("ca")) == {"ac": 1, "": 1} and R2.reduce(W("cb")) == {"bc": 1})

