"""Diamond lemma: an unresolved overlap, and the confluent Laurent presentation."""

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
# ---------------- (d) Diamond Lemma failing example: x y -> 0, y z -> 1
F = Rewriter({"xy": {}, "yz": {"": 1}})
okF, badF, nF = F.check_confluence()
detail = ""
if badF:
    k, a, b, word, l, r = badF[0]; detail = f"ambiguity {word}: ({a})-first -> {fmt(l)}, ({b})-first -> {fmt(r)}"
check("D1  rules {xy→0, yz→1}: ambiguity xyz NOT resolvable (0 vs x): the algebra has x = 0", (not okF) and badF[0][4] != badF[0][5], detail)
F2 = Rewriter({"xy": {}, "yz": {"": 1}, "x": {}})
check("D2  after adding x→0 the system {x→0, yz→1} is confluent", F2.check_confluence()[0])
# a case where the basis changes: Toeplitz with both xy=1 and yx=1 ( Laurent polynomials)
L = Rewriter({"xy": {"": 1}, "yx": {"": 1}})
okL, badL, nL = L.check_confluence()
check("D3  rules {xy→1, yx→1}: all %d ambiguities resolve; normal words are x^i or y^j (Laurent polynomials)" % nL, okL and all(set(w) <= {"x"} or set(w) <= {"y"} for w in L.normal_words("xy", 6)))
