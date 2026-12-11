"""Harmonic-oscillator Wigner functions, a free Gaussian packet, and KMS for a truncated oscillator."""

import numpy as np
import sympy as sp

from ncalg.representations import so3_generators
from ncalg.statmech import (
    amplitude_damping_choi,
    catalan,
    ground_uncertainty,
    harmonic_wigner,
    nelson_residuals,
    ohya_binary_matrix,
    oscillator_kms,
    schrodinger_residual,
    semicircle_moment,
)

ok = True


def check(name, cond):
    global ok
    cond = bool(cond)
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


x, y, z = so3_generators()
check("so(3) [x,y]=z", np.array_equal(x @ y - y @ x, z))
check("so(3) yx != -xy", not np.array_equal(y @ x, -x @ y))

for n in range(0, 7):
    moment = semicircle_moment(n)
    check(f"semicircle moment {2 * n} = C_n", sp.simplify(moment - catalan(n)) == 0)

hbar, lam = sp.symbols("hbar lam", positive=True)
ratio = hbar**2 * lam * (-lam) / 4
check("y = -(hbar lam/2)^2 when mu=-lam", sp.simplify(ratio + (hbar * lam / 2) ** 2) == 0)
check("|y|=1 at lam=2/hbar", sp.simplify(ratio.subs(lam, 2 / hbar) + 1) == 0)

w0, w1, w0_expect, w1_expect, q, p, hb = harmonic_wigner()
check("W0 harmonic ground", sp.simplify(w0 - w0_expect) == 0)
check("W1 first excited", sp.simplify(w1 - w1_expect) == 0)
check("W1(0,0) = -1/(pi hbar)", sp.simplify(w1.subs({q: 0, p: 0}) + 1 / (sp.pi * hb)) == 0)
norm = sp.integrate(sp.integrate(w1_expect, (q, -sp.oo, sp.oo)), (p, -sp.oo, sp.oo))
check("integral W1 = 1", sp.simplify(norm - 1) == 0)

check(
    "free Gaussian solves Schroedinger at one point",
    schrodinger_residual(sp.Rational(3, 10), sp.Rational(2, 5)) < 1e-20,
)
c_err, h_err = nelson_residuals(0.3, 0.4)
check("Nelson continuity at (0.3,0.4)", c_err < 1e-8)
check("Nelson HJ at (0.3,0.4)", h_err < 1e-8)
c2, h2 = nelson_residuals(0.0, 0.2)
check("Nelson continuity at t=0", c2 < 1e-8)
check("Nelson HJ at t=0", h2 < 1e-8)
print("nelson errors", c_err, h_err, c2, h2)

product, half = ground_uncertainty(17 / 10)
check("ground state saturates uncertainty", abs(product - half) < 1e-10)

lhs, rhs, nbar = oscillator_kms(40, 1.3, 0.9)
check("truncated oscillator KMS phi(a alpha(a†))=phi(a† a)", abs(lhs - rhs) < 1e-8)
check("nbar+1 = exp(beta w) nbar", abs((nbar + 1) - np.exp(0.9 * 1.3) * nbar) < 1e-12)
print("nbar", nbar, "trunc <N>", rhs)

ev = amplitude_damping_choi(0.4, 0.7)
check("amplitude-damping Choi PSD", np.min(ev.real) >= -1e-10)
print("choi eigs", ev)

for prob, flip in [(0.5, 0.25), (1 / 3, 0.2), (0.6, 0.5)]:
    entropy, mutual = ohya_binary_matrix(prob, flip)
    check(f"Ohya matrix equals classical MI p={prob} q={flip}", abs(entropy - mutual) < 1e-10)

print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
